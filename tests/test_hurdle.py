import joblib
import numpy as np
import pytest
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gutdecoder.bench.hurdle import HurdleMLP, HurdleRidge, hurdle_metrics
from gutdecoder.bench.trainer import train_test_reg

GENES = ["g0", "g1", "g2"]


def _data(n_train=1500, n_test=500, n_features=8, seed=0):
    """Detection depends on one half of the features and the level on the other half."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_train + n_test, n_features)).astype(np.float32)
    half = n_features // 2
    p = 1 / (1 + np.exp(-2 * X[:, :half] @ rng.normal(size=(half, 3))))
    level = 5 + 0.5 * X[:, half:] @ rng.normal(size=(half, 3))
    y = np.where(rng.random(p.shape) < p, np.clip(level, 0.1, None), 0.0)
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:], p[n_train:], level[n_train:]


# The network is fitted to 0/1 labels on few rows, so its probabilities are noisier.
@pytest.mark.parametrize("method, min_p_corr", [("hurdle_ridge", 0.8), ("hurdle_mlp", 0.7)])
def test_recovers_detection_and_level(method, min_p_corr):
    X_train, X_test, y_train, y_test, true_p, true_level = _data()

    results, dump, reg = train_test_reg(X_train, X_test, y_train, y_test, genes=GENES, method=method)

    p, level = reg.predict_parts(X_test)
    np.testing.assert_allclose(dump["preds_all"], p * level)
    assert np.isfinite(p * level).all() and (level >= 0).all()
    assert ((p > 0) & (p < 1)).any()  # probabilities, not 0/1 calls
    for i in range(3):
        assert np.corrcoef(p[:, i], true_p[:, i])[0, 1] > min_p_corr
        assert np.corrcoef(level[:, i], true_level[:, i])[0, 1] > 0.8
    assert [d["name"] for d in results["pearson_corrs"]] == GENES


@pytest.mark.parametrize("model", [HurdleRidge(), HurdleMLP(epochs=2)])
def test_genes_always_never_and_rarely_detected(model):
    X_train, X_test, y_train, *_ = _data(n_train=300, n_test=20)
    y_train = y_train.copy()
    y_train[:, 0] = 3 + X_train[:, 0].clip(-2, 2)  # always
    y_train[:, 1] = 0  # never
    y_train[:, 2] = 0
    y_train[:5, 2] = [1, 2, 3, 4, 5]  # fewer rows than features

    model.fit(X_train, y_train)
    p, level = model.predict_parts(X_test)

    assert (p[:, 0] == 1).all()
    assert (model.predict(X_test)[:, 1] == 0).all()
    assert np.isfinite(p).all() and np.isfinite(level).all()
    if isinstance(model, HurdleRidge):
        np.testing.assert_allclose(level[:, 2], 3.0)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
@pytest.mark.parametrize("cls", [HurdleRidge, HurdleMLP])
def test_rejects_targets_without_a_meaningful_zero(cls, bad):
    y = np.ones((20, 2))
    y[0, 0] = bad
    with pytest.raises(ValueError):
        cls().fit(np.zeros((20, 3), dtype=np.float32), y)


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("alpha", [None, 50.0])
def test_batched_fit_equals_one_sklearn_model_per_gene(device, alpha):
    rng = np.random.default_rng(1)
    X_train, X_test, y_train, *_ = _data(n_train=1200, n_test=100)
    scale = np.geomspace(0.05, 30, X_train.shape[1])  # PCA features have very different variances
    X_train, X_test = X_train * scale + 2, X_test * scale + 2
    rare = np.where(rng.random((1200, 2)) < [0.004, 0.05], 2.0 + rng.random((1200, 2)), 0)
    separable = np.where(X_train[:, :1] > np.median(X_train[:, 0]), 1 + rng.random((1200, 1)), 0)
    y_train = np.column_stack([y_train, rare, separable])

    model = HurdleRidge(alpha=alpha, device=device).fit(X_train, y_train)
    p, level = model.predict_parts(X_test)

    scaler = StandardScaler().fit(X_train)
    for i in range(y_train.shape[1]):
        detected = y_train[:, i] > 0
        logistic = LogisticRegression(C=1.0, tol=1e-10, max_iter=10000).fit(scaler.transform(X_train), detected)
        np.testing.assert_allclose(p[:, i], logistic.predict_proba(scaler.transform(X_test))[:, 1], atol=1e-4)
        if detected.sum() > X_train.shape[1]:
            ridge = Ridge(alpha=model.alpha_, solver="cholesky").fit(X_train[detected], y_train[detected, i])
            np.testing.assert_allclose(level[:, i], ridge.predict(X_test).clip(0), rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_allclose(level[:, i], y_train[detected, i].mean())


def test_genes_do_not_depend_on_their_batch(monkeypatch):
    from gutdecoder.bench import hurdle

    X_train, X_test, y_train, *_ = _data(n_train=400, n_test=20)
    together = HurdleRidge(alpha=1.0, device="cpu").fit(X_train, y_train).predict(X_test)
    monkeypatch.setattr(hurdle, "_gene_batches", lambda genes, *args: [genes[i:i + 1] for i in range(len(genes))])
    np.testing.assert_allclose(HurdleRidge(alpha=1.0, device="cpu").fit(X_train, y_train).predict(X_test), together,
                               rtol=1e-6)


def test_genes_the_batched_solver_cannot_fit_are_refitted(monkeypatch):
    from gutdecoder.bench import hurdle

    X_train, X_test, y_train, *_ = _data(n_train=400, n_test=20)
    expected = HurdleRidge(alpha=1.0, device="cpu").fit(X_train, y_train).predict(X_test)
    logistic, ridge = hurdle._fit_logistic_batch, hurdle._fit_ridge_batch

    def failing_logistic(*args):
        coef, converged = logistic(*args)
        return coef * float("nan"), converged & False

    def failing_ridge(*args):
        coef, intercept, solved = ridge(*args)
        return coef * float("nan"), intercept, solved & False

    monkeypatch.setattr(hurdle, "_fit_logistic_batch", failing_logistic)
    monkeypatch.setattr(hurdle, "_fit_ridge_batch", failing_ridge)
    np.testing.assert_allclose(HurdleRidge(alpha=1.0, device="cpu").fit(X_train, y_train).predict(X_test), expected,
                               rtol=1e-2, atol=1e-2)


def test_mlp_seed_is_reproducible_and_leaves_global_state_alone():
    X_train, X_test, y_train, *_ = _data(n_train=300, n_test=20)
    state = torch.random.get_rng_state()
    first = HurdleMLP(random_state=3, epochs=2).fit(X_train, y_train).predict(X_test)
    assert torch.equal(state, torch.random.get_rng_state())
    second = HurdleMLP(random_state=3, epochs=2).fit(X_train, y_train).predict(X_test)
    np.testing.assert_allclose(first, second, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("model", [HurdleRidge(), HurdleMLP(epochs=2)])
def test_saved_model_works_in_inference(tmp_path, model):
    from gutdecoder.inference.inference import predict_and_aggregate_models

    X_train, X_test, y_train, *_ = _data(n_train=300, n_test=20)
    pipe = Pipeline([("scaler", StandardScaler()), ("PCA", PCA(n_components=4, random_state=0))])
    model.fit(pipe.fit_transform(X_train), y_train)
    expected = model.predict(pipe.transform(X_test))
    for split in ("split0", "split1"):
        (tmp_path / split).mkdir()
        joblib.dump({"pca_pipeline": pipe, "regression_model": model}, tmp_path / split / "model.pkl")

    mean, sd, _, _ = predict_and_aggregate_models(X_test, tmp_path)

    np.testing.assert_allclose(mean, expected)
    np.testing.assert_allclose(sd, 0, atol=1e-12)


def test_metrics_are_nan_where_undefined():
    y = np.array([[0.0, 1.0], [0.0, 2.0], [1.0, 3.0], [2.0, 4.0]])
    p = np.array([[0.1, 1.0], [0.2, 1.0], [0.8, 1.0], [0.9, 1.0]])
    level = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [2.0, 4.0]])

    first, second = hurdle_metrics(p, level, y, ["a", "b"])

    assert first["detection_rate"] == 0.5
    assert first["auroc"] == 1.0 and first["level_pearson"] == pytest.approx(1.0)
    assert np.isnan(second["auroc"]) and second["level_pearson"] == pytest.approx(1.0)


def test_mlp_settings_reach_the_network_and_keep_the_signal():
    X_train, X_test, y_train, y_test, *_ = _data()
    X_train, X_test = X_train * [100, 1, 1, 1, 1, 1, 1, .01], X_test * [100, 1, 1, 1, 1, 1, 1, .01]
    params = {"hidden_dims": [32], "dropout": 0.1, "weight_decay": 0.1, "scale_input": True,
              "expression_weight": 1.0, "n_nets": 2, "epochs": 15}

    results, dump, reg = train_test_reg(X_train, X_test, y_train, y_test, genes=GENES, method="hurdle_mlp",
                                        method_params=params)

    assert len(reg.nets_) == 2 and reg.nets_[0].net[0].out_features == 32
    p, level = reg.predict_parts(X_test)
    assert ((p >= 0) & (p <= 1)).all() and (level >= 0).all()
    np.testing.assert_allclose(dump["preds_all"], p * level)
    assert results["pearson_mean"] > 0.5
    with pytest.raises(ValueError, match="method_params"):
        train_test_reg(X_train, X_test, y_train, y_test, genes=GENES, method="ridge", method_params=params)


def test_mlp_saved_before_the_settings_existed_still_predicts():
    X_train, X_test, y_train, *_ = _data(n_train=300, n_test=20)
    model = HurdleMLP(epochs=2).fit(X_train, y_train)
    expected = model.predict(X_test)
    model.net_ = model.nets_[0]
    for name in ("nets_", "x_mean_", "x_sd_", "scale_input", "n_nets"):
        delattr(model, name)
    np.testing.assert_allclose(model.predict(X_test), expected)
