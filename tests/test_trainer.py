import numpy as np
import torch

import pytest

from gutdecoder.bench.trainer import MLP, _compute_metrics, _train_mlp_torch


def test_mlp_torch_learns_linear_signal():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    w = rng.normal(size=(16, 3))
    X_train = rng.normal(size=(512, 16)).astype(np.float32)
    X_test = rng.normal(size=(128, 16)).astype(np.float32)
    y_train, y_test = X_train @ w, X_test @ w

    preds, _ = _train_mlp_torch(X_train, X_test, y_train)

    for j in range(y_test.shape[1]):
        assert np.corrcoef(preds[:, j], y_test[:, j])[0, 1] > 0.8


def test_mlp_torch_trains_on_less_than_one_batch():
    torch.manual_seed(0)
    X = np.random.default_rng(0).normal(size=(100, 4)).astype(np.float32)
    y = X[:, :2] * 3

    preds, _ = _train_mlp_torch(X, X, y)  # an untrained network would not fit its own training rows

    for j in range(2):
        assert np.corrcoef(preds[:, j], y[:, j])[0, 1] > 0.8


def test_saved_mlp_torch_predicts_on_the_original_scale(tmp_path):
    import joblib
    from gutdecoder.inference.inference import predict_and_aggregate_models

    rng = np.random.default_rng(0)
    X_train, X_test = rng.normal(size=(256, 4)), rng.normal(size=(20, 4))
    y_train = 100 + 5 * X_train[:, :2]  # far from the standardised scale
    preds, reg = _train_mlp_torch(X_train, X_test, y_train)
    (tmp_path / "split0").mkdir()
    joblib.dump({"regression_model": reg}, tmp_path / "split0" / "model.pkl")

    mean, _, _, _ = predict_and_aggregate_models(X_test, tmp_path)

    np.testing.assert_allclose(mean, preds, rtol=1e-6)
    assert np.abs(mean - 100).max() < 50


def test_mlp_saved_without_scaling_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="Retrain"):
        MLP(4, 2, hidden_dims=(8,)).predict(np.zeros((3, 4)))


def test_metrics_give_nan_for_constant_gene_without_hiding_errors():
    y_test = np.column_stack([np.arange(5.0), np.ones(5)])  # second gene is constant
    preds = np.column_stack([np.arange(5.0) * 2, np.arange(5.0)])

    results, _ = _compute_metrics(preds, y_test, genes=["g1", "g2"])

    assert results["pearson_corrs"][0]["pearson_corr"] == pytest.approx(1.0)
    assert np.isnan(results["pearson_corrs"][1]["pearson_corr"])
    assert results["pearson_mean"] == pytest.approx(1.0)
