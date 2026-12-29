import json

import numpy as np
import pandas as pd
import pytest

from gutdecoder.bench.hierarchical import (GLIA, NEURON, OTHER, Cells, NicheModel, Variant, call_labels,
                                           choose_thresholds, inner_folds, keep_groups, run_hierarchical, smooth)
from gutdecoder.bench.niche_eval import cap_threshold, load_run, sample_table, summarise

NAMES = {"neuron": "Neuron niche", "glia": "Glia niche"}


def _cells(n_samples=6, n=300, free=(0, 3), seed=0):
    """Samples with separable classes; ``free`` ones have glia but no neurons. Neurons sit together."""
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(n_samples):
        y = np.full(n, OTHER)
        y[:40] = GLIA
        if s not in free:
            y[40:70] = NEURON
        xy = rng.uniform(0, 2000, (n, 2))
        xy[40:70] = 500 + rng.uniform(0, 60, (30, 2))
        X = rng.normal(size=(n, 6)).astype(np.float32)
        X[y != OTHER, 0] += 5
        X[y == NEURON, 1] += 5
        parts.append((np.full(n, f"s{s}", dtype=object), np.array([f"c{i}" for i in range(n)], dtype=object), y, xy, X))
    samples, codes, y, xy, X = (np.concatenate(p) for p in zip(*parts))
    return Cells(samples, codes, y, xy, {"a": X, "b": X[:, ::-1].copy()})


def _preds(label, pred, score, samples):
    return pd.DataFrame({"sample_id": samples, "label": label, "pred": pred, "prob_N": score})


def test_cap_threshold_holds_in_every_sample_and_with_ties():
    scores = np.r_[np.linspace(0, .5, 100), np.full(100, .9)]
    samples = np.repeat(["a", "b"], 100)
    t = cap_threshold(scores, samples, 0.01)
    assert t > .9  # all of b is tied, so none may be called
    assert (scores[:100] >= cap_threshold(scores[:100], samples[:100], 0.05)).sum() == 5
    with pytest.raises(ValueError):
        cap_threshold([], [], 0.01)


def test_metrics_on_a_neuron_free_sample():
    d = _preds(["N", "O", "G", "O"], ["N", "O", "N", "O"], [.9, .1, .8, .2], ["x", "x", "y", "y"])
    table = sample_table(d, "N").set_index("sample_id")
    assert table.loc["y", "free"] and np.isnan(table.loc["y", "recall"])
    assert table.loc["y", "false_G"] == 1 and table.loc["y", "false_rate"] == 0.5
    s = summarise(d, "N", cap=0.0)
    assert s["recall"] == 1 and s["precision"] == 0.5 and s["worst_free_rate"] == 0.5
    assert s["oracle_recall_at_cap"] == 1.0


def test_smoothing_stays_within_samples_and_sums_to_one():
    proba = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1.]])
    xy = np.array([[0, 0], [5, 0], [0, 0], [500, 0.]])
    samples = np.array(["a", "a", "b", "b"], dtype=object)
    out = smooth(proba, samples, xy, 10)
    np.testing.assert_allclose(out[:2], [[.5, .5, 0]] * 2)
    np.testing.assert_allclose(out[2:], proba[2:])
    np.testing.assert_allclose(out.sum(axis=1), 1)


def test_small_groups_are_dropped():
    xy = np.array([[0, 0], [5, 0], [10, 0], [900, 0], [0, 0.]])
    samples = np.array(["a"] * 4 + ["b"], dtype=object)
    kept, groups = keep_groups(np.ones(5, bool), samples, xy, 3, 6)
    assert kept.tolist() == [True, True, True, False, False] and groups == {"a": 1, "b": 0}
    kept, groups = keep_groups(np.zeros(5, bool), samples, xy, 1, 6)
    assert not kept.any() and groups == {"a": 0, "b": 0}


def test_inner_folds_keep_patients_together():
    ids = [f"s{i}" for i in range(8)]
    folds = inner_folds(ids, {s: f"p{i // 2}" for i, s in enumerate(ids)})
    assert sorted(sum(folds, [])) == ids and len(folds) == 4
    assert all({f"p{int(s[1]) // 2}" for s in f}.__len__() == 1 for f in folds)
    assert inner_folds(ids[:4], dict.fromkeys(ids, "p")) == [[s] for s in ids[:4]]


@pytest.mark.parametrize("options", [
    {}, {"two_stage": True}, {"two_stage": True, "balance_samples": True, "max_train_per_class": 100,
                              "hard_negatives": 60, "free_glia_weight": 2.0}, {"datasets": ["a", "b"], "pca": 6}])
def test_model_finds_neurons_and_probabilities_sum_to_one(options):
    cells, v = _cells(), Variant(**options)
    model = NicheModel(v, v.datasets or ["a"]).fit(cells, cells.rows_of(["s0", "s1", "s2"]))
    rows = cells.rows_of(["s3", "s4", "s5"])
    proba = model.predict_smoothed(cells, rows)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_allclose(proba, np.concatenate([model.predict(cells, r) for r in np.array_split(rows, 7)]))
    assert (proba.argmax(axis=1) == cells.y[rows]).mean() > 0.95


def test_hard_negatives_are_training_cells_away_from_neurons():
    cells = _cells()
    train = cells.rows_of(["s0", "s1"])
    v = Variant(two_stage=True, hard_negatives=40, hard_margin_um=50)
    hard = NicheModel(v, ["a"]).fit(cells, train)._hard_negatives(cells, train)
    assert len(hard) and np.isin(hard, train).all() and (cells.y[hard] != NEURON).all()
    neurons = cells.xy[(cells.samples == "s1") & (cells.y == NEURON)]
    near = cells.xy[hard[cells.samples[hard] == "s1"]]
    assert np.linalg.norm(near[:, None] - neurons[None], axis=2).min() > 50


def test_model_names_missing_class():
    cells = _cells()
    with pytest.raises(ValueError, match="neuron"):
        NicheModel(Variant(), ["a"]).fit(cells, cells.rows_of(["s0", "s3"]))


@pytest.mark.parametrize("min_cluster, max_groups", [(1, None), (3, None), (3, 0)])
def test_chosen_threshold_is_the_lowest_within_the_cap(min_cluster, max_groups):
    cells = _cells()
    rng = np.random.default_rng(1)
    proba = rng.dirichlet([1, 1, 3], len(cells.y))
    proba[cells.y == NEURON] = [.97, .02, .01]
    v = Variant(cap=0.02, min_cluster=min_cluster, link_um=150, max_false_groups=max_groups)
    t = choose_thresholds(proba, cells.y, cells.samples, cells.xy, v)
    assert t["free_training_samples"] == ["s0", "s3"]
    called = call_labels(proba, cells.samples, cells.xy, v, t) == NEURON
    free = [cells.samples == s for s in ("s0", "s3")]
    assert all(called[m].mean() <= 0.02 for m in free)
    if max_groups == 0:
        assert not any(called[m].any() for m in free)
    if min_cluster == 1:
        lower = {**t, "neuron": t["neuron"] - 1e-3}
        wider = call_labels(proba, cells.samples, cells.xy, v, lower) == NEURON
        assert wider.sum() >= called.sum() and called[cells.y == NEURON].all()


def _write_dataset(root, cells, name, shuffle=False):
    """Cell-centred dataset with saved embeddings, as bench.classification leaves it."""
    import anndata as ad
    import h5py
    from gutdecoder.reader.cell_patching import CellCenteredPatcher
    from gutdecoder.utils.artifacts import patch_signature

    dataset = root / "data" / name
    (dataset / "adata").mkdir(parents=True)
    emb = root / "emb" / name / "enc"
    emb.mkdir(parents=True)
    names = np.array([NAMES["neuron"], NAMES["glia"], "Muscle"], dtype=object)
    for s in np.unique(cells.samples):
        rows = np.flatnonzero(cells.samples == s)
        if shuffle:
            rows = rows[::-1]
        codes = cells.barcodes[rows].astype(str)
        path = dataset / "patches" / f"{s}.h5"
        # 4 px crops with patch_um=4: positions are in um. Rounded, so neighbours stay close enough.
        CellCenteredPatcher(np.zeros((2001, 2001, 3), np.uint8), cells.xy[rows], 4).to_h5(path, codes)
        obs = pd.DataFrame({"cell_type": names[cells.y[rows]]}, index=codes)
        ad.AnnData(np.ones((len(rows), 1), np.float32), obs=obs).write_h5ad(dataset / "adata" / f"{s}.h5ad")
        with h5py.File(emb / f"{s}.h5", "w") as f:
            f["embeddings"] = cells.features["a"][rows]
            f["coords"] = np.floor(cells.xy[rows]).astype(int) - 2
            f.create_dataset("barcodes", data=codes.astype(object).reshape(-1, 1), dtype=h5py.string_dtype("utf-8"))
            f.attrs["patch_signature"] = patch_signature(path)
    return dataset


def test_run_compares_variants_and_keeps_the_classification_layout(tmp_path):
    from gutdecoder.utils.split_plan import write_plan
    from gutdecoder.vis.classification import load_classification_run

    cells = _cells()
    first = _write_dataset(tmp_path, cells, "small")
    second = _write_dataset(tmp_path, cells, "large", shuffle=True)  # joined by barcode, not by position
    ids = [f"s{i}" for i in range(6)]
    write_plan(first / "splits", [(ids[:3], ids[3:]), (ids[3:], ids[:3])])
    patients = {s: "p1" if s in ids[:3] else "p2" for s in ids}
    args = dict(neuron=NAMES["neuron"], glia=NAMES["glia"], patch_um=4, patients=patients)
    variants = {"baseline": {"threshold": "argmax"},
                "full": {"two_stage": True, "datasets": ["small", "large"], "smooth_um": 5, "min_cluster": 3, "cap": 0.0}}
    run, table = run_hierarchical([first, second], tmp_path / "results", tmp_path / "emb", "enc", variants, **args)

    assert table["variant"].tolist() == ["baseline"] * 2 + ["full"] * 2
    assert (table["average_precision"] > 0.95).all()
    assert (table["free_samples"] == 1).all()
    dataset, encoders, config = load_classification_run(run)
    assert dataset == "small" and set(encoders["encoder_name"]) == {"baseline", "full"}
    assert config["label_col"] == "cell_type"
    preds = load_run(run / "small" / "full")
    assert len(preds) == len(cells.y) and set(preds["pred"]) <= {*NAMES.values(), "Other"}
    called = preds.groupby("split")["pred"].apply(lambda p: p.eq(NAMES["neuron"]).sum()).tolist()
    assert called == table.loc[table["variant"] == "full", "called"].tolist()  # thresholded, not argmax
    chosen = json.loads((run / "small" / "full" / "split0" / "thresholds.json").read_text())
    assert chosen["free_training_samples"] == ["s0"]

    with pytest.raises(ValueError, match="both training and test"):
        run_hierarchical([first, second], tmp_path / "r2", tmp_path / "emb", "enc", variants, **{**args, "patients": dict.fromkeys(ids, "p")})


def test_baseline_variant_equals_the_existing_classifier(tmp_path):
    pytest.importorskip("hest")
    from gutdecoder.bench.classification import classify_patches
    from gutdecoder.utils.split_plan import write_plan

    first = _write_dataset(tmp_path, _cells(), "small")
    ids = [f"s{i}" for i in range(6)]
    write_plan(first / "splits", [(ids[:3], ids[3:]), (ids[3:], ids[:3])])
    old = classify_patches(first, tmp_path / "old", encoder="enc", embed_dir=tmp_path / "emb", device="cpu",
                           keep_classes=list(NAMES.values()), max_train_per_class=100)
    _, new = run_hierarchical([first], tmp_path / "new", tmp_path / "emb", "enc",
                              {"baseline": {"threshold": "argmax", "max_train_per_class": 100}},
                              neuron=NAMES["neuron"], glia=NAMES["glia"], patch_um=4,
                              patients={s: "p1" if s in ids[:3] else "p2" for s in ids})
    np.testing.assert_allclose(new["macro_f1"], old["macro_f1_per_split"], atol=0.01)
