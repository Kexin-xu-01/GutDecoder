import json

import numpy as np
import pandas as pd
import pytest

from gutdecoder.bench.hierarchical import (GLIA, NEURON, OTHER, Cells, NicheModel, Variant, call_labels, choose_thresholds,
                                           combine, compare_pcs, ganglion_scores, inner_folds, keep_groups,
                                           link_groups, run_hierarchical, smooth)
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
    {}, {"two_stage": "multiply"}, {"two_stage": "gate"}, {"two_stage": "gate", "gate_um": 5, "smooth_um": 5},
    {"datasets": ["a", "b"], "pca": 6}, {"datasets": ["a", "b"], "pca": 6, "pca_per_scale": True}])
def test_model_finds_neurons_and_probabilities_sum_to_one(options):
    cells, v = _cells(), Variant(**options)
    model = NicheModel(v, v.datasets or ["a"]).fit(cells, cells.rows_of(["s0", "s1", "s2"]))
    rows = cells.rows_of(["s3", "s4", "s5"])
    raw = model.predict(cells, rows)
    np.testing.assert_allclose(raw, model.predict(cells, rows, chunk=100))
    proba = combine(raw, cells.samples[rows], cells.xy[rows], v, gate=0.5)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert (proba.argmax(axis=1) == cells.y[rows]).mean() > 0.95


def test_gate_uses_neuron_vs_glia_only_inside_ens():
    # The second cell looks like a neuron but is not ENS; the third is ENS and undecided.
    raw = np.array([[.9, .8], [.1, .99], [.6, .5]])
    samples, xy = np.array(["a"] * 3, dtype=object), np.array([[0, 0], [5, 0], [500, 0.]])
    gated = combine(raw, samples, xy, Variant(two_stage="gate"), gate=0.5)
    np.testing.assert_allclose(gated, [[.8, .2, 0], [0, 0, 1], [.5, .5, 0]])
    np.testing.assert_allclose(combine(raw, samples, xy, Variant(two_stage="multiply"))[:, NEURON], [.72, .099, .3])
    # By region, the first two cells share a mean P(ENS) of 0.5 and are both judged.
    region = combine(raw, samples, xy, Variant(two_stage="gate", gate_um=10), gate=0.5)
    np.testing.assert_allclose(region[:, NEURON], [.8, .99, .5])
    called = call_labels(gated, samples, xy, Variant(two_stage="gate"), {"gate": .5, "neuron": .7, "glia": None})
    assert called.tolist() == [NEURON, OTHER, GLIA]
    for bad in ({"two_stage": "gate", "threshold": "argmax"}, {"gate_um": 5}, {"pca_per_scale": True}, {"two_stage": True}):
        with pytest.raises(ValueError):
            Variant(**bad)


def _patches():
    """A neuron patch, a glia patch, a lone ENS cell and a non-ENS cell, 10 um apart within patches."""
    xy = np.array([[0, 0], [10, 0], [20, 0], [500, 0], [510, 0], [520, 0], [900, 0], [30, 0.]])
    raw = np.array([[.9, .9], [.9, .2], [.9, .7], [.8, .3], [.8, .1], [.8, .2], [.9, .99], [.1, .9]])
    y = np.array([NEURON] * 3 + [GLIA] * 3 + [OTHER] * 2)
    return raw, np.array(["a"] * 8, dtype=object), xy, y


@pytest.mark.parametrize("mode, neuron, glia", [("gate", .6, .2), ("multiply", .54, .16)])
def test_patch_unit_gives_one_call_per_patch(mode, neuron, glia):
    raw, samples, xy, y = _patches()
    v = Variant(two_stage=mode, unit="patch", min_cluster=3)
    proba = combine(raw, samples, xy, v, gate=.5)
    np.testing.assert_allclose(proba[:, NEURON], [neuron] * 3 + [glia] * 3 + [0, 0])
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    # The second cell looks like glia on its own; the lone cell looks like a neuron but forms no patch.
    called = call_labels(proba, samples, xy, v, {"gate": .5, "neuron": .5, "glia": None})
    assert called.tolist() == y.tolist()
    for bad in ({"unit": "patch"}, {"unit": "patch", "two_stage": "gate", "threshold": "capped"}, {"unit": "x"}):
        with pytest.raises(ValueError):
            Variant(**bad)


def test_ganglia_are_matched_by_overlap():
    truth = np.array([0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1])
    called = np.array([3, -1, -1, -1, -1, -1, -1, -1, 7, 7, 7, 3])
    assert ganglion_scores(called, truth) == {"ganglia": 2, "ganglia_found": 1, "called_ganglia": 2, "called_ganglia_true": 1}
    none = np.full(12, -1)
    assert ganglion_scores(none, truth)["ganglia_found"] == 0 and ganglion_scores(called, none)["ganglia"] == 0


def test_patch_cut_off_is_chosen_on_ganglia_without_sample_status():
    cells = _cells()
    rng = np.random.default_rng(3)
    ens = cells.y != OTHER
    raw = np.column_stack([np.where(ens, .9, .1), np.where(cells.y == NEURON, .8, .3)]) + rng.uniform(-.05, .05, (len(ens), 2))
    v = Variant(two_stage="gate", unit="patch", min_cluster=5)
    t = choose_thresholds(raw, cells.y, cells.samples, cells.xy, v)
    proba = combine(raw, cells.samples, cells.xy, v, t["gate"])
    called = call_labels(proba, cells.samples, cells.xy, v, t) == NEURON
    assert called[cells.y == NEURON].mean() > .95 and not called[np.isin(cells.samples, ["s0", "s3"])].any()
    truth = link_groups(cells.y == NEURON, cells.samples, cells.xy, 5, 30)
    found = ganglion_scores(link_groups(called, cells.samples, cells.xy, 5, 30), truth)
    assert found == {"ganglia": 4, "ganglia_found": 4, "called_ganglia": 4, "called_ganglia_true": 4}


def test_pc_table_finds_what_patch_sizes_share():
    cells = _cells()
    cells.features["b"] = cells.features["a"] @ np.linalg.qr(np.random.default_rng(0).normal(size=(6, 6)))[0]
    cells.features["c"] = np.random.default_rng(1).normal(size=cells.features["a"].shape)
    table = compare_pcs(cells, np.arange(len(cells.y)), ["a", "b", "c"], k=6)
    a = table[table["dataset"] == "a"]
    assert len(table) == 18 and (a["shared_b"] > .99).all() and (a["shared_c"] < .1).all()
    assert a["auroc_ens"].max() > .9


def test_model_names_missing_class():
    cells = _cells()
    with pytest.raises(ValueError, match="neuron"):
        NicheModel(Variant(), ["a"]).fit(cells, cells.rows_of(["s0", "s3"]))


@pytest.mark.parametrize("min_cluster", [1, 3])
@pytest.mark.parametrize("rule", ["f1", "capped"])
def test_cut_offs_follow_the_rule_and_ignore_which_samples_are_free(rule, min_cluster):
    cells = _cells()
    proba = np.random.default_rng(1).dirichlet([1, 1, 3], len(cells.y))
    neuron = cells.y == NEURON
    proba[neuron] = [.97, .02, .01]
    v = Variant(threshold=rule, cap=0.02, min_cluster=min_cluster, link_um=150)
    t = choose_thresholds(proba, cells.y, cells.samples, cells.xy, v)
    called = call_labels(proba, cells.samples, cells.xy, v, t) == NEURON
    assert called[neuron].mean() > .9
    assert called[~neuron].mean() <= 0.02
    if min_cluster == 1:  # the same cells, dealt to samples at random, so that no sample is free
        mixed = np.random.default_rng(2).permutation(cells.samples)
        assert choose_thresholds(proba, cells.y, mixed, cells.xy, v) == t


def test_neighbourhood_counts_and_ganglia():
    from gutdecoder.bench.niche_neighbourhood import ganglion_groups, ganglion_table, neighbourhood_counts, neighbourhood_table
    xy = np.array([[0, 0], [10, 0], [20, 0], [500, 0], [505, 0.]])
    y = np.array([NEURON, NEURON, GLIA, NEURON, OTHER])
    counts = neighbourhood_counts(xy, y, 12)
    assert counts.tolist() == [[2, 0, 0], [2, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1]]
    table = neighbourhood_table(counts, y).set_index("centre")
    assert table.loc["neuron", "median_within"] == 2 and table.loc["glia", "share_glia"] == .5
    group = ganglion_groups(xy, y, link_um=12, min_cells=2)
    assert group.tolist() == [0, 0, -1, -1, -1]
    assert ganglion_table(xy, group)["long_side_um"].tolist() == [10]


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
                "full": {"two_stage": "gate", "datasets": ["small", "large"], "smooth_um": 5, "min_cluster": 3},
                "patch": {"two_stage": "multiply", "unit": "patch", "min_cluster": 5}}
    run, table = run_hierarchical([first, second], tmp_path / "results", tmp_path / "emb", "enc", variants, **args)

    assert table["variant"].tolist() == ["baseline"] * 2 + ["full"] * 2 + ["patch"] * 2
    assert (table["average_precision"] > 0.95).all()
    assert (table["free_samples"] == 1).all()
    dataset, encoders, config = load_classification_run(run)
    assert dataset == "small" and set(encoders["encoder_name"]) == {"baseline", "full", "patch"}
    assert config["label_col"] == "cell_type"
    preds = load_run(run / "small" / "full")
    assert len(preds) == len(cells.y) and set(preds["pred"]) <= {*NAMES.values(), "Other"}
    called = preds.groupby("split")["pred"].apply(lambda p: p.eq(NAMES["neuron"]).sum()).tolist()
    assert called == table.loc[table["variant"] == "full", "called"].tolist()  # thresholded, not argmax
    chosen = json.loads((run / "small" / "full" / "split0" / "thresholds.json").read_text())
    assert set(chosen) == {"gate", "neuron", "glia"} and chosen["gate"] is not None
    assert (table["neuron_rois"] == 2).all() and (table["neuron_rois_called"] == 2).all()
    assert (table["free_rois_called"] == 0).all()
    assert (table["ganglia_found"] == table["ganglia"]).all() and (table["ganglia"] >= 2).all()
    assert set(pd.read_csv(run / "small" / "pcs.csv")["dataset"]) == {"small", "large"}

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
