import re

import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use("Agg")

from gutdecoder.bench.classification import _merge_splits, _write_json, classification_metrics
from gutdecoder.utils.inference_dump import save_inference_dump
from gutdecoder.vis.classification import class_separation, generate_classification_plots, sample_scores


def _run(root, classes, label_col, other_label=None, n=40):
    """A run folder with 2 encoders x 2 splits (one sample each) and its patch files."""
    import h5py
    rng, perfs = np.random.default_rng(0), []
    (root / "data" / "ds" / "patches").mkdir(parents=True)
    codes = [f"p{i}" for i in range(n)]
    for i in range(2):
        with h5py.File(root / "data" / "ds" / "patches" / f"s{i}.h5", "w") as f:
            f["barcode"] = np.array(codes, dtype="S")
            f["coords"] = np.column_stack([np.arange(n) % 8, np.arange(n) // 8]) * 10
            f["coords"].attrs.update(patch_size_level0=10, level0_width=80, level0_height=50)
    for enc in ("e1", "e2"):
        results = []
        for i in range(2):
            d = root / "run_1" / "ds" / enc / f"split{i}"
            d.mkdir(parents=True)
            y = np.arange(n) % len(classes)
            p = rng.random((n, len(classes))) + 1.5 * np.eye(len(classes))[y]
            p /= p.sum(axis=1, keepdims=True)
            names = np.array(classes, dtype=object)
            save_inference_dump(d / "inference_dump.pkl", {
                "preds_all": p, "targets_all": np.eye(len(classes), dtype=np.int8)[y], "classes": classes,
                "test_sample_ids": [f"s{i}"], "test_sample_barcodes": [codes]}, root / "run_1" / "ds" / "_targets")
            results.append(classification_metrics(names[y], names[p.argmax(1)], p, classes))
            _write_json(d / "config.json", {"label_col": label_col, "other_label": other_label})
        kfold = _merge_splits(results)
        _write_json(root / "run_1" / "ds" / enc / "results_kfold.json", kfold)
        perfs.append({"encoder_name": enc, **{k: v for k, v in kfold.items() if k.endswith(("_mean", "_std"))}})
    _write_json(root / "run_1" / "dataset_results.json", {"results": [{"dataset_name": "ds", "results": perfs}]})
    pd.DataFrame({"sample_id": ["s0", "s1"], "disease_l1": ["a", "b"], "n_obs_in_tissue": [1, 2]}).to_csv(root / "meta.csv", index=False)
    return root / "run_1"


@pytest.mark.parametrize("classes, label_col, other, focus", [
    (["no", "yes"], "ens_neuron", None, {"ens_neuron"}),
    (["Glia", "Neuron", "Other"], "cell_type", "Other", {"Glia", "Neuron"}),
    (["A", "B", "C", "D"], "cell_type", None, {"A", "B", "C", "D"}),
])
def test_all_plots_for_each_kind_of_label(tmp_path, classes, label_col, other, focus):
    run = _run(tmp_path, classes, label_col, other)
    arts = generate_classification_plots(run, data_root=tmp_path / "data", metadata_csv=tmp_path / "meta.csv", image_template=None)
    expected = {"model_comparison", "class_barplot", "confusion_matrix", "precision_recall", "per_sample", "per_sample_by_disease_l1",
                "per_sample_class_f1", "per_sample_outcome", "f1_vs_n_obs_in_tissue", "spatial_overview", "plots_pdf"}
    assert set(arts) == expected | ({"class_separation"} if len(focus) > 1 else set())
    assert all(p.stat().st_size > 0 for p in arts.values())
    assert {p.name for p in (run / "plots" / "pred").iterdir()} == {"s0.pdf", "s1.pdf"}
    pages = re.findall(rb"/Type /Page\b", (run / "plots" / "pred" / "s0.pdf").read_bytes())
    assert len(pages) == 1 + len(focus)  # all classes, then one page per class of interest
    scores = pd.read_csv(run / "plots" / "per_sample_scores.csv")
    assert set(scores.loc[scores["of_interest"], "class"]) == focus


def test_sample_scores_and_separation():
    preds = pd.DataFrame({"sample_id": list("aaaabb"), "label": ["x", "x", "y", "y", "y", "y"], "pred": ["x", "y", "y", "y", "x", "y"],
                          "prob_x": [.9, .4, .1, .2, .8, .1], "prob_y": [.1, .6, .9, .8, .2, .9]})
    s = sample_scores(preds, ["x", "y"], ["x", "y"]).set_index(["test_sample", "class"])
    assert s.loc[("a", "x"), "f1"] == pytest.approx(2 / 3)
    assert np.isnan(s.loc[("b", "x"), "f1"]) and s.loc[("b", "x"), "false_alarm"] == 1  # absent, but predicted
    table = class_separation(preds, ["x", "y"])
    assert table["test_sample"].tolist() == ["a"] and table["auroc"].iloc[0] == 1  # b has one class only
