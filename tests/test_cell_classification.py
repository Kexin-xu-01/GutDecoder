import json

import numpy as np
import pandas as pd
import pytest

from gutdecoder.bench.cell_classification import classification_metrics, read_patch_labels


def _sample_adata(labels, xs):
    import anndata as ad
    n = len(labels)
    obs = pd.DataFrame({"cell_type": pd.Categorical(labels)}, index=[f"c{i}" for i in range(n)])
    adata = ad.AnnData(np.ones((n, 2), np.float32), obs=obs, var=pd.DataFrame(index=["G1", "G2"]))
    adata.obsm["spatial"] = np.column_stack([xs, np.full(n, 10)])
    return adata


def test_patch_labels_follow_barcode_order_and_keep_missing(tmp_path):
    path = tmp_path / "s.h5ad"
    _sample_adata(["A", None, "B"], [1, 2, 3]).write_h5ad(path)
    labels = read_patch_labels(path, ["c2", "c0", "c1"])
    assert labels[0] == "B" and labels[1] == "A" and pd.isna(labels[2])
    with pytest.raises(ValueError, match="absent"):
        read_patch_labels(path, ["nope"])
    with pytest.raises(KeyError, match="niche"):
        read_patch_labels(path, ["c0"], label_col="niche")


def test_metrics_cover_absent_classes():
    y = np.array(["A", "A", "B", "B"], dtype=object)
    pred = np.array(["A", "B", "B", "B"], dtype=object)
    proba = np.array([[.9, .1, 0], [.4, .6, 0], [.1, .9, 0], [.2, .8, 0]])
    m = classification_metrics(y, pred, proba, ["A", "B", "C"])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx(0.75)
    assert m["macro_auroc"] == pytest.approx(1.0)
    by_name = {c["name"]: c for c in m["per_class"]}
    assert by_name["C"]["support"] == 0 and by_name["C"]["auroc"] is None
    assert m["confusion_matrix"]["matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]


def test_classification_roundtrip_with_tiny_encoder(tmp_path):
    torch = pytest.importorskip("torch")
    import joblib
    from gutdecoder.bench.cell_classification import classify_cell_types
    from gutdecoder.utils.cell_centered import create_cell_splits, prepare_cell_sample

    # Bright left half = class A, dark right half = class B; one unlabelled cell per sample.
    image = np.zeros((20, 20, 3), np.uint8)
    image[:, :10] = 220
    image[:, 10:] = 20
    dataset = tmp_path / "dataset"
    for s in range(3):
        labels = ["A", "A", "A", "B", "B", "B", None]
        xs = [2, 4, 6, 13, 15, 17, 5]
        prepare_cell_sample(image, _sample_adata(labels, xs), dataset, f"s{s}", target_patch_size=3)
    create_cell_splits(dataset)

    class TinyEncoder(torch.nn.Module):
        precision = torch.float32

        @staticmethod
        def eval_transforms(img):
            return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255

        def forward(self, images):
            return images.mean(dim=(2, 3))

    out = tmp_path / "cls"
    summary = classify_cell_types(dataset, out, custom_encoder=TinyEncoder(), device="cpu",
                                  min_cells_per_class=1, batch_size=4)
    assert summary["accuracy"]["mean"] == pytest.approx(1.0)
    assert len(summary["accuracy"]["per_split"]) == 3
    preds = pd.read_csv(out / "split0" / "predictions.csv")
    assert len(preds) == 6 and set(preds.columns) >= {"sample_id", "barcode", "label", "pred", "prob_A", "prob_B"}
    assert (preds["label"] == preds["pred"]).all()
    bundle = joblib.load(out / "split0" / "model.pkl")
    assert bundle["classes"] == ["A", "B"] and bundle["label_col"] == "cell_type"
    results = json.loads((out / "split0" / "results.json").read_text())
    assert results["n_train"] == 12 and results["n_test"] == 6
