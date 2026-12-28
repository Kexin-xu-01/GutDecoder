import json

import numpy as np
import pandas as pd
import pytest

from gutdecoder.bench.classification import classification_metrics, load_predictions, read_patch_labels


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
    from gutdecoder.bench.classification import classify_patches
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
    summary = classify_patches(dataset, out, custom_encoder=TinyEncoder(), device="cpu",
                                  min_cells_per_class=1, batch_size=4)
    assert summary["accuracy_mean"] == pytest.approx(1.0)
    assert len(summary["accuracy_per_split"]) == 3
    preds = load_predictions(out / "split0")
    assert len(preds) == 6 and set(preds.columns) >= {"sample_id", "barcode", "label", "pred", "prob_A", "prob_B"}
    assert (preds["label"] == preds["pred"]).all()
    bundle = joblib.load(out / "split0" / "model.pkl")
    assert bundle["classes"] == ["A", "B"] and bundle["label_col"] == "cell_type"
    results = json.loads((out / "split0" / "results.json").read_text())
    counts = json.loads((out / "split0" / "summary.json").read_text())
    assert counts["n_train"] == 12 and counts["n_test"] == 6
    assert set(counts) > set(results)


def test_run_folder_matches_expression_benchmark(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from gutdecoder.bench import benchmark
    from gutdecoder.bench.classification import benchmark_classification
    from gutdecoder.bench.cpath_model_zoo import inference_models
    from gutdecoder.utils.cell_centered import create_cell_splits
    from gutdecoder.utils.inference_dump import load_inference_dump

    _tiny_dataset(tmp_path / "d", 3)
    create_cell_splits(tmp_path / "d")

    def factory(name):
        if name == "broken":
            raise RuntimeError("no such encoder")
        return lambda weights: _tiny_encoder(torch, [])
    monkeypatch.setattr(inference_models, "inf_encoder_factory", factory)
    monkeypatch.setattr(benchmark, "get_bench_weights", lambda root, name: None)
    run, perfs, failed = benchmark_classification(
        tmp_path / "d", tmp_path / "classification_results", ["enc1", "broken", "enc2"], device="cpu",
        embed_dir=tmp_path / "emb", min_cells_per_class=1, keep_classes=["A"], other_label="rest")
    assert run.name.startswith("run_") and failed == [("d", "broken")]
    assert {p.name for p in run.iterdir()} == {"d", "dataset_results.csv", "dataset_results.json"}
    assert {p.name for p in (run / "d" / "enc1" / "split0").iterdir()} == {
        "config.json", "results.json", "summary.json", "model.pkl", "inference_dump.pkl", "benchmark_manifest.json"}
    assert (run / "d" / "enc1" / "results_kfold.json").is_file()
    shared = [load_inference_dump(run / "d" / e / "split0" / "inference_dump.pkl")["targets_file"] for e in ("enc1", "enc2")]
    assert shared[0] == shared[1] and shared[0].startswith("../../_targets/")
    names = [r["encoder_name"] for r in json.loads((run / "d" / "enc_results.json").read_text())["results"]]
    assert sorted(names) == ["enc1", "enc2"]
    table = pd.read_csv(run / "dataset_results.csv")
    assert {"dataset", "metric", "enc1_mean", "enc1_std"} <= set(table.columns)
    preds = load_predictions(run / "d" / "enc2" / "split0")
    assert set(preds["label"]) == {"A", "rest"} and (preds["label"] == preds["pred"]).all()
    assert json.loads((run / "d" / "enc1" / "split0" / "config.json").read_text())["keep_classes"] == ["A"]


def test_load_predictions_reads_old_csv(tmp_path):
    old = pd.DataFrame({"sample_id": ["s"], "barcode": ["b"], "label": ["A"], "pred": ["B"], "prob_A": [.2], "prob_B": [.8]})
    old.to_csv(tmp_path / "predictions.csv", index=False)
    pd.testing.assert_frame_equal(load_predictions(tmp_path), old)


def _tiny_dataset(dataset, size, n=30):
    from gutdecoder.utils.cell_centered import prepare_cell_sample
    image = np.zeros((20, 20, 3), np.uint8)
    image[:, :10] = 220
    for s in range(3):
        labels = ["A", "B"] * (n // 2)
        xs = [3 if label == "A" else 16 for label in labels]
        prepare_cell_sample(image, _sample_adata(labels, xs), dataset, f"s{s}", target_patch_size=size, overwrite=True)


def _tiny_encoder(torch, calls):
    class TinyEncoder(torch.nn.Module):
        precision = torch.float32

        @staticmethod
        def eval_transforms(img):
            return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255

        def forward(self, images):
            calls.append(images.shape[-1])
            return images.mean(dim=(2, 3))
    return TinyEncoder()


def test_mlp_classifies_string_labels(tmp_path):
    torch = pytest.importorskip("torch")
    import joblib
    from gutdecoder.bench.classification import classify_patches
    from gutdecoder.utils.cell_centered import create_cell_splits

    _tiny_dataset(tmp_path / "d", 3)
    create_cell_splits(tmp_path / "d")
    classify_patches(tmp_path / "d", tmp_path / "out", custom_encoder=_tiny_encoder(torch, []),
                        device="cpu", method="mlp", min_cells_per_class=1)
    assert set(load_predictions(tmp_path / "out" / "split0")["pred"]) <= {"A", "B"}
    assert joblib.load(tmp_path / "out" / "split0" / "model.pkl")["classes"] == ["A", "B"]


def test_saved_embeddings_are_checked_against_the_patches(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from gutdecoder.bench import benchmark
    from gutdecoder.bench.classification import classify_patches
    from gutdecoder.bench.cpath_model_zoo import inference_models
    from gutdecoder.utils.cell_centered import create_cell_splits

    calls, dataset = [], tmp_path / "d"
    monkeypatch.setattr(inference_models, "inf_encoder_factory", lambda name: lambda weights: _tiny_encoder(torch, calls))
    monkeypatch.setattr(benchmark, "get_bench_weights", lambda *a: None)

    def run():
        calls.clear()
        classify_patches(dataset, tmp_path / "out", encoder="tiny", device="cpu", min_cells_per_class=1)
        return set(calls)

    _tiny_dataset(dataset, 3)
    create_cell_splits(dataset)
    assert run() == {3}
    assert run() == set()  # unchanged patches: cached
    saved = dataset / "ST_data_emb" / "d" / "tiny" / "s0.h5"

    # Interrupted runs left files with only the first rows: they are made again.
    import h5py
    with h5py.File(saved, "r+") as f:
        del f.attrs["patch_signature"]
        rows = {k: f[k][:7] for k in f}
        for k, v in rows.items():
            del f[k]
            f[k] = v
    assert run() == {3}
    with h5py.File(saved, "r+") as f:
        assert len(f["embeddings"]) == 30
        del f.attrs["patch_signature"]
    assert run() == set()  # complete file from before signatures were recorded

    # Two jobs writing at once left repeated rows: also made again.
    with h5py.File(saved, "r+") as f:
        rows = {k: np.concatenate([f[k][:], f[k][20:]]) for k in f}
        for k, v in rows.items():
            del f[k]
            f[k] = v
    assert run() == {3}
    with h5py.File(saved, "r+") as f:
        assert len(f["embeddings"]) == 30
        del f.attrs["patch_signature"]

    # Only the last batch survived: also made again.
    with h5py.File(saved, "r+") as f:
        rows = {k: f[k][20:] for k in f}
        for k, v in rows.items():
            del f[k]
            f[k] = v
    assert run() == {3}
    with h5py.File(saved, "r+") as f:
        assert len(f["embeddings"]) == 30
        del f.attrs["patch_signature"]

    _tiny_dataset(dataset, 5)  # other patches under the same dataset name
    with pytest.raises(ValueError, match="different patches"):
        run()
    with h5py.File(saved, "r+") as f:
        f.attrs["patch_signature"] = "cell_3px_0"
    with pytest.raises(ValueError, match="different patches"):
        run()


def test_patch_signature_ignores_image_storage(tmp_path):
    pytest.importorskip("tifffile").imwrite(tmp_path / "slide.tif", np.zeros((40, 40, 3), np.uint8))
    from gutdecoder.reader.cell_patching import CellCenteredPatcher
    from gutdecoder.utils.artifacts import patch_signature

    def write(name, centers, size=4, **kwargs):
        return patch_signature(CellCenteredPatcher(np.zeros((40, 40, 3), np.uint8), centers, size).to_h5(tmp_path / name, **kwargs))

    images = write("a.h5", [[9, 9], [20, 20]])
    assert images.startswith("cell_4px_")
    assert write("b.h5", [[9, 9], [20, 20]], coords_only=True, image_path=tmp_path / "slide.tif") == images
    assert write("c.h5", [[9, 9], [21, 20]]) != images
    assert write("d.h5", [[9, 9], [20, 20]], size=6) != images
