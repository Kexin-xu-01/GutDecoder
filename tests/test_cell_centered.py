import json

import h5py
import numpy as np
import pandas as pd
import pytest

from gutdecoder.reader.cell_patching import CellCenteredPatcher, extract_spatial_positions
from gutdecoder.utils.cell_centered import (
    create_cell_splits, prepare_cell_sample, prepare_spatialdata_sample,
)


def test_centroids_use_requested_order_and_accept_string_ids():
    labels = np.array([[0, 7, 7, 0], [2, 0, 0, 900000000]], dtype=np.int64)
    np.testing.assert_array_equal(extract_spatial_positions({"HE_nuc_original": labels}, ["900000000", "7", 2]),
                                  [[3, 1], [1, 0], [0, 1]])
    with pytest.raises(ValueError, match="absent"):
        extract_spatial_positions({"HE_nuc_original": labels}, [99])
    with pytest.raises(ValueError, match="absent"):
        extract_spatial_positions({"HE_nuc_original": labels}, [0])


@pytest.mark.parametrize("size", [3, 4, 9])
def test_crops_stay_centered_at_all_edges(size):
    image = np.arange(5 * 6 * 3, dtype=np.uint8).reshape(5, 6, 3)
    centres = np.array([[0, 0], [5, 0], [0, 4], [5, 4], [2, 2]])
    patcher = CellCenteredPatcher(image, centres, size)
    for patch, x, y in patcher:
        np.testing.assert_array_equal(patch[size // 2, size // 2], image[y, x])
        for j in range(size):
            for i in range(size):
                xx, yy = x + i - size // 2, y + j - size // 2
                np.testing.assert_array_equal(patch[j, i], image[yy, xx] if 0 <= xx < 6 and 0 <= yy < 5 else [0, 0, 0])


def test_hdf5_utf8_ids_coordinates_and_failed_replacement(tmp_path):
    path = tmp_path / "cells.h5"
    patcher = CellCenteredPatcher(np.ones((6, 6, 3), dtype=np.uint8), [[0, 0], [4, 4]], 4)
    patcher.to_h5(path, ["a", "long-β-cell"])
    with h5py.File(path) as f:
        assert f["barcode"].asstr()[:].ravel().tolist() == ["a", "long-β-cell"]
        assert f["barcode"].id == f["barcodes"].id
        np.testing.assert_array_equal(f["coords"][:], [[-2, -2], [2, 2]])
        np.testing.assert_array_equal(f["centers"][:], [[0, 0], [4, 4]])
    original = path.read_bytes()
    with pytest.raises(ValueError, match="barcodes"):
        patcher.to_h5(path, ["same", "same"])
    assert path.read_bytes() == original


@pytest.mark.parametrize("coords", [[[np.nan, 0]], [[-1, 0]], [[6, 0]]])
def test_invalid_centres_fail(coords):
    with pytest.raises(ValueError):
        CellCenteredPatcher(np.zeros((6, 6, 3), dtype=np.uint8), coords)


def make_adata():
    import anndata as ad
    result = ad.AnnData(np.array([[1., 2.], [3., 4.], [5., 6.]]),
                        obs=pd.DataFrame({"cell_id": [7, 2, 4]}, index=["cell-z", "a", "long-β-cell"]),
                        var=pd.DataFrame({"gene_symbols": ["G1", "G2"]}, index=["id1", "id2"]))
    result.obsm["spatial"] = np.array([[3, 2], [0, 0], [4, 4]])
    return result


def test_prepare_preserves_barcode_expression_alignment_and_counts(tmp_path):
    import anndata as ad
    expression = make_adata()
    record = prepare_cell_sample(np.zeros((6, 6, 3), dtype=np.uint8), expression,
                                 tmp_path, "sample", size_subset=2, target_patch_size=3)
    actual = ad.read_h5ad(record["expr_path"])
    with h5py.File(record["patches_path"]) as f:
        barcodes = f["barcode"].asstr()[:].ravel().tolist()
        assert barcodes == actual.obs_names.tolist()
        np.testing.assert_array_equal(actual.X, expression[barcodes].X)
        np.testing.assert_array_equal(f["centers"][:], actual.obsm["spatial"])
    with pytest.raises(FileExistsError):
        prepare_cell_sample(np.zeros((6, 6, 3), dtype=np.uint8), expression, tmp_path, "sample")


def test_spatialdata_adapter_matches_table_order_and_keeps_input(tmp_path):
    labels = np.zeros((1, 6, 6), dtype=np.int32)
    labels[0, 0, 0], labels[0, 2, 3], labels[0, 4, 4] = 2, 7, 4
    expression = make_adata()
    sdata = {"anucleus": expression, "HE_nuc_original": labels,
             "HE_original": np.ones((3, 6, 6), dtype=np.uint8)}
    record = prepare_spatialdata_sample(sdata, tmp_path, "sample", target_patch_size=3)
    with h5py.File(record["patches_path"]) as f:
        np.testing.assert_array_equal(f["centers"][:], [[3, 2], [0, 0], [4, 4]])
    assert expression.var_names.tolist() == ["id1", "id2"]


def test_group_splits_cover_all_samples_without_patient_leakage(tmp_path):
    ids = ["p1-a", "p1-b", "p2", "p3", "p4"]
    groups = {sid: sid.split("-")[0] for sid in ids}
    for directory, suffix in [("patches", ".h5"), ("adata", ".h5ad")]:
        (tmp_path / directory).mkdir()
        for sid in ids:
            (tmp_path / directory / (sid + suffix)).touch()
    plan = create_cell_splits(tmp_path, groups=groups, n_folds=3)
    assert sorted(sid for _, test in plan for sid in test) == ids
    for i, (train, test) in enumerate(plan):
        assert not {groups[sid] for sid in train} & {groups[sid] for sid in test}
        frame = pd.read_csv(tmp_path / "splits" / f"test_{i}.csv")
        assert frame.sample_id.tolist() == test
    with pytest.raises(FileExistsError):
        create_cell_splits(tmp_path, groups=groups, n_folds=2)


def test_tiny_cpu_training_roundtrip(tmp_path):
    import torch
    import joblib
    from gutdecoder.bench.cell_centered import train_cell_centered

    dataset = tmp_path / "dataset"
    for i in range(2):
        expression = make_adata()
        image = np.arange(6 * 6 * 3, dtype=np.uint8).reshape(6, 6, 3) + i
        prepare_cell_sample(image, expression, dataset, f"s{i}", target_patch_size=3)
    create_cell_splits(dataset)
    (dataset / "var_genes.json").write_text(json.dumps({"genes": ["id1", "id2"]}))

    class TinyEncoder(torch.nn.Module):
        precision = torch.float32

        @staticmethod
        def eval_transforms(image):
            return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255

        def forward(self, images):
            return images.mean(dim=(2, 3))

    output = tmp_path / "models"
    metrics = train_cell_centered(dataset, output, custom_encoder=TinyEncoder(), device="cpu", batch_size=2)
    assert len(metrics["mean_per_split"]) == 2
    bundle = joblib.load(output / "split0" / "model.pkl")
    assert bundle["regression_model"].predict(np.ones((3, 3))).shape == (3, 2)
    config = json.loads((output / "split0" / "config.json").read_text())
    assert config["normalize"] is False
    assert config["library_size_normalize"] is False


def test_lazy_patch_failure_keeps_existing_file(tmp_path):
    path = tmp_path / "patches.h5"
    path.write_bytes(b"existing output")

    class FailingImage:
        shape = (6, 6, 3)
        dtype = np.dtype("uint8")

        def __getitem__(self, key):
            raise OSError("image read failed")

    with pytest.raises(OSError, match="image read failed"):
        CellCenteredPatcher(FailingImage(), [[2, 2]], 3).to_h5(path)
    assert path.read_bytes() == b"existing output"


def test_dataset_preparation_intersects_genes_and_subsets_each_sample(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from gutdecoder.utils.cell_centered import prepare_cell_centered_dataset

    def read_zarr(path):
        expression = make_adata()
        expression.var["gene_symbols"] = ["G1", "G2" if Path(path).stem == "s0" else "G3"]
        labels = np.zeros((1, 6, 6), dtype=np.int32)
        labels[0, 0, 0], labels[0, 2, 3], labels[0, 4, 4] = 2, 7, 4
        return {"anucleus": expression, "HE_nuc_original": labels,
                "HE_original": np.ones((3, 6, 6), dtype=np.uint8)}

    from pathlib import Path
    monkeypatch.setitem(sys.modules, "spatialdata", SimpleNamespace(read_zarr=read_zarr))
    output = tmp_path / "dataset"
    records = prepare_cell_centered_dataset(tmp_path / "raw", output, ["s0", "s1"], size_subset=2)
    assert [record["n_cells"] for record in records] == [2, 2]
    assert json.loads((output / "var_genes.json").read_text())["genes"] == ["G1"]
    assert len(list((output / "splits").glob("test_*.csv"))) == 2
