import json

import h5py
import numpy as np
import pandas as pd
import pytest

from gutdecoder.reader.cell_patching import CellCenteredPatcher
from gutdecoder.reader.xenium_cells import (
    SlideRegionArray, build_xenium_cell_sample, estimate_he_pixel_size, load_xenium_cells,
    process_xenium_directory, read_xenium_experiment, xenium_row_paths,
)

PIXEL_SIZE = 0.5  # morphology microns per pixel; H&E assumed registered to it (no alignment file)


def _write_10x_h5(path, barcodes, genes, counts):
    import scipy.sparse as sp
    m = sp.csc_matrix(counts.T)  # 10x stores features x barcodes
    feature_types = ["Gene Expression"] * len(genes) + ["Negative Control Codeword"]
    names = list(genes) + ["NegControlCodeword_0001"]
    m = sp.vstack([m, sp.csc_matrix((1, m.shape[1]), dtype=m.dtype)]).tocsc()
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g["data"], g["indices"], g["indptr"] = m.data.astype(np.int32), m.indices, m.indptr
        g["shape"] = np.array(m.shape)
        g["barcodes"] = np.array(barcodes, dtype="S")
        feat = g.create_group("features")
        feat["id"] = np.array(names, dtype="S")
        feat["name"] = np.array(names, dtype="S")
        feat["feature_type"] = np.array(feature_types, dtype="S")
        feat["genome"] = np.array(["Unknown"] * len(names), dtype="S")


@pytest.fixture
def xenium_sample(tmp_path):
    pytest.importorskip("pyarrow")
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("tiffslide")
    exp = tmp_path / "output-XETG"
    exp.mkdir()
    (exp / "experiment.xenium").write_text(json.dumps(
        {"pixel_size": PIXEL_SIZE, "run_name": "run1", "region_name": "Region_1", "panel_name": "5k"}))
    # pixel (x, y) positions; the last one lies outside the 64 x 48 H&E image
    px = np.array([[5, 5], [30, 20], [60, 40], [10, 40], [50, 10], [200, 200]], float)
    barcodes = [f"cell{i}" for i in range(len(px))]
    counts = np.array([[1, 2], [3, 0], [0, 0], [4, 4], [2, 1], [9, 9]])
    _write_10x_h5(exp / "cell_feature_matrix.h5", barcodes, ["G1", "G2"], counts)
    pd.DataFrame({"cell_id": barcodes[::-1], "x_centroid": px[::-1, 0] * PIXEL_SIZE,
                  "y_centroid": px[::-1, 1] * PIXEL_SIZE, "cell_area": np.arange(6.0)}
                 ).to_parquet(exp / "cells.parquet")
    image = (np.arange(48 * 64 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)
    img_path = tmp_path / "he.ome.tif"
    tifffile.imwrite(img_path, image, photometric="rgb", tile=(16, 16))
    return exp, img_path, image, px


def test_experiment_reads_from_folder_or_file(xenium_sample):
    exp = xenium_sample[0]
    assert read_xenium_experiment(exp)["pixel_size"] == PIXEL_SIZE
    assert read_xenium_experiment(exp / "experiment.xenium")["region_name"] == "Region_1"


def test_cells_join_parquet_in_matrix_order_and_drop_controls(xenium_sample):
    exp, _, _, px = xenium_sample
    adata = load_xenium_cells(exp)
    assert adata.var_names.tolist() == ["G1", "G2"]
    assert adata.obs_names.tolist() == [f"cell{i}" for i in range(6)]
    np.testing.assert_allclose(adata.obsm["spatial"], px)
    np.testing.assert_allclose(adata.obs["cell_area"], [5, 4, 3, 2, 1, 0])
    assert adata.uns["xenium"]["panel_name"] == "5k"


def test_pixel_size_estimate_recovers_rotation_and_scale():
    rng = np.random.default_rng(0)
    um = rng.uniform(0, 100, (50, 2))
    theta, mpp = 0.3, 0.2125
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    px = um @ rot.T / mpp + [10, 20]
    assert estimate_he_pixel_size(um, px) == pytest.approx(mpp)


def test_region_array_matches_numpy_slicing():
    image = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)

    class Slide:
        dimensions = (12, 10)

        def read_region(self, loc, level, size):
            (x, y), (w, h) = loc, size
            return np.dstack([image[y:y + h, x:x + w], np.full((h, w), 255, np.uint8)])  # RGBA

    arr = SlideRegionArray(Slide())
    assert arr.shape == (10, 12, 3)
    np.testing.assert_array_equal(arr[2:7, 3:11, :], image[2:7, 3:11, :])
    patcher = CellCenteredPatcher(arr, [[0, 0], [11, 9]], 4)
    for (patch, x, y) in patcher:
        np.testing.assert_array_equal(patch[2, 2], image[y, x])


def test_patcher_output_size_resizes_but_keeps_native_coords(tmp_path):
    patcher = CellCenteredPatcher(np.full((20, 20, 3), 7, np.uint8), [[10, 10]], 8, output_size=4)
    patch, _, _ = next(iter(patcher))
    assert patch.shape == (4, 4, 3) and (patch == 7).all()
    patcher.to_h5(tmp_path / "p.h5", ["c"])
    with h5py.File(tmp_path / "p.h5") as f:
        assert f["img"].shape == (1, 4, 4, 3)
        assert f["img"].attrs["patch_size_native"] == 8
        np.testing.assert_array_equal(f["coords"][:], [[6, 6]])


def test_build_sample_writes_hest_layout(xenium_sample, tmp_path):
    import anndata as ad
    exp, img_path, image, px = xenium_sample
    out = tmp_path / "xenium_data" / "XeniumPR1_cell" / "slide1" / "ROI1"
    rules = '{"type": "strip", "side": "left", "size": 8, "units": "px"}'  # drops cell0 (x=5)
    record = build_xenium_cell_sample(exp, img_path, out, rules=rules, target_patch_size=6,
                                      he_pixel_size=PIXEL_SIZE, plot=False)
    adata = ad.read_h5ad(out / "aligned_adata.h5ad")
    # cell5 outside image, cell0 excluded by rule, cell2 has zero counts
    assert adata.obs_names.tolist() == ["cell1", "cell3", "cell4"]
    with h5py.File(out / "patches" / "ROI1.h5") as f:
        assert f["barcode"].asstr()[:].ravel().tolist() == adata.obs_names.tolist()
        assert f["img"].shape == (3, 6, 6, 3)
        for patch, (x, y) in zip(f["img"][:], f["centers"][:]):
            np.testing.assert_array_equal(patch[3, 3], image[y, x])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["num_cells"] == 3 and metrics["fullres_px_width"] == 64
    assert metrics["xenium_region_name"] == "Region_1"
    assert (out / "aligned_fullres_HE.tif").resolve() == img_path.resolve()
    assert record["n_cells"] == 3
    with pytest.raises(FileExistsError):
        build_xenium_cell_sample(exp, img_path, out, plot=False)


def test_build_sample_estimates_pixel_size_and_resamples(xenium_sample, tmp_path):
    exp, img_path, _, _ = xenium_sample
    out = tmp_path / "ROI2"
    record = build_xenium_cell_sample(exp, img_path, out, target_patch_size=4, target_pixel_size=1.0,
                                      plot=False, link_image=False)
    assert record["pixel_size_um_estimated"] == pytest.approx(PIXEL_SIZE)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["patch_size_native_px"] == 8 and metrics["patch_size_px"] == 4


def _sheet_row(exp, img_path, **extra):
    row = {"Sample_ID": "XeniumPR1S1ROI3", "run": "PR1", "Slide": "SLIDE1", "Roi": 3,
           "directory": str(exp), "Directory": str(img_path.parent), "PostHnE": img_path.name,
           "alignment": "matrix.csv", "crop_100_um": np.nan}
    row.update(extra)
    return row


def test_row_paths_follow_hest_folder_convention(tmp_path):
    paths = xenium_row_paths(pd.Series(_sheet_row(tmp_path / "exp", tmp_path / "img" / "a.ome.tif")),
                             output_root=tmp_path / "out")
    assert paths["out_dir"] == tmp_path / "out" / "XeniumPR1_cell" / "slide1" / "ROI3"
    assert paths["name"] == "ROI3"
    assert paths["img_path"] == tmp_path / "img" / "a.ome.tif"
    assert paths["alignment_csv"] == tmp_path / "img" / "matrix.csv"
    assert paths["rules"] is None
    with pytest.raises(ValueError, match="alignment"):
        xenium_row_paths(pd.Series(_sheet_row(tmp_path, tmp_path / "a.tif", alignment=np.nan)))


def test_process_directory_reports_unknown_ids_and_failures(tmp_path):
    pytest.importorskip("openpyxl")
    xlsx = tmp_path / "sheet.xlsx"
    pd.DataFrame([_sheet_row(tmp_path / "missing", tmp_path / "missing.tif")]).to_excel(xlsx, index=False)
    with pytest.raises(KeyError, match="NOPE"):
        process_xenium_directory(xlsx, ["NOPE"], output_root=tmp_path / "out")
    with pytest.raises(RuntimeError, match="XeniumPR1S1ROI3"):
        process_xenium_directory(xlsx, output_root=tmp_path / "out", plot=False)
