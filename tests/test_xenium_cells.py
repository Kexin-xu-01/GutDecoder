import json
from pathlib import Path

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


def _write_labels(path, index, xy_um, labels, **cols):
    import anndata as ad
    obs = pd.DataFrame({"x": xy_um[:, 0], "y": xy_um[:, 1],
                        "CellAnnotation.Level0": pd.Categorical(labels),
                        "CellAnnotation.Level1": pd.Categorical([f"{v}-fine" for v in labels]), **cols},
                       index=index)
    ad.AnnData(np.zeros((len(index), 1), np.float32), obs=obs).write_h5ad(path)


def test_labels_match_by_id_column(tmp_path):
    from gutdecoder.reader.xenium_cells import attach_cell_labels, read_cell_labels
    import anndata as ad
    cells = ad.AnnData(np.ones((3, 1)), obs=pd.DataFrame(
        {"x_centroid": [0., 10, 20], "y_centroid": [0., 0, 0]}, index=["a-1", "b-1", "c-1"]))
    path = tmp_path / "lab.h5ad"
    _write_labels(path, ["SEU-1", "SEU-2"], np.array([[99., 99], [99, 99]]), ["T", "B"],
                  cell=["c-1", "a-1"])
    summary = attach_cell_labels(cells, read_cell_labels(path))
    assert summary["label_match_method"] == "id" and summary["n_labelled_cells"] == 2
    assert cells.obs["cell_type"].tolist()[0] == "B" and cells.obs["cell_type"].tolist()[2] == "T"
    assert pd.isna(cells.obs["cell_type"].iloc[1])
    assert cells.obs["CellAnnotation.Level1"].iloc[2] == "T-fine"


def test_labels_fall_back_to_nearest_centroid(tmp_path):
    from gutdecoder.reader.xenium_cells import attach_cell_labels, read_cell_labels
    import anndata as ad
    cells = ad.AnnData(np.ones((3, 1)), obs=pd.DataFrame(
        {"x_centroid": [0., 10, 20], "y_centroid": [0., 0, 0]}, index=["a", "b", "c"]))
    path = tmp_path / "lab.h5ad"
    _write_labels(path, ["baysor-1", "baysor-2"], np.array([[1., 1], [19, 0]]), ["Epi", "Mac"])
    summary = attach_cell_labels(cells, read_cell_labels(path), max_dist_um=3)
    assert summary["label_match_method"] == "nearest"
    labels = cells.obs["cell_type"]
    assert labels.iloc[0] == "Epi" and pd.isna(labels.iloc[1]) and labels.iloc[2] == "Mac"
    assert cells.obs["label_match_dist_um"].iloc[2] == pytest.approx(1.0)


def test_build_sample_with_labels(xenium_sample, tmp_path):
    import anndata as ad
    exp, img_path, _, px = xenium_sample
    labels = tmp_path / "XeniumPR1S1ROI1.h5ad"
    um = px * PIXEL_SIZE
    _write_labels(labels, [f"seg{i}" for i in range(3)], um[[1, 3, 4]] + 0.5, ["T", "B", "T"])
    out = tmp_path / "ROI1"
    build_xenium_cell_sample(exp, img_path, out, labels_h5ad=labels, he_pixel_size=PIXEL_SIZE,
                             plot=False, drop_unlabelled=True, cell_source="xenium")
    adata = ad.read_h5ad(out / "aligned_adata.h5ad")
    assert adata.obs_names.tolist() == ["cell1", "cell3", "cell4"]
    assert adata.obs["cell_type"].tolist() == ["T", "B", "T"]
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["has_cell_labels"] and metrics["n_labelled_cells"] == 3
    assert metrics["cell_source"] == "xenium" and metrics["label_match_method"] == "nearest"
    assert metrics["label_annotation_col"] == "CellAnnotation.Level0"


def test_row_paths_pick_up_optional_labels(tmp_path):
    row = _sheet_row(tmp_path / "exp", tmp_path / "a.tif", h5ad="/lab/XeniumPR1S1ROI3.h5ad")
    assert xenium_row_paths(pd.Series(row))["labels_h5ad"] == Path("/lab/XeniumPR1S1ROI3.h5ad")
    assert xenium_row_paths(pd.Series(_sheet_row(tmp_path / "exp", tmp_path / "a.tif")))["labels_h5ad"] is None


def test_build_sample_uses_labelled_cells_themselves(xenium_sample, tmp_path):
    import anndata as ad
    import scipy.sparse as sp
    exp, img_path, image, _ = xenium_sample
    # three Baysor-style cells (microns), one outside the 64 x 48 image; plus a control feature
    um = np.array([[4., 3], [20, 15], [25, 20], [100, 100]])
    counts = np.array([[2, 0, 1], [1, 3, 0], [0, 4, 0], [5, 5, 0]], dtype=np.float32)
    obs = pd.DataFrame({"x": um[:, 0], "y": um[:, 1], "area": [10., 20, 30, 40],
                        "nCount_xenium": counts.sum(1),
                        "CellAnnotation.Level0": pd.Categorical(["Epi", "Mac", "T", "B"])},
                       index=["CR1-1", "CR1-2", "CR1-3", "CR1-4"])
    lab = ad.AnnData(np.log1p(counts), obs=obs,
                     var=pd.DataFrame(index=["G1", "G2", "NegControlProbe_1"]))
    lab.layers["counts"] = sp.csr_matrix(counts)
    labels = tmp_path / "XeniumR2S1ROI1.h5ad"
    lab.write_h5ad(labels)

    out = tmp_path / "ROI1"
    build_xenium_cell_sample(exp, img_path, out, labels_h5ad=labels, he_pixel_size=PIXEL_SIZE,
                             target_patch_size=4, plot=False)
    adata = ad.read_h5ad(out / "aligned_adata.h5ad")
    assert adata.obs_names.tolist() == ["CR1-1", "CR1-2", "CR1-3"]
    assert adata.var_names.tolist() == ["G1", "G2"]
    np.testing.assert_array_equal(adata.X.toarray(), counts[:3, :2])
    assert adata.obs["cell_type"].tolist() == ["Epi", "Mac", "T"]
    np.testing.assert_allclose(adata.obsm["spatial"], um[:3] / PIXEL_SIZE)
    with h5py.File(out / "patches" / "ROI1.h5") as f:
        assert f["barcode"].asstr()[:].ravel().tolist() == ["CR1-1", "CR1-2", "CR1-3"]
        x, y = f["centers"][0]
        np.testing.assert_array_equal(f["img"][0][2, 2], image[y, x])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["cell_source"] == "labelled" and metrics["counts_from"] == "layers['counts']"


def test_labelled_cells_require_integer_counts(xenium_sample, tmp_path):
    import anndata as ad
    from gutdecoder.reader.xenium_cells import load_labelled_cells
    exp = xenium_sample[0]
    obs = pd.DataFrame({"x": [1., 2], "y": [1., 2], "CellAnnotation.Level0": ["a", "b"]}, index=["c1", "c2"])
    path = tmp_path / "norm.h5ad"
    ad.AnnData(np.array([[0.5, 1.2], [0.1, 0.0]], np.float32), obs=obs).write_h5ad(path)
    with pytest.raises(ValueError, match="integer counts"):
        load_labelled_cells(path, exp)


def test_label_only_h5ad_takes_xenium_counts_by_cell_id(xenium_sample, tmp_path):
    """Like XeniumPR11S1ROI7.h5ad: no X, Xenium cell IDs, niche labels, micron centroids."""
    import anndata as ad
    exp, img_path, _, px = xenium_sample
    keep = [4, 1, 3]  # labelled subset, in a different order than the Xenium matrix
    um = px[keep] * PIXEL_SIZE
    obs = pd.DataFrame({"cell_id": [f"cell{i}" for i in keep],
                        "cell_centroid_x": um[:, 0], "cell_centroid_y": um[:, 1],
                        "niches": pd.Categorical(["Crypt base", "Upper crypt", "Mesentery"]),
                        "niches_ENS_split": pd.Categorical(["Crypt base", "Upper crypt", "Mesentery"]),
                        "neural_niche_id": pd.Categorical([np.nan, "SLIDE1:P044", np.nan])},
                       index=[f"cell{i}" for i in keep])
    lab = ad.AnnData(obs=obs)
    lab.obsm["spatial"] = um
    labels = tmp_path / "XeniumPR11S1ROI7.h5ad"
    lab.write_h5ad(labels)

    out = tmp_path / "ROI7"
    build_xenium_cell_sample(exp, img_path, out, labels_h5ad=labels, he_pixel_size=PIXEL_SIZE,
                             target_patch_size=4, plot=False)
    adata = ad.read_h5ad(out / "aligned_adata.h5ad")
    assert adata.obs_names.tolist() == ["cell4", "cell1", "cell3"]
    assert adata.obs["cell_type"].tolist() == ["Crypt base", "Upper crypt", "Mesentery"]
    assert adata.obs["neural_niche_id"].iloc[1] == "SLIDE1:P044"
    np.testing.assert_array_equal(adata.X.toarray(), [[2, 1], [3, 0], [4, 4]])
    np.testing.assert_allclose(adata.obs["label_centroid_offset_um"], 0)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["counts_from"].startswith("cell_feature_matrix.h5")
    assert metrics["label_annotation_col"] == "niches"
