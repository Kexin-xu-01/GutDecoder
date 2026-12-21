"""Cell-level HEST samples from Xenium experiments (``experiment.xenium`` + post-Xenium H&E).

Takes the same inputs as HEST's ``XeniumReader`` (Xenium output folder, H&E image, alignment
matrix) and the same metadata sheet as ``03_read_xenium.py`` / ``spot_pooling``
(``metadata/xenium_directory.xlsx``). It writes a sample folder in the HEST layout, keeping one
observation per segmented cell instead of pooling transcripts into pseudo-spots:

    <output_root>/Xenium<run><suffix>/slide<slide>/ROI<roi>/
        aligned_adata.h5ad        cells x genes raw counts; obsm['spatial'] = H&E pixel (x, y)
        aligned_fullres_HE.tif    symlink to the source H&E image
        metrics.json              HEST-style sample metadata
        patches/ROI<roi>.h5       cell-centred H&E crops; barcode == aligned_adata.obs_names
        spatial_plots/cells.png   optional overview

These folders are discovered by ``gutdecoder.utils.prepare_eval_data.create_benchmark_data_multislide``
exactly like HEST spot samples, so the downstream benchmark/inference steps are unchanged.

CLI (one or more Sample_IDs from the sheet; all rows when none are given):

    python -m gutdecoder.reader.xenium_cells XeniumPR1S1ROI1 --target-patch-size 32
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from gutdecoder.config import XENIUM_DATA_ROOT, XENIUM_DIRECTORY_XLSX
from gutdecoder.reader.cell_patching import CellCenteredPatcher
from gutdecoder.reader.rules import parse_crop_rules
from gutdecoder.reader.sample_meta import SampleRow

__all__ = [
    "read_xenium_experiment",
    "load_xenium_cells",
    "read_cell_labels",
    "attach_cell_labels",
    "load_labelled_cells",
    "estimate_he_pixel_size",
    "SlideRegionArray",
    "open_he_image",
    "build_xenium_cell_sample",
    "xenium_row_paths",
    "process_xenium_directory",
]

_EXPERIMENT_KEYS = ("run_name", "region_name", "panel_name", "panel_organism", "panel_tissue_type",
                    "panel_num_targets_predesigned", "panel_num_targets_custom", "num_cells",
                    "instrument_sw_version", "analysis_sw_version", "pixel_size")


def read_xenium_experiment(path) -> dict:
    """Parse ``experiment.xenium`` (JSON); ``path`` may be the file or the Xenium output folder."""
    path = Path(path)
    if path.is_dir():
        path = path / "experiment.xenium"
    with open(path) as f:
        meta = json.load(f)
    if "pixel_size" not in meta:
        raise KeyError(f"'pixel_size' missing from {path}")
    return meta


_CONTROL_PATTERN = "Codeword|NegControl|BLANK|Intergenic|UnassignedCodeword|DeprecatedCodeword"


def _decode(values) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def _to_he_pixels(um_xy: np.ndarray, alignment_csv, pixel_size_morph: float) -> np.ndarray:
    """Xenium micron coordinates -> H&E pixel (x, y), using HEST's alignment convention."""
    if alignment_csv is None:
        # H&E already registered to the morphology image.
        return um_xy / float(pixel_size_morph)
    from hest.utils import align_xenium_df, read_xenium_alignment

    df = pd.DataFrame(um_xy, columns=["x_centroid", "y_centroid"])
    df = align_xenium_df(
        df,
        alignment_matrix=read_xenium_alignment(str(alignment_csv)),
        pixel_size_morph=pixel_size_morph,
        x_key="x_centroid",
        y_key="y_centroid",
        to_dapi=False,
        x_key_dist="he_x",
        y_key_dist="he_y",
    )
    return df[["he_x", "he_y"]].to_numpy(dtype=float)


def load_xenium_cells(experiment_dir, alignment_csv=None, *,
                      feature_matrix_name: str = "cell_feature_matrix.h5",
                      cells_name: str = "cells.parquet",
                      drop_codeword: bool = True):
    """Cells x genes AnnData of a Xenium output folder, with centroids aligned to the H&E.

    Counts come from ``cell_feature_matrix.h5`` (gene-expression features only); per-cell
    columns of ``cells.parquet`` are added to ``.obs``. ``obs['x_centroid'/'y_centroid']`` stay in
    microns; ``obs['he_x'/'he_y']`` and ``obsm['spatial']`` are H&E level-0 pixels.
    """
    import scanpy as sc

    experiment_dir = Path(experiment_dir)
    experiment = read_xenium_experiment(experiment_dir)
    adata = sc.read_10x_h5(str(experiment_dir / feature_matrix_name), gex_only=True)
    adata.obs_names = _decode(adata.obs_names)
    adata.var_names_make_unique()
    if drop_codeword:
        adata = adata[:, ~adata.var_names.str.contains(_CONTROL_PATTERN, case=False)].copy()

    cells = pd.read_parquet(experiment_dir / cells_name)
    cells.index = pd.Index(_decode(cells["cell_id"]), name=None)
    cells = cells.drop(columns="cell_id")
    missing = adata.obs_names.difference(cells.index)
    if len(missing):
        raise ValueError(f"{len(missing)} cells in {feature_matrix_name} are absent from {cells_name}")
    obs = cells.loc[adata.obs_names].copy()
    for col in obs.columns:
        if obs[col].dtype == object and obs[col].map(lambda v: isinstance(v, bytes)).any():
            obs[col] = _decode(obs[col])
    adata.obs = obs

    um_xy = adata.obs[["x_centroid", "y_centroid"]].to_numpy(dtype=float)
    he_xy = _to_he_pixels(um_xy, alignment_csv, experiment["pixel_size"])
    adata.obs["he_x"], adata.obs["he_y"] = he_xy[:, 0], he_xy[:, 1]
    adata.obsm["spatial"] = he_xy
    adata.obs["total_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
    adata.uns["xenium"] = {k: experiment[k] for k in _EXPERIMENT_KEYS
                           if k in experiment and isinstance(experiment[k], (str, int, float))}
    return adata


_ID_COLUMNS = ("cell_id", "cell", "index_safe")
_LABEL_PATTERN = r"(CellAnnotation|Annotation_Level|predicted\.id|cell_type|niche)"


def read_cell_labels(path, annotation_col: str = "CellAnnotation.Level0",
                     label_cols=None) -> pd.DataFrame:
    """Per-cell labels and micron centroids from a labelled h5ad (only ``.obs`` is read).

    Returns a frame indexed like the h5ad with ``cell_type`` (from ``annotation_col``; falls back
    to ``predicted.id`` / ``cell_type``), the other label columns (``label_cols``, default every
    column starting with CellAnnotation / Annotation_Level / predicted.id / niche),
    ``label_x``/``label_y`` (microns) and any cell-ID columns.
    """
    import anndata as ad

    labelled = ad.read_h5ad(path, backed="r")
    try:
        obs = labelled.obs.copy()
    finally:
        labelled.file.close()
    return _label_frame(obs, annotation_col, label_cols, path)


def _label_frame(obs: pd.DataFrame, annotation_col, label_cols, path) -> pd.DataFrame:
    from gutdecoder.reader.h5ad_reader import pick_spatial_xy_columns

    if label_cols is None:
        label_cols = [c for c in obs.columns if re.search(_LABEL_PATTERN, str(c), flags=re.IGNORECASE)]
    source = next((c for c in (annotation_col, "predicted.id", "cell_type", "niches", "niche", *label_cols)
                   if c and c in obs.columns), None)
    if source is None:
        raise KeyError(f"{path}: no '{annotation_col}' or other annotation column in obs")
    if source != annotation_col:
        logger.warning(f"{Path(str(path)).name}: '{annotation_col}' not found; using '{source}' as cell_type")
    x_col, y_col = pick_spatial_xy_columns(obs)
    out = pd.DataFrame(index=pd.Index(_decode(obs.index)))
    out["cell_type"] = obs[source].astype(str).where(obs[source].notna()).to_numpy()
    for col in label_cols:
        if col != "cell_type" and col in obs.columns:
            out[col] = obs[col].astype(str).where(obs[col].notna()).to_numpy()
    out["label_x"] = obs[x_col].to_numpy(dtype=float)
    out["label_y"] = obs[y_col].to_numpy(dtype=float)
    for col in _ID_COLUMNS:
        if col in obs.columns:
            out[f"_id_{col}"] = _decode(obs[col])
    out.attrs["annotation_col"] = source
    return out


def attach_cell_labels(adata, labels: pd.DataFrame, *, max_dist_um: float = 5.0,
                       match: str = "auto", min_id_overlap: float = 0.5) -> dict:
    """Copy label columns from ``labels`` (see ``read_cell_labels``) onto Xenium cells in place.

    ``match='id'`` pairs cells by ID (h5ad index or its cell_id / cell / index_safe column);
    ``'nearest'`` takes the nearest labelled centroid within ``max_dist_um`` microns, for labels
    from another segmentation (e.g. Baysor). ``'auto'`` uses IDs when at least
    ``min_id_overlap`` of labelled cells are found among ``adata.obs_names``, else nearest.
    Unmatched cells get NaN. Returns a summary dict.
    """
    label_cols = [c for c in labels.columns if c not in ("label_x", "label_y") and not c.startswith("_id_")]
    method, matched = None, None
    if match in ("auto", "id"):
        obs_names = pd.Index(adata.obs_names)
        candidates = [pd.Index(labels.index)] + [pd.Index(labels[c]) for c in labels.columns if c.startswith("_id_")]
        best = max(candidates, key=lambda ids: ids.isin(obs_names).mean())
        overlap = float(best.isin(obs_names).mean()) if len(best) else 0.0
        if match == "id" or overlap >= min_id_overlap:
            if not best.is_unique:
                raise ValueError("Labelled cell IDs are not unique")
            pos = best.get_indexer(obs_names)
            method, matched = "id", pos
    if method is None:
        if match not in ("auto", "nearest"):
            raise ValueError(f"Unknown match mode: {match!r}")
        from scipy.spatial import cKDTree
        tree = cKDTree(labels[["label_x", "label_y"]].to_numpy())
        dist, pos = tree.query(adata.obs[["x_centroid", "y_centroid"]].to_numpy(dtype=float),
                               distance_upper_bound=max_dist_um)
        pos = np.where(np.isfinite(dist), pos, -1)
        adata.obs["label_match_dist_um"] = np.where(pos >= 0, dist, np.nan)
        method, matched = "nearest", pos
    ok = matched >= 0
    for col in label_cols:
        values = np.full(adata.n_obs, np.nan, dtype=object)
        values[ok] = labels[col].to_numpy(dtype=object)[matched[ok]]
        adata.obs[col] = pd.Categorical(values)
    summary = {"label_match_method": method, "n_labelled_cells": int(ok.sum()),
               "frac_labelled_cells": float(ok.mean()) if len(ok) else 0.0,
               "label_annotation_col": labels.attrs.get("annotation_col"),
               "label_columns": label_cols}
    if method == "nearest":
        summary["label_max_dist_um"] = float(max_dist_um)
    return summary


def _is_count_matrix(matrix) -> bool:
    import scipy.sparse as sp
    values = matrix.data if sp.issparse(matrix) else np.asarray(matrix)
    values = np.asarray(values).ravel()[:5_000_000]
    return values.size == 0 or (np.all(values >= 0) and np.all(np.mod(values, 1) == 0))


def load_labelled_cells(path, experiment_dir, alignment_csv=None, *,
                        annotation_col: str = "CellAnnotation.Level0", label_cols=None,
                        drop_codeword: bool = True, counts_tolerance: float = 0.01):
    """Use the cells of a labelled h5ad (e.g. Baysor segmentation) as the observations.

    Raw counts are taken from the first integer-valued matrix among ``layers['counts']``,
    ``raw.X`` and ``X``; a ValueError is raised if none is (normalised data would be
    re-normalised by the benchmark). When ``obs['nCount_xenium']`` exists, per-cell totals are
    checked against it. Centroids (microns, e.g. obs ``x``/``y``) are aligned to the H&E with the
    experiment's pixel size and alignment matrix. Returns AnnData in the same form as
    ``load_xenium_cells`` plus ``cell_type`` and the other annotation columns.
    """
    import anndata as ad
    import scipy.sparse as sp

    experiment = read_xenium_experiment(experiment_dir)
    src = ad.read_h5ad(path)
    if src.X is None or src.n_vars == 0:
        return _labelled_cells_with_xenium_counts(src, path, experiment_dir, alignment_csv,
                                                  annotation_col, label_cols)
    candidates = []
    if "counts" in src.layers:
        candidates.append(("layers['counts']", src.layers["counts"], src.var_names))
    if src.raw is not None:
        candidates.append(("raw.X", src.raw.X, src.raw.var_names))
    candidates.append(("X", src.X, src.var_names))
    chosen = next(((n, m, v) for n, m, v in candidates if _is_count_matrix(m)), None)
    if chosen is None:
        raise ValueError(f"{path}: none of {[n for n, _, _ in candidates]} holds integer counts")
    source_name, matrix, var_names = chosen
    matrix = sp.csr_matrix(matrix, dtype=np.float32)
    totals_all = np.asarray(matrix.sum(axis=1)).ravel()
    if "nCount_xenium" in src.obs.columns:
        expected = src.obs["nCount_xenium"].to_numpy(dtype=float)
        bad = np.abs(totals_all - expected) > np.maximum(1.0, counts_tolerance * expected)
        if bad.mean() > counts_tolerance:
            logger.warning(f"{Path(path).name}: {source_name} totals differ from nCount_xenium in "
                           f"{bad.mean():.1%} of cells; check that it holds raw counts")

    obs = src.obs.copy()
    obs.index = pd.Index(_decode(obs.index))
    if not obs.index.is_unique:
        raise ValueError(f"{path}: cell IDs (obs index) are not unique")
    labels = _label_frame(obs, annotation_col, label_cols, path)
    adata = ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=pd.Index(_decode(var_names))))
    adata.var_names_make_unique()
    if drop_codeword:
        adata = adata[:, ~adata.var_names.str.contains(_CONTROL_PATTERN, case=False)].copy()
    for col in [c for c in labels.columns if not c.startswith("_id_") and c not in ("label_x", "label_y")]:
        adata.obs[col] = pd.Categorical(labels[col].to_numpy(dtype=object))
    adata.obs["x_centroid"] = labels["label_x"].to_numpy()
    adata.obs["y_centroid"] = labels["label_y"].to_numpy()
    he_xy = _to_he_pixels(adata.obs[["x_centroid", "y_centroid"]].to_numpy(dtype=float),
                          alignment_csv, experiment["pixel_size"])
    adata.obs["he_x"], adata.obs["he_y"] = he_xy[:, 0], he_xy[:, 1]
    adata.obsm["spatial"] = he_xy
    adata.obs["total_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
    adata.uns["xenium"] = {k: experiment[k] for k in _EXPERIMENT_KEYS
                           if k in experiment and isinstance(experiment[k], (str, int, float))}
    adata.uns["cell_source"] = {"labels_h5ad": str(path), "counts_from": source_name,
                                "annotation_col": labels.attrs.get("annotation_col")}
    return adata


def _labelled_cells_with_xenium_counts(src, path, experiment_dir, alignment_csv, annotation_col,
                                       label_cols, min_id_overlap: float = 0.5, max_median_dist_um: float = 5.0):
    """Labelled h5ad without expression (labels only): its cells, Xenium counts by cell ID."""
    obs = src.obs.copy()
    obs.index = pd.Index(_decode(obs.index))
    labels = _label_frame(obs, annotation_col, label_cols, path)
    source_col = labels.attrs.get("annotation_col")
    xenium = load_xenium_cells(experiment_dir, alignment_csv)
    candidates = [pd.Index(labels.index)] + [pd.Index(labels[c]) for c in labels.columns if c.startswith("_id_")]
    ids = max(candidates, key=lambda c: c.isin(xenium.obs_names).mean())
    found = ids.isin(xenium.obs_names)
    if found.mean() < min_id_overlap:
        raise ValueError(f"{path} has no expression matrix and only {found.mean():.1%} of its cell IDs "
                         f"are in {experiment_dir}/cell_feature_matrix.h5; wrong experiment folder?")
    if not ids.is_unique:
        raise ValueError(f"{path}: cell IDs are not unique")
    if (~found).any():
        logger.warning(f"{Path(path).name}: {int((~found).sum())} labelled cells absent from the Xenium matrix; dropped")
    labels, ids = labels[found], ids[found]
    adata = xenium[ids].copy()
    adata.obs_names = ids
    for col in [c for c in labels.columns if not c.startswith("_id_") and c not in ("label_x", "label_y")]:
        adata.obs[col] = pd.Categorical(labels[col].to_numpy(dtype=object))
    # The labelled centroids should coincide with Xenium's (both microns); a large offset means
    # different units or a different experiment.
    dist = np.hypot(labels["label_x"].to_numpy() - adata.obs["x_centroid"].to_numpy(),
                    labels["label_y"].to_numpy() - adata.obs["y_centroid"].to_numpy())
    median = float(np.nanmedian(dist)) if len(dist) else float("nan")
    adata.obs["label_centroid_offset_um"] = dist
    if not median <= max_median_dist_um:
        logger.warning(f"{Path(path).name}: labelled centroids are a median {median:.1f} um from Xenium's; "
                       "check that they refer to the same cells")
    adata.uns["cell_source"] = {"labels_h5ad": str(path), "counts_from": "cell_feature_matrix.h5 (by cell_id)",
                                "annotation_col": source_col, "median_centroid_offset_um": median}
    return adata


def estimate_he_pixel_size(um_xy: np.ndarray, px_xy: np.ndarray) -> float:
    """H&E microns per pixel from paired micron / pixel coordinates (affine least squares)."""
    um_xy, px_xy = np.asarray(um_xy, float), np.asarray(px_xy, float)
    if len(um_xy) < 3:
        raise ValueError("At least three cells are needed to estimate the H&E pixel size")
    design = np.column_stack([um_xy, np.ones(len(um_xy))])
    linear = np.linalg.lstsq(design, px_xy, rcond=None)[0][:2]
    det = abs(np.linalg.det(linear))
    if not det > 0:
        raise ValueError("Degenerate cell coordinates; cannot estimate the H&E pixel size")
    return float(1.0 / math.sqrt(det))


class SlideRegionArray:
    """Read-only (H, W, 3) uint8 view of a slide; ``arr[y0:y1, x0:x1, :]`` reads one region.

    Wraps any object with OpenSlide's ``dimensions`` and ``read_region((x, y), level, (w, h))``
    (OpenSlide, TiffSlide), so ``CellCenteredPatcher`` can crop without loading the full image.
    """

    dtype = np.dtype(np.uint8)

    def __init__(self, slide):
        self.slide = slide
        width, height = slide.dimensions
        self.shape = (int(height), int(width), 3)

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) < 2:
            raise IndexError("Index with [y0:y1, x0:x1(, channels)]")
        ys, xs = key[0], key[1]
        rest = key[2] if len(key) > 2 else slice(None)
        if not (isinstance(ys, slice) and isinstance(xs, slice)) or ys.step not in (None, 1) or xs.step not in (None, 1):
            raise IndexError("Only contiguous slices are supported")
        y0, y1, _ = ys.indices(self.shape[0])
        x0, x1, _ = xs.indices(self.shape[1])
        if y1 <= y0 or x1 <= x0:
            return np.zeros((max(0, y1 - y0), max(0, x1 - x0), 3), np.uint8)[:, :, rest]
        region = np.asarray(self.slide.read_region((x0, y0), 0, (x1 - x0, y1 - y0)))
        return np.ascontiguousarray(region[..., :3], dtype=np.uint8)[:, :, rest]

    def close(self):
        close = getattr(self.slide, "close", None)
        if close is not None:
            close()


def open_he_image(path) -> SlideRegionArray:
    """Open an H&E slide lazily (TiffSlide for TIFF/OME-TIFF, else OpenSlide)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in (".tif", ".tiff", ".btf"):
        try:
            import tiffslide
            return SlideRegionArray(tiffslide.TiffSlide(str(path)))
        except Exception as exc:  # fall back to OpenSlide for TIFFs tiffslide cannot parse
            logger.info(f"tiffslide could not open {path.name} ({exc}); trying OpenSlide")
    import openslide
    return SlideRegionArray(openslide.OpenSlide(str(path)))


def _parse_rules(value) -> list[dict]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return value
    return parse_crop_rules(value)


def build_xenium_cell_sample(
    experiment_dir,
    img_path,
    out_dir,
    *,
    alignment_csv=None,
    name: str | None = None,
    sample_id: str | None = None,
    rules=None,
    target_patch_size: int = 32,
    target_pixel_size: float | None = None,
    he_pixel_size: float | None = None,
    min_counts: int = 1,
    padding_value: int = 0,
    link_image: bool = True,
    plot: bool = True,
    overwrite: bool = False,
    extra_meta: dict | None = None,
    labels_h5ad=None,
    annotation_col: str = "CellAnnotation.Level0",
    label_cols=None,
    label_match: str = "auto",
    max_label_dist_um: float = 5.0,
    drop_unlabelled: bool = False,
    cell_source: str = "labelled",
) -> dict:
    """Write one cell-level HEST sample folder from a Xenium experiment and its H&E image.

    Parameters
    ----------
    experiment_dir : Xenium output folder containing ``experiment.xenium``,
        ``cell_feature_matrix.h5`` and ``cells.parquet``.
    img_path : post-Xenium H&E image (OME-TIFF or any OpenSlide format).
    alignment_csv : Xenium Explorer 3x3 alignment matrix; None if the H&E is already in
        morphology-image space.
    name : patch file stem (``patches/<name>.h5``); defaults to the folder name, as in HEST.
    rules : exclusion rules (``crop_100_um`` format: list/dict/string); cells inside are dropped.
    target_patch_size : output crop size in pixels.
    target_pixel_size : output microns per pixel. None keeps native H&E resolution; otherwise
        a native window covering ``target_patch_size * target_pixel_size`` microns is resized
        to ``target_patch_size`` (HEST's convention).
    he_pixel_size : H&E microns per pixel; estimated from the alignment when None.
    min_counts : drop cells with fewer total counts (zero-count cells break library-size
        normalisation in the benchmark).
    labels_h5ad : optional labelled h5ad (e.g. the sheet's ``h5ad`` column). Its
        ``annotation_col`` becomes ``obs['cell_type']``; other annotation columns are copied
        too. Cells are matched by ID, or by nearest centroid within ``max_label_dist_um`` when
        the labels come from another segmentation (see ``attach_cell_labels``). Unmatched cells
        keep NaN labels unless ``drop_unlabelled``.
    cell_source : with ``labels_h5ad``, ``'labelled'`` (default) uses the labelled cells
        themselves (their segmentation, counts and centroids; see ``load_labelled_cells``);
        ``'xenium'`` keeps Xenium's cells and transfers labels onto them.
    """
    if cell_source not in ("labelled", "xenium"):
        raise ValueError("cell_source must be 'labelled' or 'xenium'")
    use_labelled = labels_h5ad is not None and cell_source == "labelled"
    out_dir = Path(out_dir)
    name = name or out_dir.name
    adata_path, patch_path = out_dir / "aligned_adata.h5ad", out_dir / "patches" / f"{name}.h5"
    if not overwrite and (adata_path.exists() or patch_path.exists()):
        raise FileExistsError(f"{out_dir} already holds a sample; use overwrite=True to replace it")

    experiment = read_xenium_experiment(experiment_dir)
    if use_labelled:
        adata = load_labelled_cells(labels_h5ad, experiment_dir, alignment_csv,
                                    annotation_col=annotation_col, label_cols=label_cols)
    else:
        adata = load_xenium_cells(experiment_dir, alignment_csv)
    n_loaded = adata.n_obs
    image = open_he_image(img_path)
    try:
        height, width = image.shape[:2]
        x, y = adata.obsm["spatial"][:, 0], adata.obsm["spatial"][:, 1]
        inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
        if inside.sum() < 3:
            raise ValueError(f"Only {int(inside.sum())} cells fall inside the H&E image {img_path}; "
                             "check the alignment file")
        mpp = float(he_pixel_size) if he_pixel_size else estimate_he_pixel_size(
            adata.obs.loc[inside, ["x_centroid", "y_centroid"]].to_numpy(), adata.obsm["spatial"][inside])
        adata = adata[inside].copy()
        n_inside = adata.n_obs

        label_summary = {"cell_source": "labelled" if use_labelled else "xenium"}
        if use_labelled:
            label_summary.update({
                "labels_h5ad": str(labels_h5ad),
                "counts_from": adata.uns["cell_source"]["counts_from"],
                "label_annotation_col": adata.uns["cell_source"]["annotation_col"],
                "n_labelled_cells": int(adata.obs["cell_type"].notna().sum()),
            })
            if "median_centroid_offset_um" in adata.uns["cell_source"]:
                label_summary["median_centroid_offset_um"] = adata.uns["cell_source"]["median_centroid_offset_um"]
            if drop_unlabelled:
                adata = adata[adata.obs["cell_type"].notna().to_numpy()].copy()
        elif labels_h5ad is not None:
            labels = read_cell_labels(labels_h5ad, annotation_col=annotation_col, label_cols=label_cols)
            label_summary.update(attach_cell_labels(adata, labels, max_dist_um=max_label_dist_um,
                                                    match=label_match))
            label_summary["labels_h5ad"] = str(labels_h5ad)
            logger.info(f"{name}: labelled {label_summary['n_labelled_cells']} / {adata.n_obs} cells "
                        f"by {label_summary['label_match_method']} from {Path(labels_h5ad).name}")
            if label_summary["n_labelled_cells"] == 0:
                raise ValueError(f"No cells matched labels in {labels_h5ad}; check IDs, units or max_label_dist_um")
            if drop_unlabelled:
                adata = adata[adata.obs["cell_type"].notna().to_numpy()].copy()

        rules = _parse_rules(rules) if rules is not None else []
        if rules:
            from gutdecoder.reader.h5ad_reader import apply_spot_exclusions
            xy = adata.obsm["spatial"]
            adata = adata[apply_spot_exclusions(xy[:, 0], xy[:, 1], (0, width, 0, height), rules, mpp=mpp)].copy()
        n_after_rules = adata.n_obs
        adata = adata[adata.obs["total_counts"] >= min_counts].copy()
        if adata.n_obs == 0:
            raise ValueError(f"No cells left for {name} after filtering")
        logger.info(f"{name}: {n_loaded} cells loaded, {n_inside} inside H&E, "
                    f"{n_after_rules} after exclusion rules, {adata.n_obs} with >= {min_counts} counts")

        if target_pixel_size is None:
            native_size = target_patch_size
        else:
            native_size = max(1, int(round(target_patch_size * float(target_pixel_size) / mpp)))
        patcher = CellCenteredPatcher(image, adata.obsm["spatial"], native_size, name=name,
                                      padding_value=padding_value, output_size=target_patch_size)

        metrics = {
            "sample_id": sample_id or name,
            "st_technology": "Xenium",
            "observation_level": "cell",
            "pixel_size_um_estimated": mpp,
            "pixel_size_morph_um": float(experiment["pixel_size"]),
            "fullres_px_width": int(width),
            "fullres_px_height": int(height),
            "num_cells": int(adata.n_obs),
            "cells_under_tissue": int(adata.n_obs),
            "nb_genes": int(adata.n_vars),
            "transcripts_per_cell": float(adata.obs["total_counts"].mean()),
            "patch_size_px": int(target_patch_size),
            "patch_size_native_px": int(native_size),
            "patch_pixel_size_um": float(target_pixel_size) if target_pixel_size else mpp,
            "exclusion_rules": rules,
            "has_cell_labels": labels_h5ad is not None,
            **label_summary,
            "experiment_path": str(Path(experiment_dir)),
            "img_path": str(Path(img_path)),
            "alignment_path": str(alignment_csv) if alignment_csv else None,
            **{f"xenium_{k}": experiment[k] for k in _EXPERIMENT_KEYS
               if k in experiment and k != "pixel_size" and isinstance(experiment[k], (str, int, float))},
            **(extra_meta or {}),
        }
        adata.uns["pixel_size_um_estimated"] = mpp

        out_dir.mkdir(parents=True, exist_ok=True)
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        # Build every output before publishing any of them.
        with tempfile.TemporaryDirectory(prefix=".xenium-cells-", dir=out_dir) as staging:
            staged = Path(staging)
            patcher.to_h5(staged / "patches.h5", adata.obs_names)
            adata.write_h5ad(staged / "aligned_adata.h5ad")
            (staged / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
            (staged / "patches.h5").replace(patch_path)
            (staged / "aligned_adata.h5ad").replace(adata_path)
            (staged / "metrics.json").replace(out_dir / "metrics.json")
    finally:
        image.close()

    image_link = out_dir / "aligned_fullres_HE.tif"
    if link_image:
        if image_link.is_symlink() or image_link.exists():
            if overwrite and image_link.is_symlink():
                image_link.unlink()
        if not image_link.exists():
            os.symlink(Path(img_path).resolve(), image_link)

    plot_path = None
    if plot:
        try:
            from gutdecoder.reader.h5ad_reader import fast_spatial
            plot_dir = out_dir / "spatial_plots"
            plot_dir.mkdir(exist_ok=True)
            plot_path = fast_spatial(adata, color="total_counts", save=plot_dir / "cells.png",
                                     point_size=0.5, max_cells=200_000)
            if "cell_type" in adata.obs:
                labelled = adata[adata.obs["cell_type"].notna().to_numpy()]
                fast_spatial(labelled, color="cell_type", save=plot_dir / "cell_type.png",
                             point_size=0.5, max_cells=200_000)
        except Exception as exc:  # a plot must never fail a finished sample
            logger.warning(f"{name}: spatial plot failed: {exc}")

    return {"sample_id": sample_id or name, "out_dir": str(out_dir), "adata_path": str(adata_path),
            "patches_path": str(patch_path), "n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars),
            "pixel_size_um_estimated": mpp, "plot_path": str(plot_path) if plot_path else None}


def _cell(row, col):
    value = row.get(col) if col else None
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)) or str(value).strip() == "":
        return None
    return value


def _resolve(base, value) -> Path:
    p = Path(str(value).strip())
    return p if p.is_absolute() or base is None else Path(str(base).strip()) / p


def xenium_row_paths(row, *, output_root=XENIUM_DATA_ROOT, prefix: str = "Xenium", suffix: str = "_cell",
                     experiment_col: str = "directory", img_dir_col: str = "Directory",
                     image_col: str = "PostHnE", alignment_col: str = "alignment",
                     crop_col: str = "crop_100_um", h5ad_col: str | None = "h5ad") -> dict:
    """Inputs and HEST output folder for one row of ``xenium_directory.xlsx``.

    Raises ValueError naming the missing column when the row cannot be processed.
    """
    sample = SampleRow.from_row(row)
    experiment = _cell(row, experiment_col)
    image = _cell(row, image_col)
    alignment = _cell(row, alignment_col)
    for col, value in [(experiment_col, experiment), (image_col, image), (alignment_col, alignment)]:
        if value is None:
            raise ValueError(f"{sample.sample_id}: column '{col}' is empty")
    img_dir = _cell(row, img_dir_col)
    out_dir = sample.hest_dir(output_root, prefix=prefix, suffix=suffix)
    return {
        "sample_id": sample.sample_id,
        "experiment_dir": Path(str(experiment).strip()),
        "img_path": _resolve(img_dir, image),
        "alignment_csv": _resolve(img_dir, alignment),
        "rules": _cell(row, crop_col),
        "labels_h5ad": Path(str(_cell(row, h5ad_col)).strip()) if _cell(row, h5ad_col) is not None else None,
        "out_dir": out_dir,
        "name": out_dir.name,
    }


def process_xenium_directory(excel_path=XENIUM_DIRECTORY_XLSX, sample_ids=None, *,
                             output_root=XENIUM_DATA_ROOT, prefix: str = "Xenium", suffix: str = "_cell",
                             skip_existing: bool = True, overwrite: bool = False,
                             column_kwargs: dict | None = None, **build_kwargs) -> list[dict]:
    """Build cell-level HEST samples for rows of the Xenium metadata sheet.

    ``sample_ids`` selects rows by ``Sample_ID`` (all rows when None). Samples whose folder
    already has ``aligned_adata.h5ad`` and patches are skipped unless ``overwrite``. Failures are
    collected and raised together after every row has been attempted.
    """
    metadata = pd.read_excel(excel_path)
    metadata = metadata[metadata["Sample_ID"].notna()]
    if sample_ids is not None:
        wanted = {str(s).strip() for s in sample_ids}
        ids = metadata["Sample_ID"].astype(str).str.strip()
        unknown = wanted - set(ids)
        if unknown:
            raise KeyError(f"Sample_ID(s) not in {excel_path}: {sorted(unknown)}")
        metadata = metadata[ids.isin(wanted)]

    records, failures = [], []
    for _, row in metadata.iterrows():
        label = str(row["Sample_ID"]).strip()
        try:
            paths = xenium_row_paths(row, output_root=output_root, prefix=prefix, suffix=suffix,
                                     **(column_kwargs or {}))
            out_dir = paths["out_dir"]
            done = (out_dir / "aligned_adata.h5ad").exists() and (out_dir / "patches" / f"{paths['name']}.h5").exists()
            if done and skip_existing and not overwrite:
                logger.info(f"{label}: already processed at {out_dir}, skipping")
                continue
            logger.info(f"{label}: {paths['experiment_dir']} + {paths['img_path'].name} -> {out_dir}")
            records.append(build_xenium_cell_sample(
                paths["experiment_dir"], paths["img_path"], out_dir,
                alignment_csv=paths["alignment_csv"], name=paths["name"], sample_id=paths["sample_id"],
                rules=paths["rules"], labels_h5ad=paths["labels_h5ad"], overwrite=overwrite, **build_kwargs))
        except Exception as exc:
            logger.error(f"{label}: {type(exc).__name__}: {exc}")
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError(f"{len(failures)} Xenium sample(s) failed:\n" + "\n".join(failures))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build cell-level HEST samples from Xenium experiments")
    parser.add_argument("sample_ids", nargs="*", help="Sample_IDs from the sheet (default: all rows)")
    parser.add_argument("--excel-path", default=XENIUM_DIRECTORY_XLSX)
    parser.add_argument("--output-root", default=XENIUM_DATA_ROOT)
    parser.add_argument("--prefix", default="Xenium")
    parser.add_argument("--suffix", default="_cell", help="Folder is <prefix><run><suffix>/slide<n>/ROI<r>")
    parser.add_argument("--target-patch-size", type=int, default=32)
    parser.add_argument("--target-pixel-size", type=float, default=None,
                        help="Microns per output pixel; default keeps native H&E resolution")
    parser.add_argument("--min-counts", type=int, default=1)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-link-image", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--h5ad-col", default="h5ad",
                        help="Sheet column with the labelled h5ad; rows without one are unlabelled")
    parser.add_argument("--annotation-col", default="CellAnnotation.Level0",
                        help="Labelled obs column stored as obs['cell_type']")
    parser.add_argument("--cell-source", choices=["labelled", "xenium"], default="labelled",
                        help="For rows with an h5ad: use its cells (default) or Xenium's cells with transferred labels")
    parser.add_argument("--label-match", choices=["auto", "id", "nearest"], default="auto")
    parser.add_argument("--max-label-dist-um", type=float, default=5.0)
    parser.add_argument("--drop-unlabelled", action="store_true",
                        help="In labelled samples, keep only cells that received a label")
    args = parser.parse_args(argv)
    return process_xenium_directory(
        args.excel_path, args.sample_ids or None, output_root=args.output_root, prefix=args.prefix,
        suffix=args.suffix, overwrite=args.overwrite, column_kwargs={"h5ad_col": args.h5ad_col},
        annotation_col=args.annotation_col, label_match=args.label_match, cell_source=args.cell_source,
        max_label_dist_um=args.max_label_dist_um, drop_unlabelled=args.drop_unlabelled, target_patch_size=args.target_patch_size,
        target_pixel_size=args.target_pixel_size, min_counts=args.min_counts,
        plot=not args.no_plot, link_image=not args.no_link_image)


if __name__ == "__main__":
    main()
