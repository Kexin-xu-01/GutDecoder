"""Cell-level HEST samples from Xenium experiments (``experiment.xenium`` + post-Xenium H&E).

Takes the same inputs as HEST's ``XeniumReader`` (Xenium output folder, H&E image, alignment
matrix) and the same metadata sheet as ``03_read_xenium.py`` / ``spot_pooling``
(``metadata/xenium_directory.xlsx``). Each row gives up to two independent sample folders in the
HEST layout, one observation per cell instead of pseudo-spots:

    <output_root>/Xenium<run>_cell/slide<slide>/ROI<roi>/       expression (Xenium segmentation)
        aligned_adata.h5ad        Xenium cells x genes raw counts; obsm['spatial'] = H&E pixel (x, y)
        aligned_fullres_HE.tif    symlink to the source H&E image
        metrics.json              HEST-style sample metadata
        patches/ROI<roi>.h5       patches centred on Xenium cells; barcode == aligned_adata.obs_names
        spatial_plots/cells.png   optional overview

    <output_root>/Xenium<run>_celltype/slide<slide>/ROI<roi>/   cell types (row's h5ad, e.g. Baysor)
        aligned_adata.h5ad        labelled cells, no genes; obs['cell_type'] + other annotations
        patches/ROI<roi>.h5       patches centred on the labelled cells' own centroids
        ...                       (same layout as above)

The two segmentations are never matched to each other. Expression folders are discovered by
``gutdecoder.utils.prepare_eval_data.create_benchmark_data_multislide`` exactly like HEST spot
samples; cell-type folders by ``gutdecoder.utils.cell_centered.create_cell_label_dataset``.

CLI (one or more Sample_IDs from the sheet; all rows when none are given):

    python -m gutdecoder.reader.xenium_cells XeniumPR11S1ROI7 --target-patch-size 32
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
from gutdecoder.utils.artifacts import slide_changed
from gutdecoder.reader.cell_patching import CellCenteredPatcher
from gutdecoder.reader.rules import parse_crop_rules
from gutdecoder.reader.sample_meta import SampleRow

__all__ = [
    "read_xenium_experiment",
    "load_xenium_cells",
    "read_cell_labels",
    "load_label_cells",
    "estimate_he_pixel_size",
    "SlideRegionArray",
    "open_he_image",
    "build_xenium_cell_sample",
    "build_cell_label_sample",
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


_LABEL_PATTERN = r"(CellAnnotation|Annotation_Level|predicted\.id|cell_type|niche)"


def read_cell_labels(path, annotation_col: str = "CellAnnotation.Level0",
                     label_cols=None) -> pd.DataFrame:
    """Per-cell labels and micron centroids from a labelled h5ad (only ``.obs`` is read).

    Returns a frame indexed by the h5ad's cell IDs with ``cell_type`` (from ``annotation_col``;
    falls back to ``predicted.id`` / ``cell_type`` / ``niches``), the other label columns
    (``label_cols``, default every column matching CellAnnotation / Annotation_Level /
    predicted.id / cell_type / niche) and ``label_x``/``label_y`` (microns).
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
    if not out.index.is_unique:
        raise ValueError(f"{path}: cell IDs (obs index) are not unique")
    out["cell_type"] = obs[source].astype(str).where(obs[source].notna()).to_numpy()
    for col in label_cols:
        if col != "cell_type" and col in obs.columns:
            out[col] = obs[col].astype(str).where(obs[col].notna()).to_numpy()
    out["label_x"] = obs[x_col].to_numpy(dtype=float)
    out["label_y"] = obs[y_col].to_numpy(dtype=float)
    out.attrs["annotation_col"] = source
    return out


def load_label_cells(path, experiment_dir, alignment_csv=None, *,
                     annotation_col: str = "CellAnnotation.Level0", label_cols=None):
    """Cells of a labelled h5ad (e.g. Baysor segmentation) as their own observations.

    The labelled cells are used independently of Xenium's segmentation: nothing is matched
    to Xenium cells. Their micron centroids (e.g. obs ``x``/``y``) are placed on the H&E with
    the experiment's pixel size and alignment matrix, exactly like Xenium centroids. The result
    has no genes (``n_vars == 0``); it carries ``obs['cell_type']`` and the other label columns,
    ``obs['x_centroid'/'y_centroid']`` (microns), ``obs['he_x'/'he_y']`` and
    ``obsm['spatial']`` (H&E pixels), for cell-type classification from cell-centred patches.
    """
    import anndata as ad
    import scipy.sparse as sp

    experiment = read_xenium_experiment(experiment_dir)
    labels = read_cell_labels(path, annotation_col=annotation_col, label_cols=label_cols)
    obs = labels.drop(columns=["label_x", "label_y"])
    for col in obs.columns:
        obs[col] = pd.Categorical(obs[col].to_numpy(dtype=object))
    obs["x_centroid"] = labels["label_x"].to_numpy()
    obs["y_centroid"] = labels["label_y"].to_numpy()
    valid = np.isfinite(obs[["x_centroid", "y_centroid"]].to_numpy()).all(axis=1)
    if (~valid).any():
        logger.warning(f"{Path(path).name}: {int((~valid).sum())} cells without centroids dropped")
        obs = obs[valid]
    adata = ad.AnnData(X=sp.csr_matrix((len(obs), 0), dtype=np.float32), obs=obs)
    he_xy = _to_he_pixels(obs[["x_centroid", "y_centroid"]].to_numpy(dtype=float),
                          alignment_csv, experiment["pixel_size"])
    adata.obs["he_x"], adata.obs["he_y"] = he_xy[:, 0], he_xy[:, 1]
    adata.obsm["spatial"] = he_xy
    adata.uns["xenium"] = {k: experiment[k] for k in _EXPERIMENT_KEYS
                           if k in experiment and isinstance(experiment[k], (str, int, float))}
    adata.uns["cell_source"] = {"labels_h5ad": str(path), "annotation_col": labels.attrs["annotation_col"]}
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


class _CziSlide:
    """A CZI with OpenSlide's ``dimensions`` and ``read_region``; the last decoded blocks are kept in memory."""

    def __init__(self, path, block=2048, n_blocks=16):
        from functools import lru_cache

        from gutdecoder.stain_norm._czi import open_czi
        self.image, self.block = open_czi(path), block
        order = "YXS" if "S" in self.image.dims.order else "YXC"
        self.array = self.image.get_image_dask_data(order, T=0, Z=0, **({"C": 0} if order == "YXS" else {}))
        self.dimensions = (int(self.array.shape[1]), int(self.array.shape[0]))
        self._decode = lru_cache(maxsize=n_blocks)(self._read_block)

    def _read_block(self, row, col):
        from gutdecoder.stain_norm._readers import to_rgb_uint8
        b = self.block
        # One thread: patches are read inside DataLoader workers.
        return to_rgb_uint8(self.array[row * b:(row + 1) * b, col * b:(col + 1) * b].compute(scheduler="synchronous"))

    def read_region(self, location, level, size):
        (x, y), (w, h), b = location, size, self.block
        out = np.zeros((h, w, 3), np.uint8)
        for row in range(y // b, (y + h - 1) // b + 1):
            for col in range(x // b, (x + w - 1) // b + 1):
                y0, y1 = max(y, row * b), min(y + h, (row + 1) * b)
                x0, x1 = max(x, col * b), min(x + w, (col + 1) * b)
                out[y0 - y:y1 - y, x0 - x:x1 - x] = self._decode(row, col)[y0 - row * b:y1 - row * b,
                                                                         x0 - col * b:x1 - col * b]
        return out

    def close(self):
        self._decode.cache_clear()


def open_he_image(path) -> SlideRegionArray:
    """Open an H&E slide lazily (TiffSlide for TIFF/OME-TIFF, AICSImageIO for CZI, else OpenSlide)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".czi":
        return SlideRegionArray(_CziSlide(path))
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


def _cells_inside(adata, height, width, img_path, what):
    x, y = adata.obsm["spatial"][:, 0], adata.obsm["spatial"][:, 1]
    inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
    if inside.sum() < 3:
        raise ValueError(f"Only {int(inside.sum())} {what} fall inside the H&E image {img_path}; "
                         "check the alignment file and centroid units")
    return inside


def _write_cell_sample(adata, experiment, experiment_dir, img_path, out_dir, *, kind, name, sample_id,
                       alignment_csv, rules, target_patch_size, target_pixel_size, he_pixel_size,
                       min_counts, padding_value, link_image, plot, overwrite, extra_meta,
                       sample_meta=None, drop_unlabelled=False, coords_only=False) -> dict:
    """Shared writer: crop, filter, patch and publish one HEST-layout cell sample folder."""
    out_dir = Path(out_dir)
    name = name or out_dir.name
    adata_path, patch_path = out_dir / "aligned_adata.h5ad", out_dir / "patches" / f"{name}.h5"
    if not overwrite and (adata_path.exists() or patch_path.exists()):
        raise FileExistsError(f"{out_dir} already holds a sample; use overwrite=True to replace it")

    n_loaded = adata.n_obs
    image = open_he_image(img_path)
    try:
        height, width = image.shape[:2]
        inside = _cells_inside(adata, height, width, img_path, "cells")
        mpp = float(he_pixel_size) if he_pixel_size else estimate_he_pixel_size(
            adata.obs.loc[inside, ["x_centroid", "y_centroid"]].to_numpy(), adata.obsm["spatial"][inside])
        adata = adata[inside].copy()
        n_inside = adata.n_obs
        if drop_unlabelled:
            adata = adata[adata.obs["cell_type"].notna().to_numpy()].copy()

        rules = _parse_rules(rules) if rules is not None else []
        if rules:
            from gutdecoder.reader.h5ad_reader import apply_spot_exclusions
            xy = adata.obsm["spatial"]
            adata = adata[apply_spot_exclusions(xy[:, 0], xy[:, 1], (0, width, 0, height), rules, mpp=mpp)].copy()
        n_after_rules = adata.n_obs
        if min_counts is not None:
            adata = adata[adata.obs["total_counts"] >= min_counts].copy()
        if adata.n_obs == 0:
            raise ValueError(f"No cells left for {name} after filtering")
        logger.info(f"{name} [{kind}]: {n_loaded} cells loaded, {n_inside} inside H&E, "
                    f"{n_after_rules} after labels/exclusion rules, {adata.n_obs} kept")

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
            "sample_kind": kind,
            "pixel_size_um_estimated": mpp,
            "pixel_size_morph_um": float(experiment["pixel_size"]),
            "fullres_px_width": int(width),
            "fullres_px_height": int(height),
            "num_cells": int(adata.n_obs),
            "cells_under_tissue": int(adata.n_obs),
            "nb_genes": int(adata.n_vars),
            "patch_size_px": int(target_patch_size),
            "patch_size_native_px": int(native_size),
            "patch_pixel_size_um": float(target_pixel_size) if target_pixel_size else mpp,
            "exclusion_rules": rules,
            "has_cell_labels": "cell_type" in adata.obs,
            **(sample_meta or {}),
            "experiment_path": str(Path(experiment_dir)),
            "img_path": str(Path(img_path)),
            "alignment_path": str(alignment_csv) if alignment_csv else None,
            **{f"xenium_{k}": experiment[k] for k in _EXPERIMENT_KEYS
               if k in experiment and k != "pixel_size" and isinstance(experiment[k], (str, int, float))},
            **(extra_meta or {}),
        }
        if "total_counts" in adata.obs:
            metrics["transcripts_per_cell"] = float(adata.obs["total_counts"].mean())
        if "cell_type" in adata.obs:
            metrics["n_labelled_cells"] = int(adata.obs["cell_type"].notna().sum())
            metrics["cell_type_counts"] = {str(k): int(v) for k, v in
                                           adata.obs["cell_type"].value_counts().items() if v > 0}
        adata.uns["pixel_size_um_estimated"] = mpp

        out_dir.mkdir(parents=True, exist_ok=True)
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        # Build every output before publishing any of them.
        with tempfile.TemporaryDirectory(prefix=".xenium-cells-", dir=out_dir) as staging:
            staged = Path(staging)
            patcher.to_h5(staged / "patches.h5", adata.obs_names, coords_only=coords_only,
                          image_path=Path(img_path).resolve() if coords_only else None)
            adata.write_h5ad(staged / "aligned_adata.h5ad")
            (staged / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
            (staged / "patches.h5").replace(patch_path)
            (staged / "aligned_adata.h5ad").replace(adata_path)
            (staged / "metrics.json").replace(out_dir / "metrics.json")
    finally:
        image.close()

    image_link = out_dir / "aligned_fullres_HE.tif"
    if link_image:
        if image_link.is_symlink() and overwrite:
            image_link.unlink()
        if not image_link.exists() and not image_link.is_symlink():
            os.symlink(Path(img_path).resolve(), image_link)

    plot_path = None
    if plot:
        try:
            from gutdecoder.reader.h5ad_reader import fast_spatial
            plot_dir = out_dir / "spatial_plots"
            plot_dir.mkdir(exist_ok=True)
            if "cell_type" in adata.obs:
                labelled = adata[adata.obs["cell_type"].notna().to_numpy()]
                plot_path = fast_spatial(labelled, color="cell_type", save=plot_dir / "cell_type.png",
                                         point_size=0.5, max_cells=200_000)
            else:
                plot_path = fast_spatial(adata, color="total_counts", save=plot_dir / "cells.png",
                                         point_size=0.5, max_cells=200_000)
        except Exception as exc:  # a plot must never fail a finished sample
            logger.warning(f"{name}: spatial plot failed: {exc}")

    return {"sample_id": sample_id or name, "kind": kind, "out_dir": str(out_dir), "adata_path": str(adata_path),
            "patches_path": str(patch_path), "n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars),
            "pixel_size_um_estimated": mpp, "plot_path": str(plot_path) if plot_path else None}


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
    coords_only: bool = False,
) -> dict:
    """Write one cell-level expression sample (HEST layout) from a Xenium experiment and its H&E.

    Observations are Xenium's own cells with their transcript assignment
    (``cell_feature_matrix.h5``); patches are centred on Xenium cell centroids.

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
    coords_only : do not store patch images; they are cropped from ``img_path`` when the patches
        are embedded, so the slide must stay in place (``gutdecoder.reader.patch_storage``).
    """
    experiment = read_xenium_experiment(experiment_dir)
    adata = load_xenium_cells(experiment_dir, alignment_csv)
    return _write_cell_sample(
        adata, experiment, experiment_dir, img_path, out_dir, kind="expression", name=name,
        sample_id=sample_id, alignment_csv=alignment_csv, rules=rules, target_patch_size=target_patch_size,
        target_pixel_size=target_pixel_size, he_pixel_size=he_pixel_size, min_counts=min_counts,
        padding_value=padding_value, link_image=link_image, plot=plot, overwrite=overwrite,
        extra_meta=extra_meta, sample_meta={"cell_source": "xenium"}, coords_only=coords_only)


def build_cell_label_sample(
    labels_h5ad,
    experiment_dir,
    img_path,
    out_dir,
    *,
    alignment_csv=None,
    name: str | None = None,
    sample_id: str | None = None,
    rules=None,
    annotation_col: str = "CellAnnotation.Level0",
    label_cols=None,
    keep_unlabelled: bool = False,
    target_patch_size: int = 32,
    target_pixel_size: float | None = None,
    he_pixel_size: float | None = None,
    padding_value: int = 0,
    link_image: bool = True,
    plot: bool = True,
    overwrite: bool = False,
    extra_meta: dict | None = None,
    coords_only: bool = False,
) -> dict:
    """Write one cell-type sample (HEST layout) from a labelled segmentation, e.g. Baysor.

    Observations are the labelled h5ad's own cells; patches are centred on their centroids
    (microns, aligned to the H&E with the experiment's pixel size and alignment matrix). No
    Xenium cells are involved and nothing is matched between segmentations. ``aligned_adata.h5ad``
    has no genes; ``obs['cell_type']`` (from ``annotation_col``) and the other annotation
    columns are the classification targets. Unlabelled cells are dropped unless
    ``keep_unlabelled``. Other parameters as in ``build_xenium_cell_sample``.
    """
    experiment = read_xenium_experiment(experiment_dir)
    adata = load_label_cells(labels_h5ad, experiment_dir, alignment_csv,
                             annotation_col=annotation_col, label_cols=label_cols)
    meta = {"cell_source": "labels", "labels_h5ad": str(labels_h5ad),
            "label_annotation_col": adata.uns["cell_source"]["annotation_col"],
            "label_columns": [c for c in adata.obs.columns
                              if c not in ("x_centroid", "y_centroid", "he_x", "he_y")]}
    return _write_cell_sample(
        adata, experiment, experiment_dir, img_path, out_dir, kind="cell_type", name=name,
        sample_id=sample_id, alignment_csv=alignment_csv, rules=rules, target_patch_size=target_patch_size,
        target_pixel_size=target_pixel_size, he_pixel_size=he_pixel_size, min_counts=None,
        padding_value=padding_value, link_image=link_image, plot=plot, overwrite=overwrite,
        extra_meta=extra_meta, sample_meta=meta, drop_unlabelled=not keep_unlabelled,
        coords_only=coords_only)


def _cell(row, col):
    value = row.get(col) if col else None
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)) or str(value).strip() == "":
        return None
    return value


def _resolve(base, value) -> Path:
    p = Path(str(value).strip())
    return p if p.is_absolute() or base is None else Path(str(base).strip()) / p


def xenium_row_paths(row, *, output_root=XENIUM_DATA_ROOT, prefix: str = "Xenium", suffix: str = "_cell",
                     label_suffix: str = "_celltype",
                     experiment_col: str = "directory", img_dir_col: str = "Directory",
                     image_col: str = "PostHnE", alignment_col: str = "alignment",
                     crop_col: str = "crop_100_um", h5ad_col: str | None = "h5ad") -> dict:
    """Inputs and HEST output folders for one row of ``xenium_directory.xlsx``.

    ``out_dir`` (``<prefix><run><suffix>/slide<n>/ROI<r>``) receives the Xenium expression sample;
    ``label_out_dir`` (same with ``label_suffix``) the cell-type sample when the row has an h5ad.
    Raises ValueError naming the missing column when the row cannot be processed.
    """
    sample = SampleRow.from_row(row)
    experiment = _cell(row, experiment_col)
    image = _cell(row, image_col)
    alignment = _cell(row, alignment_col)
    for col, value in [(experiment_col, experiment), (image_col, image), (alignment_col, alignment)]:
        if value is None:
            raise ValueError(f"{sample.sample_id}: column '{col}' is empty")
    if suffix == label_suffix:
        raise ValueError("suffix and label_suffix must differ")
    img_dir = _cell(row, img_dir_col)
    out_dir = sample.hest_dir(output_root, prefix=prefix, suffix=suffix)
    h5ad = _cell(row, h5ad_col)
    return {
        "sample_id": sample.sample_id,
        "experiment_dir": Path(str(experiment).strip()),
        "img_path": _resolve(img_dir, image),
        "alignment_csv": _resolve(img_dir, alignment),
        "rules": _cell(row, crop_col),
        "labels_h5ad": Path(str(h5ad).strip()) if h5ad is not None else None,
        "out_dir": out_dir,
        "label_out_dir": sample.hest_dir(output_root, prefix=prefix, suffix=label_suffix),
        "name": out_dir.name,
    }


_EXPRESSION_KEYS = {"min_counts"}
_LABEL_KEYS = {"annotation_col", "label_cols", "keep_unlabelled"}


def _done(out_dir: Path, name: str) -> bool:
    return (out_dir / "aligned_adata.h5ad").exists() and (out_dir / "patches" / f"{name}.h5").exists()


def process_xenium_directory(excel_path=XENIUM_DIRECTORY_XLSX, sample_ids=None, *,
                             output_root=XENIUM_DATA_ROOT, prefix: str = "Xenium", suffix: str = "_cell",
                             label_suffix: str = "_celltype", outputs=("expression", "cell_type"),
                             skip_existing: bool = True, overwrite: bool = False,
                             column_kwargs: dict | None = None, **build_kwargs) -> list[dict]:
    """Build cell-level HEST samples for rows of the Xenium metadata sheet.

    Per row, ``'expression'`` writes Xenium's cells and counts to ``<prefix><run><suffix>/...``
    and ``'cell_type'`` writes the row's labelled cells (``h5ad`` column, e.g. Baysor) to
    ``<prefix><run><label_suffix>/...``; rows without an h5ad get no cell-type sample. The two
    are independent segmentations and are never matched. ``sample_ids`` selects rows by
    ``Sample_ID`` (all rows when None). Finished outputs are skipped unless ``overwrite``.
    Failures are collected and raised together after every row has been attempted.
    """
    outputs = set(outputs)
    if not outputs or outputs - {"expression", "cell_type"}:
        raise ValueError("outputs must be a subset of {'expression', 'cell_type'}")
    metadata = pd.read_excel(excel_path)
    metadata = metadata[metadata["Sample_ID"].notna()]
    if sample_ids is not None:
        wanted = {str(s).strip() for s in sample_ids}
        ids = metadata["Sample_ID"].astype(str).str.strip()
        unknown = wanted - set(ids)
        if unknown:
            raise KeyError(f"Sample_ID(s) not in {excel_path}: {sorted(unknown)}")
        metadata = metadata[ids.isin(wanted)]

    shared = {k: v for k, v in build_kwargs.items() if k not in _EXPRESSION_KEYS | _LABEL_KEYS}
    expression_kwargs = {**shared, **{k: v for k, v in build_kwargs.items() if k in _EXPRESSION_KEYS}}
    label_kwargs = {**shared, **{k: v for k, v in build_kwargs.items() if k in _LABEL_KEYS}}

    records, failures = [], []
    for _, row in metadata.iterrows():
        label = str(row["Sample_ID"]).strip()
        try:
            paths = xenium_row_paths(row, output_root=output_root, prefix=prefix, suffix=suffix,
                                     label_suffix=label_suffix, **(column_kwargs or {}))
        except Exception as exc:
            logger.error(f"{label}: {type(exc).__name__}: {exc}")
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            continue
        common = dict(alignment_csv=paths["alignment_csv"], name=paths["name"], sample_id=paths["sample_id"],
                      rules=paths["rules"], overwrite=overwrite)
        jobs = []
        if "expression" in outputs:
            jobs.append(("expression", paths["out_dir"], lambda out: build_xenium_cell_sample(
                paths["experiment_dir"], paths["img_path"], out, **common, **expression_kwargs)))
        if "cell_type" in outputs and paths["labels_h5ad"] is not None:
            jobs.append(("cell_type", paths["label_out_dir"], lambda out: build_cell_label_sample(
                paths["labels_h5ad"], paths["experiment_dir"], paths["img_path"], out, **common, **label_kwargs)))
        for kind, out_dir, build in jobs:
            patch_path = out_dir / "patches" / f"{paths['name']}.h5"
            # Coords-only patches of a replaced slide cannot be read any more, so they are rebuilt.
            stale = patch_path.exists() and slide_changed(patch_path)
            if stale:
                logger.warning(f"{label} [{kind}]: the slide has changed since {patch_path} was written; rebuilding")
            common["overwrite"] = overwrite or stale
            if _done(out_dir, paths["name"]) and skip_existing and not (overwrite or stale):
                logger.info(f"{label} [{kind}]: already processed at {out_dir}, skipping")
                continue
            try:
                logger.info(f"{label} [{kind}]: {paths['experiment_dir']} + {paths['img_path'].name} -> {out_dir}")
                records.append(build(out_dir))
            except Exception as exc:
                logger.error(f"{label} [{kind}]: {type(exc).__name__}: {exc}")
                failures.append(f"{label} [{kind}]: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError(f"{len(failures)} Xenium sample(s) failed:\n" + "\n".join(failures))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build cell-level HEST samples from Xenium experiments")
    parser.add_argument("sample_ids", nargs="*", help="Sample_IDs from the sheet (default: all rows)")
    parser.add_argument("--excel-path", default=XENIUM_DIRECTORY_XLSX)
    parser.add_argument("--output-root", default=XENIUM_DATA_ROOT)
    parser.add_argument("--prefix", default="Xenium")
    parser.add_argument("--suffix", default="_cell",
                        help="Expression folder is <prefix><run><suffix>/slide<n>/ROI<r>")
    parser.add_argument("--label-suffix", default="_celltype",
                        help="Cell-type folder is <prefix><run><label-suffix>/slide<n>/ROI<r>")
    parser.add_argument("--outputs", nargs="+", choices=["expression", "cell_type"],
                        default=["expression", "cell_type"])
    parser.add_argument("--target-patch-size", type=int, default=32)
    parser.add_argument("--target-pixel-size", type=float, default=None,
                        help="Microns per output pixel; default keeps native H&E resolution")
    parser.add_argument("--min-counts", type=int, default=1, help="Expression samples only")
    parser.add_argument("--coords-only", action="store_true",
                        help="Store patch coordinates, not images; patches are read from the slide when needed")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-link-image", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--h5ad-col", default="h5ad",
                        help="Sheet column with the labelled (e.g. Baysor) h5ad")
    parser.add_argument("--annotation-col", default="CellAnnotation.Level0",
                        help="Labelled obs column stored as obs['cell_type']")
    parser.add_argument("--keep-unlabelled", action="store_true",
                        help="Keep labelled-segmentation cells whose annotation is missing")
    args = parser.parse_args(argv)
    return process_xenium_directory(
        args.excel_path, args.sample_ids or None, output_root=args.output_root, prefix=args.prefix,
        suffix=args.suffix, label_suffix=args.label_suffix, outputs=args.outputs, overwrite=args.overwrite,
        column_kwargs={"h5ad_col": args.h5ad_col}, annotation_col=args.annotation_col,
        keep_unlabelled=args.keep_unlabelled, target_patch_size=args.target_patch_size,
        target_pixel_size=args.target_pixel_size, min_counts=args.min_counts,
        plot=not args.no_plot, link_image=not args.no_link_image, coords_only=args.coords_only)


if __name__ == "__main__":
    main()
