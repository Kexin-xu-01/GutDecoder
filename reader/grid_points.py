"""Patches centred on a regular grid instead of on cells, for slides without cell coordinates.

``make_grid_datasets`` turns cell-centred datasets (several patch sizes of the same cells) into grid datasets of the
same slides. Cells are used only to label the points for training: a point takes the label of the nearest cell within
``label_um``, else ``other_label``. Points further than ``tissue_um`` from every cell are left out.

Points are called ``x<column>_y<row>``; their centres are ``(column + 0.5, row + 0.5) * step_um`` from the image corner.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from loguru import logger

from gutdecoder.reader.cell_patching import CellCenteredPatcher

__all__ = ["lattice_centres", "point_names", "point_indices", "reading_order", "label_points", "make_grid_datasets"]


def lattice_centres(ij, step_um):
    """Centres in um of lattice points (column, row)."""
    return (np.asarray(ij) + 0.5) * step_um


def point_names(ij):
    return np.array([f"x{i}_y{j}" for i, j in np.asarray(ij)], dtype=object)


def point_indices(names):
    """Lattice (column, row) of points from their names."""
    return np.array([[int(v) for v in str(n)[1:].split("_y")] for n in names], dtype=int).reshape(-1, 2)


def reading_order(xy_px, block=2048):
    """Order in which neighbouring points follow each other, so that a slide is decoded block by block."""
    xy_px = np.asarray(xy_px)
    bx, by = (xy_px // block).T
    return np.lexsort((xy_px[:, 0], xy_px[:, 1], bx, by))


def label_points(cell_xy, cell_labels, step_um, *, label_um=15.0, tissue_um=50.0, other_label="Other"):
    """Lattice points near cells and their labels (None where the nearest cell has no label). Positions in um."""
    from scipy.spatial import cKDTree
    cell_xy = np.asarray(cell_xy, float)
    lo = np.maximum(np.floor((cell_xy.min(axis=0) - tissue_um) / step_um), 0).astype(int)
    hi = np.ceil((cell_xy.max(axis=0) + tissue_um) / step_um).astype(int)
    ij = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij"), -1).reshape(-1, 2)
    distance, nearest = cKDTree(cell_xy).query(lattice_centres(ij, step_um))
    near = distance <= tissue_um
    ij, distance, nearest = ij[near], distance[near], nearest[near]
    labels = np.where(distance <= label_um, np.asarray(cell_labels, dtype=object)[nearest], other_label)
    return ij, np.array([None if pd.isna(v) else v for v in labels], dtype=object)


def _slide_of(patch_path, attrs, sample_id, metadata):
    """Slide the patches were cut from: recorded in the patch file, next to it, or in the metadata table."""
    if "image_path" in attrs:
        value = attrs["image_path"]
        return Path(value.decode() if isinstance(value, bytes) else str(value))
    folder = Path(patch_path).resolve().parent.parent
    if (folder / "metrics.json").is_file():
        value = json.loads((folder / "metrics.json").read_text()).get("img_path")
        if value and Path(value).is_file():
            return Path(value)
    if (folder / "aligned_fullres_HE.tif").exists():
        return (folder / "aligned_fullres_HE.tif").resolve()
    row = metadata[metadata["sample_id"] == sample_id] if metadata is not None else []
    if len(row) == 1:
        return Path(row.iloc[0]["directory"]) / row.iloc[0]["wsi"]
    raise FileNotFoundError(f"{sample_id}: cannot tell which slide {patch_path} was cut from")


def _check_same_pixels(patch_path, patcher_of, n=8):
    """Raise unless cell patches cut from this slide equal the stored ones, so grid patches look like cell patches."""
    with h5py.File(patch_path, "r") as f:
        if "img" not in f:
            return  # cut from the slide itself; its size is checked when patches are read
        rows = np.linspace(0, len(f["img"]) - 1, min(n, len(f["img"]))).astype(int)
        patcher = patcher_of(f["centers"][:][rows])
        for k, row in enumerate(rows):
            if not np.array_equal(patcher.crop(k), f["img"][row]):
                raise ValueError(f"{patch_path}: patch {row} differs from the slide; wrong slide or patch settings")


def make_grid_datasets(dataset_dirs, output_root, *, step_um=14.0, patch_um=112.0, label_col="cell_type",
                       label_um=15.0, tissue_um=50.0, metadata_csv=None, suffix=None, overwrite=False):
    """Write a grid version of each cell-centred dataset (coordinates only). Returns the new folders.

    All datasets must hold the same samples; the first gives positions, labels and splits, and ``patch_um`` is its width.
    """
    import anndata as ad

    from gutdecoder.bench.classification import read_patch_labels
    from gutdecoder.bench.hierarchical import _positions_um
    from gutdecoder.reader.xenium_cells import open_he_image

    dataset_dirs = [Path(d) for d in dataset_dirs]
    suffix = suffix or f"grid_{step_um:g}um"
    outputs = [Path(output_root) / f"{d.name}_{suffix}" for d in dataset_dirs]
    metadata = pd.read_csv(metadata_csv, dtype=str) if metadata_csv else None
    first = dataset_dirs[0]
    split_files = sorted((first / "splits").glob("t*_*.csv"))
    samples = pd.concat([pd.read_csv(p, dtype=str) for p in split_files]).drop_duplicates("sample_id")
    for sid in sorted(samples["sample_id"]):
        targets = [o / "patches" / f"{sid}.h5" for o in outputs]
        if not overwrite and all(t.is_file() for t in targets) and all((o / "adata" / f"{sid}.h5ad").is_file() for o in outputs):
            logger.info(f"{sid}: grid exists already")
            continue
        codes, cell_xy = _positions_um(first / "patches" / f"{sid}.h5", patch_um)
        ij, labels = label_points(cell_xy, read_patch_labels(first / "adata" / f"{sid}.h5ad", codes, label_col),
                                  step_um, label_um=label_um, tissue_um=tissue_um)
        um_per_px = None
        for source, out, target in zip(dataset_dirs, outputs, targets):
            path = source / "patches" / f"{sid}.h5"
            with h5py.File(path, "r") as f:
                attrs = {**f.attrs, **(f["img"].attrs if "img" in f else {})}
            native, size, padding = int(attrs["patch_size_native"]), int(attrs["patch_size_target"]), int(attrs.get("padding_value", 0))
            um_per_px = um_per_px or patch_um / native  # the first dataset, as in _positions_um
            slide = _slide_of(path, attrs, sid, metadata)
            image = open_he_image(slide)
            try:
                _check_same_pixels(path, lambda c: CellCenteredPatcher(image, c, native, padding_value=padding, output_size=size))
                px = lattice_centres(ij, step_um) / um_per_px
                keep = (px < [image.shape[1], image.shape[0]]).all(axis=1) & np.array([v is not None for v in labels])
                rows = np.flatnonzero(keep)
                rows = rows[reading_order(px[rows])]
                names = point_names(ij[rows])
                CellCenteredPatcher(image, px[rows], native, name=sid, padding_value=padding, output_size=size).to_h5(
                    target, names, coords_only=True, image_path=slide)
            finally:
                image.close()
            (out / "adata").mkdir(parents=True, exist_ok=True)
            obs = pd.DataFrame({label_col: labels[rows].astype(str)}, index=names.astype(str))
            ad.AnnData(np.zeros((len(rows), 1), np.float32), obs=obs).write_h5ad(out / "adata" / f"{sid}.h5ad")
        logger.info(f"{sid}: {len(codes)} cells -> {len(rows)} points {pd.Series(labels[rows]).value_counts().to_dict()}")
    for out in outputs:
        (out / "splits").mkdir(exist_ok=True)
        for p in split_files:
            shutil.copy(p, out / "splits" / p.name)
    return outputs
