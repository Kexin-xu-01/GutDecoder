"""Prepare cell-level HEST benchmark data from Broad SpatialData Zarr stores.

Adapted from ``notebooks/create_cell_centered_patches_for_hest.ipynb`` (Broad
challenge ResNet50 + ridge quickstarter). SpatialData is an optional reader;
array/AnnData preparation does not import it.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from gutdecoder.reader.cell_patching import CellCenteredPatcher, extract_spatial_positions
from gutdecoder.reader.patch_storage import spatialdata_image
from gutdecoder.utils.split_plan import round_robin_plan, write_plan


def _sample_name(name):
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"Invalid sample name: {name!r}")
    return name


def prepare_cell_sample(image, adata, output_dir, sample_id, *, target_patch_size=32,
                        size_subset=None, seed=42, padding_value=0, overwrite=False,
                        coords_only=False, image_path=None, image_key=None):
    """Write paired patches and expression without normalizing counts.

    ``image`` is native-resolution RGB HWC; ``adata.obsm['spatial']`` contains
    matching native (x, y) cell centres. Existing observation names are retained
    verbatim as patch barcodes. Only one patch is materialized at a time.
    ``coords_only=True`` stores no images; patches are then read from ``image_path``, a slide
    file or a SpatialData Zarr store (with ``image_key``) holding the same pixels as ``image``.
    """
    sample_id = _sample_name(sample_id)
    if adata.n_obs == 0 or not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError("Expression must contain cells and unique observation/gene names")
    if "spatial" not in adata.obsm:
        raise ValueError("adata.obsm['spatial'] is required in native image pixels")
    if size_subset is not None and (not isinstance(size_subset, (int, np.integer)) or size_subset <= 0):
        raise ValueError("size_subset must be a positive integer or None")
    output_dir = Path(output_dir)
    patch_path = output_dir / "patches" / f"{sample_id}.h5"
    expr_path = output_dir / "adata" / f"{sample_id}.h5ad"
    if not overwrite and (patch_path.exists() or expr_path.exists()):
        raise FileExistsError(f"Output for {sample_id} already exists; use overwrite=True to replace it")
    selected = np.arange(adata.n_obs)
    if size_subset is not None and size_subset < len(selected):
        selected = np.sort(np.random.default_rng(seed).choice(selected, size_subset, replace=False))
    expression = adata[selected].copy()
    patcher = CellCenteredPatcher(image, expression.obsm["spatial"], target_patch_size,
                                 name=sample_id, padding_value=padding_value)
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    expr_path.parent.mkdir(parents=True, exist_ok=True)
    # Build both outputs successfully before publishing either one.
    with tempfile.TemporaryDirectory(prefix=".cell-sample-", dir=output_dir) as staging:
        staged = Path(staging)
        patcher.to_h5(staged / "patches.h5", expression.obs_names, coords_only=coords_only,
                      image_path=image_path, image_key=image_key)
        expression.write_h5ad(staged / "expression.h5ad")
        (staged / "patches.h5").replace(patch_path)
        (staged / "expression.h5ad").replace(expr_path)
    return {"sample_id": sample_id, "patches_path": str(patch_path),
            "expr_path": str(expr_path), "n_cells": expression.n_obs}


def prepare_spatialdata_sample(sdata, output_dir, sample_id, *, table_key="anucleus",
                               image_key="HE_original", label_key="HE_nuc_original",
                               cell_id_col="cell_id", gene_symbol_col="gene_symbols", **kwargs):
    """Adapt the notebook's native-coordinate SpatialData layout to paired files.

    The expression table defines cell order, never the challenge split table.
    All requested labels must exist. This function does not alter the input.
    The label image is materialized to calculate centroids; the RGB image stays
    lazy where the underlying array supports slicing. With ``coords_only=True``
    pass the Zarr store as ``image_path``.
    """
    expression = sdata[table_key].copy()
    if expression.obs[cell_id_col].duplicated().any():
        raise ValueError("Expression table cell IDs must be unique")
    if gene_symbol_col is not None:
        expression.var_names = expression.var[gene_symbol_col].astype(str).values
    expression.obsm["spatial"] = extract_spatial_positions(
        sdata, expression.obs[cell_id_col], label_key=label_key)
    # Notebook SpatialData images are CHW. Array-based HWC users should
    # call prepare_cell_sample directly to avoid ambiguous dimensions.
    image = spatialdata_image(sdata, image_key)
    return prepare_cell_sample(image, expression, output_dir, sample_id, image_key=image_key, **kwargs)


def _plan_cell_splits(ids, groups, n_folds, seed):
    """Validated held-out folds for ``ids``; nothing is written."""
    memberships = {}
    for sid in ids:
        _sample_name(sid)
        group = groups.get(sid) if groups is not None else sid
        if group is None or str(group).strip() == "":
            raise ValueError(f"Missing group for {sid}")
        memberships.setdefault(group, []).append(sid)
    k = len(memberships) if n_folds is None else n_folds
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= len(memberships):
        raise ValueError("n_folds must be between 2 and the number of independent groups")
    return round_robin_plan(memberships, k, np.random.RandomState(seed))


def _warn_reused_splits(split_dir, sample_ids, groups):
    """Loudly report that existing splits are kept, and how they disagree with the new data."""
    import pandas as pd
    from loguru import logger

    folds = {p.stem.split("_", 1)[1]: [set(pd.read_csv(split_dir / f"{k}_{p.stem.split('_', 1)[1]}.csv",
                                                      dtype={"sample_id": str})["sample_id"])
                                       for k in ("train", "test")]
             for p in sorted(split_dir.glob("train_*.csv"))
             if (split_dir / p.name.replace("train_", "test_", 1)).is_file()}
    used = set().union(*(s for pair in folds.values() for s in pair))
    lines = [f"EXISTING SPLITS KEPT, NO NEW SPLITS MADE: {split_dir}",
             "Patches and labels were replaced, but the old train/test CSVs are used as they are;",
             "n_folds, seed and groups of this call have no effect on them.",
             f"To make new splits, move that folder away and run this again. Old folds: {len(folds)}"]
    unused, gone = sorted(set(sample_ids) - used), sorted(used - set(sample_ids))
    if unused:
        lines.append(f"NOT USED, missing from the old splits ({len(unused)}): {unused}")
    if gone:
        lines.append(f"IN THE OLD SPLITS BUT NOT IN THIS DATASET, so any old files are used ({len(gone)}): {gone}")
    leaks = {fold: sorted({str(groups[s]) for s in train if s in groups} & {str(groups[s]) for s in test if s in groups})
             for fold, (train, test) in folds.items()}
    leaks = {fold: shared for fold, shared in leaks.items() if shared}
    if leaks:
        lines.append(f"SAME PATIENT/GROUP IN TRAIN AND TEST, by fold: {leaks}")
    bar = "!" * 100
    logger.warning("\n".join(["", bar, *(f"!!  {line}" for line in lines), bar]))


def create_cell_splits(dataset_dir, sample_ids=None, *, groups=None, n_folds=None, seed=42):
    """Write complete sample/group-held-out folds in the existing HEST CSV schema.

    By default each sample is held out once. Supply sample -> patient mappings
    to keep multiple sections from the same patient together. ``n_folds`` uses
    every sample exactly once for testing rather than truncating leave-one-out.
    """
    dataset_dir = Path(dataset_dir)
    ids = sorted(sample_ids if sample_ids is not None else
                 (p.stem for p in (dataset_dir / "patches").glob("*.h5")))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Provide nonempty unique sample IDs")
    for sid in ids:
        _sample_name(sid)
        for path in [dataset_dir / "patches" / f"{sid}.h5", dataset_dir / "adata" / f"{sid}.h5ad"]:
            if not path.is_file():
                raise FileNotFoundError(path)
    plan = _plan_cell_splits(ids, groups, n_folds, seed)
    split_dir = dataset_dir / "splits"
    if split_dir.exists() and any(split_dir.iterdir()):
        raise FileExistsError(f"Split directory must be empty: {split_dir}")
    write_plan(split_dir, plan)
    return plan


def prepare_cell_centered_dataset(data_dir, output_dir, sample_ids=None, *, groups=None,
                                  n_folds=None, seed=42, **kwargs):
    """Read Zarr samples, prepare paired data, intersect genes and create CV folds.

    Requires the ``spatialdata`` extra. Already normalized challenge targets
    are preserved. Output is directly consumable by GutDecoder's benchmark.
    Existing sample outputs require explicit ``overwrite=True``; existing split
    CSVs must be moved aside before rebuilding a dataset.
    """
    import anndata as ad
    try:
        import spatialdata as sd
    except ImportError as exc:
        raise ImportError("Install gutdecoder[spatialdata] to read SpatialData Zarr stores") from exc

    data_dir, output_dir = Path(data_dir), Path(output_dir)
    ids = list(sample_ids) if sample_ids is not None else sorted(p.stem for p in data_dir.glob("*.zarr"))
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("At least two unique samples are required for training and evaluation")
    for sid in ids:
        _sample_name(sid)
    if groups is not None:
        for sid in ids:
            if sid not in groups or groups[sid] is None or str(groups[sid]).strip() == "":
                raise ValueError(f"Missing group for {sid}")
    group_count = len(set(groups[sid] for sid in ids)) if groups is not None else len(ids)
    if group_count < 2 or (n_folds is not None and
                          (not isinstance(n_folds, (int, np.integer)) or not 2 <= n_folds <= group_count)):
        raise ValueError("At least two independent groups and a valid n_folds are required")
    if (output_dir / "splits").exists() and any((output_dir / "splits").iterdir()):
        raise FileExistsError("Move existing split CSVs aside before preparing the dataset")
    records, common = [], None
    for sid in ids:
        store = data_dir / f"{sid}.zarr"
        sdata = sd.read_zarr(str(store))
        source = {"image_path": store} if kwargs.get("coords_only") else {}
        record = prepare_spatialdata_sample(sdata, output_dir, sid, seed=seed, **source, **kwargs)
        records.append(record)
        expression = ad.read_h5ad(record["expr_path"], backed="r")
        try:
            genes = expression.var_names.tolist()
            gene_set = set(genes)
            common = genes if common is None else [gene for gene in common if gene in gene_set]
        finally:
            expression.file.close()
        del sdata
    if not common:
        raise ValueError("No common genes across samples")
    (output_dir / "var_genes.json").write_text(json.dumps({"genes": common}, indent=2) + "\n")
    create_cell_splits(output_dir, ids, groups=groups, n_folds=n_folds, seed=seed)
    return records


def create_cell_label_dataset(save_dir, base_root, *, prefix="XeniumPR", slide_subdirs=("slide1", "slide2"),
                              ids=None, exclude_ids=None, metadata_csv="default", groups=None,
                              n_folds=None, symlink=False, seed=42, label_col="cell_type"):
    """Benchmark dataset of cell-type samples (``reader.xenium_cells`` ``*_celltype`` folders).

    Discovers ``<base_root>/<slide>/<ROI>`` folders and names samples exactly like
    ``create_benchmark_data_multislide`` (e.g. ``XeniumPR11S1ROI7``), copies (or symlinks) their
    patches and adatas to ``save_dir/patches`` and ``save_dir/adata``, and writes held-out
    splits. There is no gene selection (these adatas carry labels, not expression). Samples are
    grouped by patient from ``metadata_csv`` (``"default"``: the HEST metadata CSV) unless
    ``groups`` maps sample -> group; ``n_folds=None`` holds out one group per fold.
    If ``save_dir/splits`` already has files, the data is replaced but those splits are kept, with
    a loud warning.
    """
    import anndata as ad
    from loguru import logger
    from gutdecoder.utils.prepare_eval_data import (
        _DEFAULT_METADATA_CSV, _discover_samples_from_roots, _load_patient_map, _resolve_patient_ids, _transfer)

    save_dir, base_root = Path(save_dir), Path(base_root)
    samples = _discover_samples_from_roots([base_root / s for s in slide_subdirs], prefix=prefix, ids=ids)
    sample_ids = sorted(sid for sid in samples if sid not in set(exclude_ids or ()))
    if not sample_ids:
        raise ValueError(f"No cell-type samples (with aligned_adata.h5ad) under {base_root}")
    for sid in sample_ids:
        if samples[sid]["patch"] is None:
            raise FileNotFoundError(f"{sid}: no patches/*.h5 next to {samples[sid]['adata']}")
        obs = ad.read_h5ad(samples[sid]["adata"], backed="r")
        try:
            if label_col not in obs.obs.columns:
                raise KeyError(f"{sid}: obs has no '{label_col}' column; is {base_root} a cell-type folder?")
        finally:
            obs.file.close()
    if groups is None:
        patient_map, meta_df = _load_patient_map(_DEFAULT_METADATA_CSV if metadata_csv == "default" else metadata_csv)
        patients, unresolved = _resolve_patient_ids(sample_ids, patient_map, meta_df)
        if unresolved:
            logger.warning(f"{len(unresolved)} samples have no patient in the metadata CSV; "
                           f"each is its own group: {unresolved[:20]}")
        groups = dict(zip(sample_ids, patients))

    # Find problems with the folds before any file is replaced.
    split_dir = save_dir / "splits"
    keep_splits = split_dir.is_dir() and any(split_dir.iterdir())
    if not keep_splits:
        _plan_cell_splits(sample_ids, groups, n_folds, seed)

    missing = []
    for sid in sample_ids:
        _transfer(samples[sid]["patch"], save_dir / "patches" / f"{sid}.h5", "patch", symlink, missing)
        _transfer(samples[sid]["adata"], save_dir / "adata" / f"{sid}.h5ad", "adata", symlink, missing)
    if missing:
        raise FileNotFoundError(f"Missing files: {missing}")
    if not keep_splits:
        create_cell_splits(save_dir, sample_ids, groups=groups, n_folds=n_folds, seed=seed)
    logger.info(f"Cell-type dataset with {len(sample_ids)} samples created at {save_dir}")
    if keep_splits:
        _warn_reused_splits(split_dir, sample_ids, groups)
    return {"sample_ids": sample_ids, "groups": groups}
