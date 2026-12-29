"""How many cells lie around a cell, and what ganglia are made of. Helps to choose a smoothing distance.

Uses positions and labels only (no embeddings, no model), so it is quick. Takes the config of ``bench.hierarchical``:

    python -m gutdecoder.bench.niche_neighbourhood --config config.yaml [--radii 10 15 25 50]

Writes to ``<results_dir>/neighbourhood_<time>/``:

    neighbourhood.csv   per patient, class and radius: cells within the radius (the cell itself included) and their niches
    ganglia.csv         one row per ganglion, i.e. a group of at least 5 neuron-niche cells linked within 30 um
    composition.csv     other annotations in the h5ad (e.g. cell types): share among cells in ganglia, among all
                        cells within 25 um of one, and among all cells
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from gutdecoder.bench.hierarchical import GLIA, NEURON, OTHER, _links, _positions_um, neighbours

__all__ = ["neighbourhood_table", "ganglion_groups", "ganglion_table", "run"]

CLASSES = {NEURON: "neuron", GLIA: "glia", OTHER: "other"}


def neighbourhood_counts(xy, y, radius_um):
    """Cells x 3: number of neuron-, glia- and other-niche cells within the radius, the cell itself included."""
    return np.asarray(neighbours(xy, radius_um) @ np.eye(3)[y])


def neighbourhood_table(counts, y) -> pd.DataFrame:
    """Summary per class of the central cell."""
    rows = []
    for c, name in CLASSES.items():
        n = counts[y == c]
        if len(n):
            total = n.sum(axis=1)
            low, mid, high = np.percentile(total, [10, 50, 90])
            rows.append({"centre": name, "cells": len(n), "median_within": mid, "p10_within": low, "p90_within": high,
                         **{f"share_{v}": float((n[:, k] / total).mean()) for k, v in CLASSES.items()}})
    return pd.DataFrame(rows)


def ganglion_groups(xy, y, link_um=30.0, min_cells=5):
    """Ganglion number of each cell, -1 for cells in none."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    out, rows = np.full(len(y), -1), np.flatnonzero(y == NEURON)
    if not len(rows):
        return out
    i, j = _links(xy[rows], link_um).T
    _, group = connected_components(sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(rows),) * 2), directed=False)
    big = np.flatnonzero(np.bincount(group) >= min_cells)
    number = np.full(group.max() + 1, -1)
    number[big] = np.arange(len(big))
    out[rows] = number[group]
    return out


def ganglion_table(xy, group) -> pd.DataFrame:
    rows = []
    for g in range(group.max() + 1):
        p = xy[group == g]
        spread = np.ptp(p, axis=0)
        rows.append({"ganglion": g, "neuron_niche_cells": len(p), "x_um": p[:, 0].mean(), "y_um": p[:, 1].mean(),
                     "long_side_um": spread.max(), "short_side_um": spread.min()})
    return pd.DataFrame(rows)


def _annotations(path, codes, skip):
    """Text columns of obs with 2 to 60 values, in the order of ``codes``."""
    import anndata as ad
    adata = ad.read_h5ad(path, backed="r")
    try:
        obs = adata.obs.copy()
    finally:
        adata.file.close()
    obs.index = obs.index.astype(str)
    obs = obs.reindex(codes)
    keep = [c for c in obs if c != skip and not pd.api.types.is_numeric_dtype(obs[c]) and 2 <= obs[c].nunique() <= 60]
    return obs[keep].astype(object).where(obs[keep].notna(), "unlabelled").astype(str)


def run(cfg, radii=(10, 15, 25, 50), near_um=25.0):
    from gutdecoder.bench.classification import _collapse_labels, read_patch_labels
    from gutdecoder.utils.prepare_eval_data import _load_patient_map, _resolve_patient_ids

    first, neuron, glia = Path(cfg["dataset_dirs"][0]), cfg["neuron"], cfg["glia"]
    label_col = cfg.get("label_col", "cell_type")
    ids = sorted(p.stem for p in (first / "patches").glob("*.h5"))
    resolved, _ = _resolve_patient_ids(ids, *_load_patient_map(cfg["metadata_csv"]))
    patients = dict(zip(ids, resolved))
    counts, ys, ganglia, notes = {}, {}, [], []
    for sid in ids:
        codes, xy = _positions_um(first / "patches" / f"{sid}.h5", cfg.get("patch_um", 112.0))
        path = first / "adata" / f"{sid}.h5ad"
        labels = _collapse_labels(read_patch_labels(path, codes, label_col), [neuron, glia], "")
        keep = pd.notna(labels)
        codes, xy, labels = np.asarray(codes, dtype=object)[keep], xy[keep], labels[keep]
        y = np.where(labels == neuron, NEURON, np.where(labels == glia, GLIA, OTHER))
        ys.setdefault(patients[sid], []).append(y)
        for r in radii:
            counts.setdefault((patients[sid], r), []).append(neighbourhood_counts(xy, y, r))
        group = ganglion_groups(xy, y)
        ganglia.append(ganglion_table(xy, group).assign(sample_id=sid, patient=patients[sid]))
        inside = group >= 0
        near = np.asarray(neighbours(xy, near_um) @ inside.astype(float)) > 0
        for column, values in _annotations(path, codes, label_col).items():
            for where, mask in (("in_ganglia", inside), ("near_ganglia", near), ("all", np.ones(len(y), bool))):
                notes.append(values[mask].value_counts().rename("cells").rename_axis("value").reset_index()
                             .assign(column=column, where=where, patient=patients[sid]))

    table = pd.concat([neighbourhood_table(np.concatenate(c), np.concatenate(ys[p])).assign(patient=p, radius_um=r)
                       for (p, r), c in counts.items()], ignore_index=True)
    ganglia = pd.concat(ganglia, ignore_index=True)
    composition = pd.DataFrame()
    if notes:
        composition = (pd.concat(notes).groupby(["patient", "column", "value", "where"])["cells"].sum()
                       .unstack("where", fill_value=0))
        composition = (composition / composition.groupby(level=["patient", "column"]).transform("sum")).reset_index()
    out = Path(cfg["results_dir"]) / f"neighbourhood_{datetime.now():%y-%m-%d-%H-%M-%S}"
    out.mkdir(parents=True)
    for name, d in (("neighbourhood", table), ("ganglia", ganglia), ("composition", composition)):
        d.to_csv(out / f"{name}.csv", index=False)
    return out, table, ganglia, composition


def main(argv=None):
    from gutdecoder.utils.workflow_config import load_config
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--radii", type=float, nargs="+", default=[10, 15, 25, 50])
    args = parser.parse_args(argv)
    out, table, ganglia, composition = run(load_config(args.config), args.radii)
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 400):
        print(table.round(3).to_string(index=False), "\n")
        if len(ganglia):
            print(ganglia.groupby("patient")[["neuron_niche_cells", "long_side_um", "short_side_um"]].describe().round(1).T, "\n")
        if len(composition):
            top = composition[composition.get("in_ganglia", 0) >= 0.01]
            print(top.round(3).to_string(index=False))
    print(f"\nDone: {out}")


if __name__ == "__main__":
    main()
