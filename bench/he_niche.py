"""Neuron / glia niches from H&E alone: patches on a grid instead of on cells, optionally after a coarse scan.

    scan     112 um tiles, side by side. A model trained on "is there ENS anywhere in this tile" keeps the tiles that
             together hold ``scan_recall`` of the ENS points (out-of-fold, training samples)
    check    grid points inside the kept tiles: the model of ``bench.hierarchical`` with all its options

Steps, all with the same config (see /project/gutdecoder/kxu/hest/code/10_classification/02_config/ENS_he_only.yaml):

    python -m gutdecoder.bench.he_niche grid    --config c.yaml   # grid patches of the Xenium slides (CPU)
    python -m gutdecoder.bench.he_niche embed   --config c.yaml   # their embeddings (GPU)
    python -m gutdecoder.bench.he_niche compare --config c.yaml   # what the grid and the scan cost (CPU)
    python -m gutdecoder.bench.he_niche fit     --config c.yaml   # models for ``inference.he_slides`` (CPU)

``compare`` leaves one patient out and scores every setting on the same Xenium cells, each of which takes the call of the
nearest grid point, so the table can be read next to ``comparison.csv`` of ``bench.hierarchical``. Whether a sample
contains neurons is only used to report results.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from gutdecoder.bench.classification import _collapse_labels, _make_classifier, _subsample_per_class, read_patch_labels
from gutdecoder.bench.hierarchical import (GANGLION, GLIA, NEURON, OTHER, NicheModel, Variant, _per_sample, _positions_um,
                                           call_labels, choose_thresholds, combine, ganglion_scores, inner_folds,
                                           link_groups, load_cells)
from gutdecoder.bench.niche_eval import sample_table, summarise
from gutdecoder.reader.grid_points import make_grid_datasets, point_indices

__all__ = ["HEModel", "contains_ens", "nearest_values", "training_ids", "compare", "fit_models"]

TILE_UM = 112.0
GROUP_SIZES = (1, 3, 5, 10, 15, 20, 30, 50)
MIN_ENS_UM2 = 600.0  # smallest ENS area that makes a tile positive; less is the edge of a niche in the next tile


def contains_ens(ij, ens, half, min_points):
    """Whether the square of ``half`` lattice steps around each point holds at least ``min_points`` ENS points."""
    ij = ij - ij.min(axis=0) + half + 1
    total = np.zeros(ij.max(axis=0) + half + 1, int)
    total[ij[:, 0], ij[:, 1]] = ens
    total = total.cumsum(axis=0).cumsum(axis=1)
    (a, b), (c, d) = (ij - half - 1).T, (ij + half).T
    return total[c, d] - total[a, d] - total[c, b] + total[a, b] >= min_points


def nearest_values(xy, source_xy, values, max_um, missing):
    """Value of the nearest source point within ``max_um`` of each position, else ``missing``."""
    from scipy.spatial import cKDTree
    out = np.repeat(np.asarray(missing)[None], len(xy), axis=0)
    if len(source_xy):
        distance, nearest = cKDTree(source_xy).query(xy)
        near = distance <= max_um
        out[near] = np.asarray(values)[nearest[near]]
    return out


class HEModel:
    """Optional scan of tiles, then the niche model on grid points.

    ``every``: use each n-th point of the grid in both directions. Groups are linked over at least 1.5 grid steps.
    ``train_on``: "grid" or "cells", what the training patches of the niche model are centred on. Cut-offs always come
    from grid points, because that is what the model is applied to.
    """

    def __init__(self, variant: Variant, names, step_um, *, tile_name=None, scan=True, every=1, scan_recall=0.98, train_on="grid",
                 seed=1):
        if train_on not in ("grid", "cells"):
            raise ValueError(f"train_on must be 'grid' or 'cells', got {train_on!r}")
        self.train_on = train_on
        self.variant, self.names, self.scan, self.every = variant, list(names), scan, every
        self.base_um, self.step_um, self.scan_recall, self.seed = float(step_um), float(step_um) * every, scan_recall, seed
        self.tile_name = tile_name or self.names[0]  # patch size of the scan, about TILE_UM wide
        self.tile_cut = self.thresholds = None

    # -- scan
    def _tile_steps(self):
        return max(2, int(round(TILE_UM / self.base_um)))

    def _fit_tiles(self, cells, sample_ids):
        rows, targets = [], []
        steps = self._tile_steps()
        for s in sample_ids:
            r = cells.rows_of([s])
            ij = point_indices(cells.barcodes[r])
            has = contains_ens(ij, cells.y[r] != OTHER, steps // 2, max(1, round(MIN_ENS_UM2 / self.base_um ** 2)))
            use = (ij % (steps // 2) == 0).all(axis=1)  # tiles that overlap by half
            rows.append(r[use])
            targets.append(has[use])
        rows, targets = np.concatenate(rows), np.concatenate(targets).astype(int)
        if len(np.unique(targets)) < 2:
            raise ValueError(f"Training samples {list(sample_ids)} need tiles with and without ENS")
        pick = _subsample_per_class(targets, self.variant.max_train_per_class, np.random.default_rng(self.seed))
        return _make_classifier("logistic", self.seed, "balanced", None, None).fit(
            cells.features[self.tile_name][rows[pick]], targets[pick])

    def _tile_scores(self, model, cells, rows):
        """Score of the tile that each point lies in. Tiles are laid side by side, as on a new slide."""
        out, steps = np.zeros(len(rows)), self._tile_steps()
        for _, r in _per_sample(cells.samples[rows]):
            sample = cells.rows_of([cells.samples[rows[r[0]]]])
            tiles = sample[(point_indices(cells.barcodes[sample]) % steps == steps // 2).all(axis=1)]
            if len(tiles):
                score = model.predict_proba(cells.features[self.tile_name][tiles])[:, 1]
                out[r] = nearest_values(cells.xy[rows[r]], cells.xy[tiles], score, np.inf, 0.0)
        return out

    def score_tiles(self, X):
        """P(ENS anywhere in the tile) from tile embeddings of the first patch size."""
        return self.tile_model.predict_proba(np.asarray(X, np.float32))[:, 1]

    # -- check
    def points(self, cells, sample_ids):
        rows = cells.rows_of(sample_ids)
        return rows if self.every == 1 else rows[(point_indices(cells.barcodes[rows]) % self.every == 0).all(axis=1)]

    def _fit_niche(self, cells, sample_ids, centred):
        if self.train_on == "cells":
            if centred is None:
                raise ValueError("train_on 'cells' needs the cell-centred patches")
            return NicheModel(self.variant, self.names, self.seed).fit(centred, centred.rows_of(sample_ids))
        return NicheModel(self.variant, self.names, self.seed).fit(cells, self.points(cells, sample_ids))

    def fit(self, cells, sample_ids, patients, centred=None):
        """Fit on these samples; every cut-off comes from samples left out in turn. ``centred``: cell-centred patches."""
        rows = self.points(cells, sample_ids)
        raw, tile = np.empty((len(rows), 2 if self.variant.two_stage else 3)), np.ones(len(rows))
        for fold in inner_folds(list(sample_ids), patients):
            held = np.isin(cells.samples[rows], fold)
            rest = [s for s in sample_ids if s not in fold]
            raw[held] = self._fit_niche(cells, rest, centred).predict(cells, rows[held])
            if self.scan:
                tile[held] = self._tile_scores(self._fit_tiles(cells, rest), cells, rows[held])
        keep = np.ones(len(rows), bool)
        if self.scan:
            ens = np.sort(tile[cells.y[rows] != OTHER])
            self.tile_cut = float(ens[int((1 - self.scan_recall) * len(ens))])
            self.tile_model = self._fit_tiles(cells, sample_ids)
            keep = tile >= self.tile_cut
        r = rows[keep]
        self.thresholds = choose_thresholds(raw[keep], cells.y[r], cells.samples[r], cells.xy[r], self.variant)
        self.niche = self._fit_niche(cells, sample_ids, centred)
        self.training_samples = list(sample_ids)
        self.training_patients = sorted({patients[s] for s in sample_ids})
        return self

    def call(self, cells, rows):
        """(probabilities, classes) of these points."""
        samples, xy = cells.samples[rows], cells.xy[rows]
        if not len(rows):
            return np.empty((0, 3)), np.empty(0, int)
        proba = combine(self.niche.predict(cells, rows), samples, xy, self.variant, self.thresholds["gate"])
        return proba, call_labels(proba, samples, xy, self.variant, self.thresholds)

    def scan_and_call(self, cells, sample_ids):
        """(points looked at, probabilities, classes, points before the scan)."""
        rows = self.points(cells, sample_ids)
        kept = rows[self._tile_scores(self.tile_model, cells, rows) >= self.tile_cut] if self.scan else rows
        return (kept, *self.call(cells, kept), rows)

    def ganglion_rule(self, cells=GANGLION[0]):
        """(points, um) for ``link_groups``: about the area of ``cells`` linked cells, one cell being about 200 um2."""
        return max(min(cells, 2), int(round(cells * 200.0 / self.step_um ** 2))), max(GANGLION[1], 1.5 * self.step_um)


def _models(cfg):
    out = {}
    for name, options in cfg["settings"].items():
        options = dict(options or {})
        extra = {k: options.pop(k) for k in ("scan", "every", "scan_recall", "train_on") if k in options}
        out[name] = (Variant(**options), extra)
    return out


def _new_model(cfg, variant, extra, names):
    return HEModel(variant, variant.datasets or names[:1], cfg["step_um"], tile_name=names[0],
                   seed=cfg.get("seed", 1), **{"scan_recall": cfg.get("scan_recall", 0.98), **extra})


def _grid_dirs(cfg):
    return [Path(cfg["grid_root"]) / f"{Path(d).name}_grid_{float(cfg['step_um']):g}um" for d in cfg["cell_datasets"]]


def training_ids(dataset_dir):
    """Saved splits as (training, test) lists of sample ids."""
    folder = Path(dataset_dir) / "splits"
    n = len(list(folder.glob("train_*.csv")))
    if not n:
        raise FileNotFoundError(f"No train_<i>.csv in {folder}")
    return [tuple(pd.read_csv(folder / f"{k}_{i}.csv", dtype=str)["sample_id"].tolist() for k in ("train", "test"))
            for i in range(n)]


def _patients(cfg, ids):
    if cfg.get("patients"):
        return cfg["patients"]
    from gutdecoder.utils.prepare_eval_data import _load_patient_map, _resolve_patient_ids
    found, missing = _resolve_patient_ids(ids, *_load_patient_map(cfg["metadata_csv"]))
    if missing:
        raise ValueError(f"No patient for {missing}")
    return dict(zip(ids, found))


def _load_grid(cfg):
    dirs = _grid_dirs(cfg)
    splits = training_ids(dirs[0])
    ids = sorted({s for pair in splits for part in pair for s in part})
    cells = load_cells(ids, dirs, cfg["embed_dir"], cfg["encoder"], neuron=cfg["neuron"], glia=cfg["glia"],
                       label_col=cfg.get("label_col", "cell_type"), patch_um=cfg.get("patch_um", TILE_UM))
    # Variants name the cell datasets; the grid versions have the same embeddings under a longer name.
    cells.features = {Path(d).name: cells.features[g.name] for d, g in zip(cfg["cell_datasets"], dirs)}
    logger.info(f"{len(cells.y)} grid points: {np.bincount(cells.y, minlength=3).tolist()} neuron / glia / other")
    return cells, splits, _patients(cfg, ids)


def _load_centred(cfg, settings):
    """Cell-centred patches of the same samples, if any of the settings trains on them."""
    if not any(extra.get("train_on") == "cells" for _, extra in settings):
        return None
    dirs = [Path(d) for d in cfg["cell_datasets"]]
    ids = sorted({s for pair in training_ids(dirs[0]) for part in pair for s in part})
    return load_cells(ids, dirs, cfg["embed_dir"], cfg["encoder"], neuron=cfg["neuron"], glia=cfg["glia"],
                      label_col=cfg.get("label_col", "cell_type"), patch_um=cfg.get("patch_um", TILE_UM))


def group_sizes(member, samples, xy):
    """For each cell the size of its group of members linked within 30 um (0 if it is no member), and the group."""
    group = link_groups(member, samples, xy, 1, GANGLION[1])
    size = np.zeros(len(member), int)
    size[group >= 0] = np.bincount(group[group >= 0])[group[group >= 0]]
    return size, group


def true_group_table(truth, patients, sizes) -> pd.DataFrame:
    """Per patient: how many true neuron groups, and neuron cells, are left if smaller groups are dropped."""
    rows = []
    for p in sorted({patients[s] for s in truth}):
        found = [group_sizes(y == NEURON, np.zeros(len(y), int), xy) for s, (xy, y) in truth.items() if patients[s] == p]
        cells = np.concatenate([size[group >= 0] for size, group in found])
        groups = np.concatenate([np.bincount(group[group >= 0]) for _, group in found])
        for k in sizes:
            rows.append({"patient": p, "min_cells": k, "groups": len(groups), "smallest": int(groups.min()) if len(groups) else 0,
                         "median": float(np.median(groups)) if len(groups) else np.nan,
                         "groups_kept": float((groups >= k).mean()) if len(groups) else np.nan,
                         "cells_kept": float((cells >= k).mean()) if len(cells) else np.nan})
    return pd.DataFrame(rows)


def score_group_sizes(preds, sizes) -> list:
    """Neuron calls scored after dropping called groups below each size; size 1 is without grouping.

    ``preds``: columns sample_id, y, call (classes) and x_um, y_um, one row per true cell.
    """
    samples, xy = preds["sample_id"].to_numpy(), preds[["x_um", "y_um"]].to_numpy()
    y, member = preds["y"].to_numpy() == NEURON, preds["call"].to_numpy() == NEURON
    size, group = group_sizes(member, samples, xy)
    truth = link_groups(y, samples, xy, *GANGLION)
    free = ~pd.Series(y).groupby(samples).transform("any").to_numpy()
    rows = []
    for k in sizes:
        called = size >= max(k, 1)
        hit, n = int((called & y).sum()), int(called.sum())
        rows.append({"min_cells": k, "recall": hit / y.sum() if y.any() else np.nan, "precision": hit / n if n else np.nan,
                     "false_in_free": int((called & free).sum()), **ganglion_scores(np.where(called, group, -1), truth),
                     "groups_in_free": len(np.unique(group[called & free])),
                     "neuron_rois_called": len(np.unique(samples[called & ~free].astype(str))),
                     "free_rois_called": len(np.unique(samples[called & free].astype(str)))})
    return rows


def _true_cells(cfg, ids):
    """Position and class of every labelled Xenium cell, per sample."""
    first, out = Path(cfg["cell_datasets"][0]), {}
    for s in ids:
        codes, xy = _positions_um(first / "patches" / f"{s}.h5", cfg.get("patch_um", TILE_UM))
        labels = _collapse_labels(read_patch_labels(first / "adata" / f"{s}.h5ad", codes, cfg.get("label_col", "cell_type")),
                                  [cfg["neuron"], cfg["glia"]], "")
        keep = pd.notna(labels)
        out[s] = xy[keep], np.where(labels[keep] == cfg["neuron"], NEURON, np.where(labels[keep] == cfg["glia"], GLIA, OTHER))
    return out


def compare(cfg):
    """Leave-one-patient-out comparison of the settings, scored on cells. Returns (folder, table)."""
    cells, splits, patients = _load_grid(cfg)
    names = [Path(d).name for d in cfg["cell_datasets"]]
    truth = _true_cells(cfg, sorted({s for _, test in splits for s in test}))
    settings, sizes = _models(cfg), cfg.get("group_sizes", GROUP_SIZES)
    centred, by_size = _load_centred(cfg, settings.values()), []
    out = Path(cfg["results_dir"]) / f"he_grid_{datetime.now():%y-%m-%d-%H-%M-%S}"
    out.mkdir(parents=True)
    true_group_table(truth, patients, sizes).to_csv(out / "true_groups.csv", index=False)
    classes, table, per_sample = np.array(["neuron", "glia", "other"], dtype=object), [], []
    for name, (variant, extra) in settings.items():
        for i, (train, test) in enumerate(splits):
            if {patients[s] for s in train} & {patients[s] for s in test}:
                raise ValueError(f"split {i}: a patient is in both training and test")
            model = _new_model(cfg, variant, extra, names).fit(cells, train, patients, centred)
            kept, proba, called, before = model.scan_and_call(cells, test)
            preds, ganglia = [], {}
            for s in test:
                r = cells.samples[kept] == s
                xy, y = truth[s]
                reach = model.step_um  # a cell is at most 0.71 steps from a point of a full grid
                p = nearest_values(xy, cells.xy[kept[r]], proba[r], reach, [0.0, 0.0, 1.0])
                c = nearest_values(xy, cells.xy[kept[r]], called[r], reach, OTHER)
                one = np.zeros(len(y), int)
                ganglia[s] = ganglion_scores(link_groups(c == NEURON, one, xy, *GANGLION),
                                             link_groups(y == NEURON, one, xy, *GANGLION))
                preds.append(pd.DataFrame({"sample_id": s, "label": classes[y], "pred": classes[c],
                                           "y": y, "call": c, "x_um": xy[:, 0], "y_um": xy[:, 1],
                                           **{f"prob_{k}": p[:, j] for j, k in enumerate(classes)}}))
            preds = pd.concat(preds, ignore_index=True)
            by_size += [{"setting": name, "split": i, **row} for row in score_group_sizes(preds, sizes)]
            samples = sample_table(preds, "neuron")
            samples = samples.join(pd.DataFrame([ganglia[s] for s in samples["sample_id"]], index=samples.index))
            per_sample.append(samples.assign(setting=name, split=i, patient=samples["sample_id"].map(patients)))
            is_ens = cells.y[before] != OTHER
            called_roi = samples["called_ganglia"] > 0
            table.append({"setting": name, "split": i, "points_checked": len(kept) / len(before),
                          "ens_kept_by_scan": float(np.isin(before[is_ens], kept).mean()) if is_ens.any() else np.nan,
                          **summarise(preds, "neuron", cfg.get("report_cap", 0.001)),
                          **{k: int(samples[k].sum()) for k in ("ganglia", "ganglia_found", "called_ganglia", "called_ganglia_true")},
                          "groups_in_free": int(samples.loc[samples["free"], "called_ganglia"].sum()),
                          "neuron_rois": int((~samples["free"]).sum()),
                          "neuron_rois_called": int((~samples["free"] & called_roi).sum()),
                          "free_rois_called": int((samples["free"] & called_roi).sum())})
            logger.info(json.dumps(table[-1]))
            pd.DataFrame(table).to_csv(out / "comparison.csv", index=False)
            pd.concat(per_sample).to_csv(out / "samples.csv", index=False)
            pd.DataFrame(by_size).to_csv(out / "group_sizes.csv", index=False)
    return out, pd.DataFrame(table)


def _patch_sizes(cfg, names, ids) -> dict:
    """Width in um and output pixels of each patch size, read from the patches the models are trained on."""
    import h5py
    dirs, pixels = _grid_dirs(cfg), {}
    for d in dirs:
        for s in ids:
            with h5py.File(d / "patches" / f"{s}.h5", "r") as f:
                pixels[d, s] = int(f.attrs["patch_size_native"]), int(f.attrs["patch_size_target"])
    width = cfg.get("patch_um", TILE_UM)
    return {name: (float(np.median([width * pixels[d, s][0] / pixels[dirs[0], s][0] for s in ids])), pixels[d, ids[0]][1])
            for d, name in zip(dirs, names)}


def fit_models(cfg):
    """Fit ``final_setting`` for slides: on all patients, and once without each patient, for slides of that patient."""
    import joblib

    from gutdecoder.reader.sample_meta import patient_key
    cells, splits, patients = _load_grid(cfg)
    names = [Path(d).name for d in cfg["cell_datasets"]]
    variant, extra = _models(cfg)[cfg["final_setting"]]
    centred = _load_centred(cfg, [(variant, extra)])
    ids = sorted(set(cells.samples))
    sizes = _patch_sizes(cfg, names, ids)
    folder = Path(cfg["models_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    index = {}
    for left_out in [None, *sorted({patients[s] for s in ids})]:
        train = [s for s in ids if patients[s] != left_out]
        model = _new_model(cfg, variant, extra, names).fit(cells, train, patients, centred)
        key = patient_key(left_out) if left_out else None
        file = f"without_{key.replace('/', '_')}.pkl" if key else "all.pkl"
        joblib.dump({"model": model, "sizes": sizes, "encoder": cfg["encoder"], "setting": cfg["final_setting"],
                     "left_out": key}, folder / file)
        index[key or "all"] = file
        logger.info(f"{file}: trained on {model.training_patients}, thresholds {model.thresholds}, scan cut-off {model.tile_cut}")
    (folder / "models.json").write_text(json.dumps(index, indent=2))
    return folder


def main(argv=None):
    from gutdecoder.utils.workflow_config import load_config
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["grid", "embed", "compare", "fit"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.step == "grid":
        print(*make_grid_datasets(cfg["cell_datasets"], cfg["grid_root"], step_um=float(cfg["step_um"]),
                                  patch_um=cfg.get("patch_um", TILE_UM), label_col=cfg.get("label_col", "cell_type"),
                                  label_um=cfg.get("label_um", 15.0), tissue_um=cfg.get("tissue_um", 50.0),
                                  metadata_csv=cfg.get("metadata_csv")), sep="\n")
    elif args.step == "embed":
        import torch

        from gutdecoder.bench.classification import _ensure_embeddings
        for d in _grid_dirs(cfg):
            ids = sorted({s for pair in training_ids(d) for part in pair for s in part})
            _ensure_embeddings([(s, f"patches/{s}.h5") for s in ids], d, Path(cfg["embed_dir"]) / d.name / cfg["encoder"],
                               cfg["encoder"], cfg["weights_root"], None, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                               cfg.get("batch_size", 256), cfg.get("num_workers", 6), False)
    elif args.step == "compare":
        out, table = compare(cfg)
        print(table.round(4).to_string(index=False))
        for name, title in (("true_groups", "True neuron groups (linked within 30 um) left when smaller ones are dropped"),
                            ("group_sizes", "Neuron calls when called groups below min_cells are dropped (1 = no grouping)")):
            print(f"\n{title}")
            print(pd.read_csv(out / f"{name}.csv").round(4).to_string(index=False))
        logger.info(f"Done: {out}")
    else:
        logger.info(f"Done: {fit_models(cfg)}")


if __name__ == "__main__":
    main()
