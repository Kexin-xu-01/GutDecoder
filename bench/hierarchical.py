"""Neuron / glia / other classification that limits neuron calls on neuron-free tissue.

Works on embeddings saved by ``bench/classification.py`` (no GPU). Each *variant* is a set of options, so
improvements can be added one at a time and compared on the same held-out patients:

    two_stage          P(neuron) = P(ENS) x P(neuron | ENS) instead of one three-class model
    balance_samples    training cells are spread evenly over samples (ROIs)
    hard_negatives     refit after adding this many non-neuron cells that scored highest for neuron
    free_glia_weight   weight of glia cells from neuron-free samples when separating neuron from glia
    datasets           names of patch sizes to concatenate per cell (default: the first)
    pca                PCA components, or null
    smooth_um          average probabilities over cells within this distance
    min_cluster        drop neuron calls in groups of fewer cells (linked within ``link_um``)
    threshold          "capped": neuron cut-off from inner cross-validation on the training samples, the lowest
                       that keeps false calls in every neuron-free training sample within ``cap``;
                       "argmax": likeliest class, as in ``bench/classification.py``
    cap                allowed share of cells called neuron per neuron-free sample
    max_false_groups   also allow at most this many called groups per neuron-free sample (null = no limit)

Test samples are never used to fit a model or choose a threshold. Choosing between variants by their test
results is still optimistic; confirm the chosen one on new patients.

    python -m gutdecoder.bench.hierarchical --config config.yaml

Output has the layout of a classification run, with variants in place of encoders, so
``vis.classification`` and ``load_predictions`` read it. Also written: ``comparison.csv``, ``samples.csv``
and, per split, ``thresholds.json``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from gutdecoder.bench.classification import (METRICS, _collapse_labels, _decode, _make_classifier, _merge_splits,
                                             _subsample_per_class, _write_json, classification_metrics,
                                             read_patch_labels)
from gutdecoder.bench.niche_eval import sample_table, summarise

__all__ = ["Variant", "Cells", "load_cells", "NicheModel", "choose_thresholds", "call_labels", "inner_folds",
           "smooth", "keep_groups", "run_hierarchical"]

NEURON, GLIA, OTHER = 0, 1, 2  # columns of every probability matrix


@dataclass
class Variant:
    two_stage: bool = False
    balance_samples: bool = False
    hard_negatives: int = 0
    hard_weight: float = 2.0
    hard_margin_um: float = 50.0    # not taken this close to a neuron cell, where labels are uncertain
    free_glia_weight: float = 1.0
    datasets: list | None = None
    pca: int | None = None
    smooth_um: float = 0.0
    min_cluster: int = 1
    link_um: float = 30.0
    threshold: str = "capped"
    cap: float = 0.001
    max_false_groups: int | None = None
    max_train_per_class: int | None = 10000

    def __post_init__(self):
        if self.threshold not in ("capped", "argmax"):
            raise ValueError(f"threshold must be 'capped' or 'argmax', got {self.threshold!r}")
        if not 0 <= self.cap < 1:
            raise ValueError("cap must be in [0, 1)")


@dataclass
class Cells:
    """All cells of a dataset. Rows of every array agree."""
    samples: np.ndarray
    barcodes: np.ndarray
    y: np.ndarray               # NEURON, GLIA or OTHER
    xy: np.ndarray              # um
    features: dict              # dataset name -> cells x dimensions

    def take(self, rows, names):
        return np.concatenate([self.features[n][rows] for n in names], axis=1)

    def rows_of(self, sample_ids):
        """Rows of these samples, in the order given."""
        return np.concatenate([np.flatnonzero(self.samples == s) for s in sample_ids])


# ---------------------------------------------------------------- loading

def _positions_um(patch_path, patch_um):
    """Barcodes and cell positions in um; the native crop is ``patch_um`` wide."""
    import h5py
    with h5py.File(patch_path, "r") as f:
        if "centers" not in f:
            raise ValueError(f"{patch_path} is not a cell-centred patch file")
        owner = f["img"] if "img" in f else f
        um_per_px = float(patch_um) / float(owner.attrs["patch_size_native"])
        codes = _decode(f["barcodes" if "barcodes" in f else "barcode"][:])
        return codes, f["centers"][:].astype(float) * um_per_px


def _saved_embeddings(embed_path, patch_path):
    import h5py
    from gutdecoder.utils.artifacts import embeddings_are_current

    if not embeddings_are_current(embed_path, patch_path):
        raise FileNotFoundError(f"No complete embeddings at {embed_path}; run bench.classification for this "
                                "dataset and encoder first")
    with h5py.File(embed_path, "r") as f:
        return _decode(f["barcodes" if "barcodes" in f else "barcode"][:]), f["embeddings"][:].astype(np.float32)


def _align(codes, wanted, what):
    index = pd.Index(codes)
    if not index.is_unique:
        raise ValueError(f"{what}: repeated barcodes")
    rows = index.get_indexer(wanted)
    if (rows < 0).any():
        raise ValueError(f"{what}: {int((rows < 0).sum())} cells of the first dataset are missing")
    return rows


def load_cells(sample_ids, dataset_dirs, embed_dir, encoder, *, neuron, glia, label_col="cell_type",
               patch_um=112.0) -> Cells:
    """Labels and positions from the first dataset; embeddings of every dataset, joined by barcode."""
    dataset_dirs = [Path(d) for d in dataset_dirs]
    parts = {"samples": [], "barcodes": [], "y": [], "xy": []}
    features = {d.name: [] for d in dataset_dirs}
    for sid in sample_ids:
        first = dataset_dirs[0]
        codes, xy = _positions_um(first / "patches" / f"{sid}.h5", patch_um)
        labels = _collapse_labels(read_patch_labels(first / "adata" / f"{sid}.h5ad", codes, label_col),
                                  [neuron, glia], "")
        keep = pd.notna(labels)
        codes, labels = np.asarray(codes, dtype=object)[keep], labels[keep]
        parts["samples"].append(np.full(len(codes), sid, dtype=object))
        parts["barcodes"].append(codes)
        parts["y"].append(np.where(labels == neuron, NEURON, np.where(labels == glia, GLIA, OTHER)))
        parts["xy"].append(xy[keep])
        for d in dataset_dirs:
            saved, X = _saved_embeddings(Path(embed_dir) / d.name / encoder / f"{sid}.h5", d / "patches" / f"{sid}.h5")
            features[d.name].append(X[_align(saved, codes, f"{d.name}/{encoder}/{sid}")])
    return Cells(**{k: np.concatenate(v) for k, v in parts.items()},
                 features={k: np.concatenate(v) for k, v in features.items()})


# ---------------------------------------------------------------- space

def _per_sample(samples):
    for s in pd.unique(np.asarray(samples)):
        yield s, np.flatnonzero(samples == s)


def _links(xy, radius):
    from scipy.spatial import cKDTree
    return cKDTree(xy).query_pairs(radius, output_type="ndarray")


def smooth(proba, samples, xy, radius_um):
    """Mean probability over the cells within ``radius_um`` in the same sample, itself included."""
    from scipy import sparse
    if not radius_um:
        return proba
    out = np.empty_like(proba)
    for _, rows in _per_sample(samples):
        i, j = _links(xy[rows], radius_um).T
        n, me = len(rows), np.arange(len(rows))
        near = sparse.csr_matrix((np.ones(2 * len(i) + n), (np.r_[i, j, me], np.r_[j, i, me])), shape=(n, n))
        out[rows] = near @ proba[rows] / np.asarray(near.sum(axis=1))
    return out


def keep_groups(called, samples, xy, min_cells, link_um):
    """Calls that belong to a group of at least ``min_cells`` linked calls, and the groups per sample."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    kept, groups = np.zeros(len(called), dtype=bool), {}
    for s, rows in _per_sample(samples):
        rows = rows[called[rows]]
        groups[s] = 0
        if not len(rows):
            continue
        i, j = _links(xy[rows], link_um).T
        _, group = connected_components(sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(rows),) * 2),
                                        directed=False)
        big = np.bincount(group) >= min_cells
        kept[rows], groups[s] = big[group], int(big.sum())
    return kept, groups


# ---------------------------------------------------------------- model

def _spread(y, samples, max_per_class, rng):
    """Up to ``max_per_class`` rows per class, as evenly over samples as their sizes allow."""
    if max_per_class is None:
        return np.arange(len(y))
    keep = []
    for c in np.unique(y):
        pools = sorted((np.flatnonzero((y == c) & (samples == s)) for s in np.unique(samples[y == c])), key=len)
        left = max_per_class
        for k, pool in enumerate(pools):
            n = min(len(pool), left // (len(pools) - k))
            keep.append(rng.choice(pool, n, replace=False))
            left -= n
    return np.sort(np.concatenate(keep))


class NicheModel:
    """Classifier returning P(neuron), P(glia), P(other) for rows of ``Cells``."""

    def __init__(self, variant: Variant, names, seed: int = 1):
        self.variant, self.names, self.seed = variant, list(names), seed

    def _classifier(self, X, y, weight):
        v = self.variant
        model = _make_classifier("logistic", self.seed, "balanced", "PCA" if v.pca else None, v.pca)
        # Unweighted fits match bench.classification exactly.
        return model.fit(X, y) if np.all(weight == 1) else model.fit(X, y, clf__sample_weight=weight)

    def _fit(self, cells, rows, weight, free):
        X, y = cells.take(rows, self.names), cells.y[rows]
        if not self.variant.two_stage:
            self.models = [self._classifier(X, y, weight)]
            return
        ens = y != OTHER
        glia_weight = np.where((y == GLIA) & np.isin(cells.samples[rows], free), self.variant.free_glia_weight, 1.0)
        self.models = [self._classifier(X, ens.astype(int), weight),
                       self._classifier(X[ens], (y[ens] == NEURON).astype(int), (weight * glia_weight)[ens])]

    def fit(self, cells: Cells, rows):
        v, rng = self.variant, np.random.default_rng(self.seed)
        rows = np.asarray(rows)
        y, samples = cells.y[rows], cells.samples[rows]
        missing = {NEURON, GLIA, OTHER} - set(np.unique(y).tolist())
        if missing:
            raise ValueError(f"Training samples {sorted(set(samples))} lack class(es) "
                             f"{[('neuron', 'glia', 'other')[m] for m in sorted(missing)]}")
        free = [s for s, r in _per_sample(samples) if not (y[r] == NEURON).any()]
        picked = rows[_spread(y, samples, v.max_train_per_class, rng) if v.balance_samples
                      else _subsample_per_class(y, v.max_train_per_class, rng)]
        weight = np.ones(len(picked))
        self._fit(cells, picked, weight, free)
        if v.hard_negatives:
            hard = self._hard_negatives(cells, rows)
            weight[np.isin(picked, hard)] = v.hard_weight
            new = np.setdiff1d(hard, picked)
            picked = np.concatenate([picked, new])
            weight = np.concatenate([weight, np.full(len(new), v.hard_weight)])
            self._fit(cells, picked, weight, free)
        return self

    def _hard_negatives(self, cells, rows):
        """Non-neuron training cells most like neurons, an equal number per sample."""
        from scipy.spatial import cKDTree
        found, samples = [], list(_per_sample(cells.samples[rows]))
        for _, r in samples:
            r = rows[r]
            neuron = cells.y[r] == NEURON
            candidates = r[~neuron]
            if neuron.any() and len(candidates):
                distance, _ = cKDTree(cells.xy[r[neuron]]).query(cells.xy[candidates])
                candidates = candidates[distance > self.variant.hard_margin_um]
            if len(candidates):
                score = self.predict(cells, candidates)[:, NEURON]
                found.append(candidates[np.argsort(-score, kind="stable")[:max(1, self.variant.hard_negatives // len(samples))]])
        return np.concatenate(found) if found else np.array([], dtype=int)

    def predict(self, cells: Cells, rows, chunk=50000):
        rows = np.asarray(rows)
        out = np.empty((len(rows), 3))
        for start in range(0, len(rows), chunk):
            part = slice(start, start + chunk)
            X = cells.take(rows[part], self.names)
            if self.variant.two_stage:
                ens, neuron = (m.predict_proba(X)[:, 1] for m in self.models)
                out[part] = np.column_stack([ens * neuron, ens * (1 - neuron), 1 - ens])
            else:
                out[part] = self.models[0].predict_proba(X)  # classes 0, 1, 2 = column order
        return out

    def predict_smoothed(self, cells: Cells, rows):
        return smooth(self.predict(cells, rows), cells.samples[rows], cells.xy[rows], self.variant.smooth_um)


# ---------------------------------------------------------------- thresholds

def inner_folds(sample_ids, patients: dict, max_folds: int = 5):
    """Held-out groups of training samples: by patient if there are at least three, else by sample."""
    by_patient = {}
    for s in sample_ids:
        by_patient.setdefault(patients[s], []).append(s)
    groups = list(by_patient.values())
    if len(groups) < 3:
        logger.warning(f"Only {len(groups)} training patient(s): thresholds are chosen across ROIs of the same "
                       "patient(s), so they may not hold for a new patient")
        return [[s] for s in sample_ids]
    folds = [[] for _ in range(min(max_folds, len(groups)))]
    for i, g in enumerate(sorted(groups, key=len, reverse=True)):
        folds[i % len(folds)] += g
    return folds


def _out_of_fold(cells, sample_ids, patients, variant, names, seed):
    """Probabilities for every training cell from a model that did not see its patient (or sample)."""
    rows = cells.rows_of(sample_ids)
    proba = np.empty((len(rows), 3))
    for fold in inner_folds(sample_ids, patients):
        held = np.isin(cells.samples[rows], fold)
        model = NicheModel(variant, names, seed).fit(cells, rows[~held])
        proba[held] = model.predict_smoothed(cells, rows[held])
    return rows, proba


def _neuron_calls(score, threshold, samples, xy, variant):
    called = score >= threshold
    kept, groups = keep_groups(called, samples, xy, variant.min_cluster, variant.link_um)
    return kept, groups


def choose_thresholds(proba, y, samples, xy, variant: Variant) -> dict:
    """Neuron cut-off within the cap on neuron-free samples; glia cut-off with the best F1 on the rest."""
    from sklearn.metrics import precision_recall_curve
    free = [s for s, r in _per_sample(samples) if not (y[r] == NEURON).any()]
    if free:
        use = np.isin(samples, free)
    else:
        logger.warning("No neuron-free training sample: the cap is applied to non-neuron cells of all samples")
        use = y != NEURON
    score, where, pos = proba[use, NEURON], samples[use], xy[use]
    sizes = {s: len(r) for s, r in _per_sample(where)}

    def within(t):
        kept, groups = _neuron_calls(score, t, where, pos, variant)
        rates_ok = all(kept[r].sum() <= variant.cap * sizes[s] for s, r in _per_sample(where))
        return rates_ok and (variant.max_false_groups is None or max(groups.values()) <= variant.max_false_groups)

    # A higher cut-off never adds a call, so the lowest one within the cap is found by bisection. The group
    # count is not strictly monotone (a group can split in two), so then the result is safe but maybe not lowest.
    options = np.r_[0.0, np.nextafter(np.unique(score), np.inf)]
    low, high = 0, len(options) - 1  # the last option calls nothing
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if within(options[middle]) else (middle + 1, high)
    neuron = float(options[low])

    rest = ~_neuron_calls(proba[:, NEURON], neuron, samples, xy, variant)[0]
    precision, recall, cuts = precision_recall_curve(y[rest] == GLIA, proba[rest, GLIA])
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"neuron": neuron, "glia": float(cuts[f1[:-1].argmax()]), "free_training_samples": free}


def call_labels(proba, samples, xy, variant: Variant, thresholds=None):
    """Class called for each cell."""
    if thresholds is None:
        return proba.argmax(axis=1)
    neuron, _ = _neuron_calls(proba[:, NEURON], thresholds["neuron"], samples, xy, variant)
    return np.where(neuron, NEURON, np.where(proba[:, GLIA] >= thresholds["glia"], GLIA, OTHER))


# ---------------------------------------------------------------- run

def _save_split(folder, cells, rows, proba, called, classes, model, thresholds, settings, inputs, targets_dir):
    import joblib
    from gutdecoder.utils.inference_dump import save_inference_dump
    from gutdecoder.utils.provenance import write_manifest

    folder.mkdir(parents=True)
    names = np.asarray(classes, dtype=object)
    metrics = classification_metrics(names[cells.y[rows]], names[called], proba, classes)
    ids = list(dict.fromkeys(cells.samples[rows]))
    save_inference_dump(folder / "inference_dump.pkl", {
        "preds_all": proba, "pred_labels": names[called].tolist(), "classes": list(classes),
        "targets_all": (cells.y[rows][:, None] == np.arange(3)).astype(np.int8), "test_sample_ids": ids,
        "test_sample_barcodes": [cells.barcodes[rows[cells.samples[rows] == s]].tolist() for s in ids]}, targets_dir)
    _write_json(folder / "results.json", metrics)
    _write_json(folder / "summary.json", metrics)
    _write_json(folder / "thresholds.json", thresholds)
    _write_json(folder / "config.json", settings)
    write_manifest(folder / "benchmark_manifest.json", settings, inputs)
    joblib.dump({**settings, "model": model, "thresholds": thresholds, "classes": list(classes),
                 "task": "hierarchical_classification"}, folder / "model.pkl")
    return metrics


def run_hierarchical(dataset_dirs, results_dir, embed_dir, encoder, variants: dict, *, neuron, glia,
                     other_label="Other", label_col="cell_type", patch_um=112.0, metadata_csv=None, patients=None,
                     seed=1, report_cap=0.001):
    """Compare variants on the saved splits of the first dataset. Returns (run folder, comparison table).

    ``patch_um`` is the patch width of the first dataset. Patients come from ``patients`` (sample -> patient) or
    ``metadata_csv``. ``report_cap`` is the cap of ``oracle_recall_at_cap``, the same for all variants.
    """
    dataset_dirs = [Path(d).resolve() for d in dataset_dirs]
    names = [d.name for d in dataset_dirs]
    variants = {k: v if isinstance(v, Variant) else Variant(**(v or {})) for k, v in variants.items()}
    for k, v in variants.items():
        if set(v.datasets or []) - set(names):
            raise ValueError(f"Variant {k}: unknown datasets {sorted(set(v.datasets) - set(names))}; have {names}")

    split_dir = dataset_dirs[0] / "splits"
    n_splits = len(list(split_dir.glob("train_*.csv")))
    if not n_splits:
        raise FileNotFoundError(f"No train_<i>.csv in {split_dir}")
    splits = [tuple(pd.read_csv(split_dir / f"{k}_{i}.csv")["sample_id"].astype(str).tolist()
                    for k in ("train", "test")) for i in range(n_splits)]
    ids = sorted({s for pair in splits for part in pair for s in part})
    if patients is None:
        from gutdecoder.utils.prepare_eval_data import _load_patient_map, _resolve_patient_ids
        resolved, unresolved = _resolve_patient_ids(ids, *_load_patient_map(metadata_csv))
        if unresolved:
            raise ValueError(f"No patient for {unresolved}; thresholds need patients to be kept apart")
        patients = dict(zip(ids, resolved))
    for i, (train, test) in enumerate(splits):
        shared = {patients[s] for s in train} & {patients[s] for s in test}
        if shared:
            raise ValueError(f"split {i}: patient(s) {sorted(shared)} in both training and test")

    cells = load_cells(ids, dataset_dirs, embed_dir, encoder, neuron=neuron, glia=glia, label_col=label_col, patch_um=patch_um)
    logger.info(f"{len(cells.y)} cells: {np.bincount(cells.y, minlength=3).tolist()} neuron / glia / other")
    run_dir = Path(results_dir).resolve() / f"run_{datetime.now():%y-%m-%d-%H-%M-%S}"
    out = run_dir / names[0]
    out.mkdir(parents=True)
    classes, perfs, comparison, tables = [neuron, glia, other_label], [], [], []
    for name, v in variants.items():
        used, results = v.datasets or names[:1], []
        for i, (train, test) in enumerate(splits):
            logger.info(f"{name}, split {i}: testing on {sorted({patients[s] for s in test})}")
            thresholds = None
            if v.threshold == "capped":
                rows, proba = _out_of_fold(cells, train, patients, v, used, seed)
                thresholds = choose_thresholds(proba, cells.y[rows], cells.samples[rows], cells.xy[rows], v)
            model = NicheModel(v, used, seed).fit(cells, cells.rows_of(train))
            rows = cells.rows_of(test)
            proba = model.predict_smoothed(cells, rows)
            samples, xy = cells.samples[rows], cells.xy[rows]
            called = call_labels(proba, samples, xy, v, thresholds)
            settings = {"task": "classification", "label_col": label_col, "keep_classes": [neuron, glia],
                        "other_label": other_label, "encoder": encoder, "method": "logistic", "variant": name,
                        "options": asdict(v), "seed": seed, "dataset_dir": str(dataset_dirs[0]), "datasets": used,
                        "embedding_dir": str(embed_dir), "patch_um": patch_um}
            results.append(_save_split(out / name / f"split{i}", cells, rows, proba, called, classes, model, thresholds,
                                       settings, [split_dir / f"train_{i}.csv", split_dir / f"test_{i}.csv"], out / "_targets"))
            label = np.asarray(classes, dtype=object)
            preds = pd.DataFrame({"sample_id": samples, "label": label[cells.y[rows]], "pred": label[called],
                                  **{f"prob_{c}": proba[:, j] for j, c in enumerate(classes)}})
            # Groups are counted the same way for every variant.
            _, groups = keep_groups(called == NEURON, samples, xy, 5, 30.0)
            table = sample_table(preds, neuron)
            table["called_groups"] = table["sample_id"].map(groups)
            tables.append(table.assign(variant=name, split=i, patient=table["sample_id"].map(patients)))
            comparison.append({"variant": name, "split": i, **summarise(preds, neuron, report_cap),
                               "groups_in_free": int(table.loc[table["free"], "called_groups"].sum()),
                               "glia_average_precision": summarise(preds, glia, report_cap)["average_precision"],
                               "macro_f1": results[-1]["macro_f1"]})
            logger.info(json.dumps(comparison[-1]))
        merged = _merge_splits(results)
        _write_json(out / name / "results_kfold.json", merged)
        perfs.append({"encoder_name": name, **{f"{m}_{k}": merged[f"{m}_{k}"] for m in METRICS for k in ("mean", "std")}})
        # Rewritten after each variant, so an interrupted run keeps what is finished.
        comparison_table = pd.DataFrame(comparison)
        comparison_table.to_csv(out / "comparison.csv", index=False)
        pd.concat(tables).to_csv(out / "samples.csv", index=False)
        _write_json(out / "enc_results.json", {"results": perfs})
        _write_json(run_dir / "dataset_results.json", {
            "results": [{"dataset_name": names[0], "results": perfs}],
            "average": {p["encoder_name"]: p["macro_f1_mean"] for p in perfs}})
    return run_dir, comparison_table


def main(argv=None):
    from gutdecoder.utils.workflow_config import load_config
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML with the arguments of run_hierarchical")
    cfg = load_config(parser.parse_args(argv).config)
    run_dir, table = run_hierarchical(**cfg)
    print(table.round(4).to_string(index=False))
    logger.info(f"Done: {run_dir}")


if __name__ == "__main__":
    main()
