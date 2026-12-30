"""Neuron / glia / other classification from saved embeddings, with options that can be compared one by one.

Works on embeddings saved by ``bench/classification.py`` (no GPU). Each *variant* is a set of options:

    two_stage          null: one three-class model
                       "multiply": P(neuron) = P(ENS) x P(neuron | ENS)
                       "gate": cells predicted ENS get P(neuron | ENS), all others are Other
    unit               "cell": every cell is called on its own
                       "patch": cells predicted ENS are linked into patches (within ``link_um``); each patch of at least
                       ``min_cluster`` cells gets its mean probability and one call. For labels given to whole patches
    gate_um            with "gate" or "patch": judge the region, i.e. the mean P(ENS) of cells within this distance
    datasets           names of patch sizes to concatenate per cell (default: the first)
    pca                PCA components, or null
    pca_per_scale      a separate PCA with ``pca`` components for each patch size, instead of one for all
    smooth_um          average probabilities over cells within this distance
    min_cluster        drop neuron calls in groups of fewer cells (linked within ``link_um``)
    threshold          "f1": neuron cut-off with the best F1; "capped": the one that finds most neuron cells while at
                       most a share ``cap`` of all non-neuron cells is called; "argmax": likeliest class.
                       With unit "patch", F1 counts ganglia instead of cells

Cut-offs come from inner cross-validation on the training samples. Whether a sample (ROI) contains neurons at all
is the question at test time, so it is used neither for training nor for a cut-off, only to report results.
Test samples are never used to fit a model or choose a cut-off. Choosing between variants by their test
results is still optimistic; confirm the chosen one on new patients.

    python -m gutdecoder.bench.hierarchical --config config.yaml

Output has the layout of a classification run, with variants in place of encoders, so
``vis.classification`` and ``load_predictions`` read it. Also written: ``comparison.csv``, ``samples.csv``,
``pcs.csv`` (if there are several patch sizes) and, per split, ``thresholds.json``. For every variant the tables also
count ganglia: true ones that were found, and called ones that are true (see ``ganglion_scores``).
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

__all__ = ["Variant", "Cells", "load_cells", "NicheModel", "combine", "choose_thresholds", "call_labels",
           "inner_folds", "smooth", "link_groups", "keep_groups", "ganglion_scores", "compare_pcs", "run_hierarchical"]

NEURON, GLIA, OTHER = 0, 1, 2  # columns of every probability matrix
GANGLION = (5, 30.0)  # at least 5 neuron cells linked within 30 um; used to count ganglia, the same for every variant


@dataclass
class Variant:
    two_stage: str | None = None
    unit: str = "cell"
    gate_um: float = 0.0
    datasets: list | None = None
    pca: int | None = None
    pca_per_scale: bool = False
    smooth_um: float = 0.0
    min_cluster: int = 1
    link_um: float = 30.0
    threshold: str = "f1"
    cap: float = 0.001
    max_train_per_class: int | None = 10000

    def __post_init__(self):
        if self.two_stage not in (None, "multiply", "gate"):
            raise ValueError(f"two_stage must be null, 'multiply' or 'gate', got {self.two_stage!r}")
        if self.threshold not in ("f1", "capped", "argmax"):
            raise ValueError(f"threshold must be 'f1', 'capped' or 'argmax', got {self.threshold!r}")
        if self.two_stage == "gate" and self.threshold == "argmax":
            raise ValueError("two_stage 'gate' needs a chosen cut-off: use threshold 'f1' or 'capped'")
        if self.unit not in ("cell", "patch"):
            raise ValueError(f"unit must be 'cell' or 'patch', got {self.unit!r}")
        if self.unit == "patch" and (not self.two_stage or self.threshold != "f1"):
            raise ValueError("unit 'patch' needs two_stage 'gate' or 'multiply', and threshold 'f1'")
        if self.gate_um and not self.gated:
            raise ValueError("gate_um only applies to two_stage 'gate' or unit 'patch'")
        if self.pca_per_scale and not self.pca:
            raise ValueError("pca_per_scale needs pca, the components per patch size")
        if not 0 <= self.cap < 1:
            raise ValueError("cap must be in [0, 1)")

    @property
    def gated(self):
        """Whether cells are first called ENS or not, with a cut-off of its own."""
        return self.two_stage == "gate" or self.unit == "patch"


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


def neighbours(xy, radius_um):
    """Sparse cells x cells matrix, 1 for cells within ``radius_um`` of each other and for the cell itself."""
    from scipy import sparse
    i, j = _links(xy, radius_um).T
    n, me = len(xy), np.arange(len(xy))
    return sparse.csr_matrix((np.ones(2 * len(i) + n), (np.r_[i, j, me], np.r_[j, i, me])), shape=(n, n))


def smooth(proba, samples, xy, radius_um):
    """Mean probability over the cells within ``radius_um`` in the same sample, itself included."""
    if not radius_um:
        return proba
    out = np.empty_like(proba)
    for _, rows in _per_sample(samples):
        near = neighbours(xy[rows], radius_um)
        out[rows] = near @ proba[rows] / np.asarray(near.sum(axis=1))
    return out


def link_groups(member, samples, xy, min_cells, link_um):
    """Group number of each cell, -1 if in none: members within ``link_um`` are linked, small groups are left out."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    out, n = np.full(len(member), -1), 0
    for _, rows in _per_sample(samples):
        rows = rows[member[rows]]
        if not len(rows):
            continue
        i, j = _links(xy[rows], link_um).T
        _, group = connected_components(sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(rows),) * 2),
                                        directed=False)
        big = np.flatnonzero(np.bincount(group) >= min_cells)
        number = np.full(group.max() + 1, -1)
        number[big] = np.arange(n, n + len(big))
        out[rows], n = number[group], n + len(big)
    return out


def keep_groups(called, samples, xy, min_cells, link_um):
    """Calls that belong to a group of at least ``min_cells`` linked calls, and the groups per sample."""
    group = link_groups(called, samples, xy, min_cells, link_um)
    return group >= 0, {s: len(np.unique(group[rows][group[rows] >= 0])) for s, rows in _per_sample(samples)}


def ganglion_scores(called, truth, overlap=0.25) -> dict:
    """Compare called with true ganglia, given the group number of each cell in both (-1 = none).

    A true ganglion is found if at least a share ``overlap`` of its cells is called; a called one is true if at
    least that share of its cells lies in true ganglia.
    """
    def matched(group, other):
        inside = group >= 0
        size = np.bincount(group[inside])
        shared = np.bincount(group[inside], weights=other[inside] >= 0)
        return int((size > 0).sum()), int((shared[size > 0] >= overlap * size[size > 0]).sum())
    (n, found), (n_called, right) = matched(truth, called), matched(called, truth)
    return {"ganglia": n, "ganglia_found": found, "called_ganglia": n_called, "called_ganglia_true": right}


# ---------------------------------------------------------------- model

class NicheModel:
    """One three-class model, or ENS vs other followed by neuron vs glia trained on ENS cells only."""

    def __init__(self, variant: Variant, names, seed: int = 1):
        self.variant, self.names, self.seed = variant, list(names), seed

    def _classifier(self, widths):
        v = self.variant
        if not v.pca_per_scale:
            return _make_classifier("logistic", self.seed, "balanced", "PCA" if v.pca else None, v.pca)
        from sklearn.compose import ColumnTransformer
        from sklearn.decomposition import PCA
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        ends = np.cumsum(widths)
        blocks = [(name, Pipeline([("scaler", StandardScaler()), ("pca", PCA(v.pca, random_state=self.seed))]),
                   slice(int(end - width), int(end))) for name, width, end in zip(self.names, widths, ends)]
        clf = _make_classifier("logistic", self.seed, "balanced", None, None).named_steps["clf"]
        return Pipeline([("pca", ColumnTransformer(blocks)), ("clf", clf)])

    def fit(self, cells: Cells, rows):
        rows = np.asarray(rows)
        missing = {NEURON, GLIA, OTHER} - set(np.unique(cells.y[rows]).tolist())
        if missing:
            raise ValueError(f"Training samples {sorted(set(cells.samples[rows]))} lack class(es) "
                             f"{[('neuron', 'glia', 'other')[m] for m in sorted(missing)]}")
        rows = rows[_subsample_per_class(cells.y[rows], self.variant.max_train_per_class,
                                         np.random.default_rng(self.seed))]
        X, y = cells.take(rows, self.names), cells.y[rows]
        widths = [cells.features[n].shape[1] for n in self.names]
        if self.variant.two_stage:
            ens = y != OTHER
            self.models = [self._classifier(widths).fit(X, ens.astype(int)),
                           self._classifier(widths).fit(X[ens], (y[ens] == NEURON).astype(int))]
        else:
            self.models = [self._classifier(widths).fit(X, y)]
        return self

    def predict(self, cells: Cells, rows, chunk=50000):
        """P(neuron), P(glia), P(other) per cell; with two stages P(ENS), P(neuron | ENS). See ``combine``."""
        rows = np.asarray(rows)
        out = np.empty((len(rows), 2 if self.variant.two_stage else 3))
        for start in range(0, len(rows), chunk):
            part = slice(start, start + chunk)
            X = cells.take(rows[part], self.names)
            if self.variant.two_stage:
                out[part] = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])
            else:
                out[part] = self.models[0].predict_proba(X)  # classes 0, 1, 2 = column order
        return out


def _ens_score(raw, samples, xy, variant):
    return smooth(raw[:, :1], samples, xy, max(variant.gate_um, variant.smooth_um))[:, 0]


def _ens_patches(raw, samples, xy, variant, gate):
    return link_groups(_ens_score(raw, samples, xy, variant) >= gate, samples, xy, variant.min_cluster, variant.link_um)


def combine(raw, samples, xy, variant: Variant, gate=None):
    """P(neuron), P(glia), P(other) from the output of ``NicheModel.predict``, smoothed as the variant asks.

    With "gate", neuron vs glia is only judged, and only averaged, among cells whose P(ENS) reaches ``gate``.
    With unit "patch", such cells are linked and every cell gets the mean of its patch.
    """
    if not variant.two_stage:
        return smooth(raw, samples, xy, variant.smooth_um)
    ens, neuron = raw.T
    if variant.unit == "patch":
        group = _ens_patches(raw, samples, xy, variant, gate)
        if variant.two_stage == "gate":
            ens = np.ones(len(raw))
        out, inside = np.tile([0.0, 0.0, 1.0], (len(raw), 1)), group >= 0
        size = np.bincount(group[inside])
        for column, p in enumerate((ens * neuron, ens * (1 - neuron), 1 - ens)):
            out[inside, column] = (np.bincount(group[inside], weights=p[inside]) / size)[group[inside]]
        return out
    if variant.two_stage == "multiply":
        return smooth(np.column_stack([ens * neuron, ens * (1 - neuron), 1 - ens]), samples, xy, variant.smooth_um)
    inside = _ens_score(raw, samples, xy, variant) >= gate
    neuron = smooth(raw[inside, 1:], samples[inside], xy[inside], variant.smooth_um)[:, 0]
    out = np.zeros((len(raw), 3))
    out[~inside, OTHER] = 1
    out[inside, NEURON], out[inside, GLIA] = neuron, 1 - neuron
    return out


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
    """Raw model output for every training cell from a model that did not see its patient (or sample)."""
    rows = cells.rows_of(sample_ids)
    raw = np.empty((len(rows), 2 if variant.two_stage else 3))
    for fold in inner_folds(sample_ids, patients):
        held = np.isin(cells.samples[rows], fold)
        raw[held] = NicheModel(variant, names, seed).fit(cells, rows[~held]).predict(cells, rows[held])
    return rows, raw


def _neuron_calls(score, threshold, samples, xy, variant):
    called = score >= threshold
    # With unit "patch", whole patches are called and small ones are gone already.
    return called if variant.min_cluster <= 1 or variant.unit == "patch" else keep_groups(called, samples, xy, variant.min_cluster, variant.link_um)[0]


def _best_f1(truth, score):
    from sklearn.metrics import precision_recall_curve
    precision, recall, cuts = precision_recall_curve(truth, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cuts[f1[:-1].argmax()])


def _neuron_cut(score, truth, samples, xy, variant, n_options=200):
    """Cut-off by the variant's rule, over all cells together: no sample is treated differently from another."""
    ranked = np.sort(score)[::-1]
    # Cut-offs that call from 1 cell up to 10 times the true number, in steps of a few percent.
    ranks = np.unique(np.geomspace(1, min(len(ranked), 10 * truth.sum()), n_options).astype(int)) - 1
    nothing = float(np.nextafter(ranked[0], np.inf))
    best, cut = 0.0, nothing
    for t in np.unique(ranked[ranks]):
        if t <= 0:
            continue
        called = _neuron_calls(score, t, samples, xy, variant)
        hits = int((called & truth).sum())
        if variant.threshold == "f1":
            value = 2 * hits / (called.sum() + truth.sum())
        else:
            value = hits if (called & ~truth).sum() <= variant.cap * (~truth).sum() else 0
        if value > best:
            best, cut = value, float(t)
    if cut == nothing:
        logger.warning("No neuron cut-off meets the rule on the training samples: nothing will be called neuron")
    return cut


def _ganglion_cut(score, group, truth):
    """Cut-off on the patch score with the best F1 over ganglia: share found and share of called ones that are true.

    It lies halfway to the next lower patch score: the same calls on these samples, with room for a slightly weaker ganglion.
    If all patches are to be called there is no such score, and the cut-off is 0.5 (or the lowest score if that is lower).
    """
    use = (group >= 0) | (truth >= 0)
    score, group, truth = score[use], group[use], truth[use]
    best, cut = 0.0, float(np.nextafter(1.0, 2.0))
    options = np.unique(score[group >= 0])
    for lower, t in zip([None, *options[:-1]], options):
        g = ganglion_scores(np.where(score >= t, group, -1), truth)
        recall, precision = g["ganglia_found"] / max(g["ganglia"], 1), g["called_ganglia_true"] / max(g["called_ganglia"], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        if f1 > 0 and f1 >= best:  # among equals, the strictest
            best, cut = f1, float(min(t, 0.5) if lower is None else (lower + t) / 2)
    if not best:
        logger.warning("No patch cut-off finds a ganglion in the training samples: nothing will be called neuron")
    return cut


def choose_thresholds(raw, y, samples, xy, variant: Variant) -> dict:
    """Cut-offs for ENS (with "gate"), neuron and glia from out-of-fold output of the training samples."""
    gate = _best_f1(y != OTHER, _ens_score(raw, samples, xy, variant)) if variant.gated else None
    proba = combine(raw, samples, xy, variant, gate)
    if variant.unit == "patch":
        neuron = _ganglion_cut(proba[:, NEURON], _ens_patches(raw, samples, xy, variant, gate),
                               link_groups(y == NEURON, samples, xy, *GANGLION))
        return {"gate": gate, "neuron": neuron, "glia": None}
    neuron = _neuron_cut(proba[:, NEURON], y == NEURON, samples, xy, variant)
    glia = None  # with "gate", every other cell inside is glia
    if gate is None:
        rest = ~_neuron_calls(proba[:, NEURON], neuron, samples, xy, variant)
        glia = _best_f1(y[rest] == GLIA, proba[rest, GLIA])
    return {"gate": gate, "neuron": neuron, "glia": glia}


def call_labels(proba, samples, xy, variant: Variant, thresholds=None):
    """Class called for each cell."""
    if thresholds is None:
        return proba.argmax(axis=1)
    neuron = _neuron_calls(proba[:, NEURON], thresholds["neuron"], samples, xy, variant)
    glia = proba[:, OTHER] < 1 if variant.gated else proba[:, GLIA] >= thresholds["glia"]
    return np.where(neuron, NEURON, np.where(glia, GLIA, OTHER))


# ---------------------------------------------------------------- principal components

def _auroc(truth, score):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(truth, score)
    return float(max(a, 1 - a))  # the sign of a component is arbitrary


def compare_pcs(cells: Cells, rows, names, k=50, max_per_class=10000, seed=1) -> pd.DataFrame:
    """The first ``k`` components of each patch size, on a class-balanced sample of ``rows``.

    One row per component: share of variance, how well it alone separates ENS from other and neuron from glia
    (AUROC), and ``shared_<name>``, the share of its variance explained by the first ``k`` of another patch size.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    rows = np.asarray(rows)
    rows = rows[_subsample_per_class(cells.y[rows], max_per_class, np.random.default_rng(seed))]
    y, scores, tables = cells.y[rows], {}, []
    ens = y != OTHER
    for name in names:
        pca = PCA(k, random_state=seed)
        S = pca.fit_transform(StandardScaler().fit_transform(cells.features[name][rows]))
        scores[name] = S / np.linalg.norm(S, axis=0)
        tables.append(pd.DataFrame({"dataset": name, "pc": np.arange(1, k + 1), "variance": pca.explained_variance_ratio_,
                                    "auroc_ens": [_auroc(ens, c) for c in S.T],
                                    "auroc_neuron_vs_glia": [_auroc(y[ens] == NEURON, c) for c in S[ens].T]}))
    for name, table in zip(names, tables):
        for other in names:
            if other != name:  # components of one patch size are uncorrelated, so squared correlations add up
                table[f"shared_{other}"] = ((scores[name].T @ scores[other]) ** 2).sum(axis=1)
    return pd.concat(tables, ignore_index=True)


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
    if len(names) > 1:
        pd.concat([compare_pcs(cells, cells.rows_of(train), names, k=min(50, *(f.shape[1] for f in cells.features.values())),
                               seed=seed).assign(split=i, training_patients=" ".join(sorted({patients[s] for s in train})))
                   for i, (train, _) in enumerate(splits)]).to_csv(out / "pcs.csv", index=False)
    for name, v in variants.items():
        used, results = v.datasets or names[:1], []
        for i, (train, test) in enumerate(splits):
            logger.info(f"{name}, split {i}: testing on {sorted({patients[s] for s in test})}")
            thresholds = None
            if v.threshold != "argmax":
                rows, raw = _out_of_fold(cells, train, patients, v, used, seed)
                thresholds = choose_thresholds(raw, cells.y[rows], cells.samples[rows], cells.xy[rows], v)
            model = NicheModel(v, used, seed).fit(cells, cells.rows_of(train))
            rows = cells.rows_of(test)
            samples, xy = cells.samples[rows], cells.xy[rows]
            proba = combine(model.predict(cells, rows), samples, xy, v, thresholds and thresholds["gate"])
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
            called_group = link_groups(called == NEURON, samples, xy, *GANGLION)
            true_group = link_groups(cells.y[rows] == NEURON, samples, xy, *GANGLION)
            ganglia = {s: ganglion_scores(called_group[r], true_group[r]) for s, r in _per_sample(samples)}
            table = sample_table(preds, neuron)
            table = table.join(pd.DataFrame([ganglia[s] for s in table["sample_id"]], index=table.index))
            tables.append(table.assign(variant=name, split=i, patient=table["sample_id"].map(patients)))
            comparison.append({"variant": name, "split": i, **summarise(preds, neuron, report_cap),
                               "groups_in_free": int(table.loc[table["free"], "called_ganglia"].sum()),
                               **{k: int(table[k].sum()) for k in ("ganglia", "ganglia_found", "called_ganglia", "called_ganglia_true")},
                               # ROI call: ganglionic if it has at least one called group
                               "neuron_rois": int((~table["free"]).sum()),
                               "neuron_rois_called": int((~table["free"] & (table["called_ganglia"] > 0)).sum()),
                               "free_rois_called": int((table["free"] & (table["called_ganglia"] > 0)).sum()),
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
