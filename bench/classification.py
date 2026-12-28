"""Classification of H&E patches from their embeddings.

The class of each patch in ``patches/<sample>.h5`` is ``obs[label_col]`` of ``adata/<sample>.h5ad``
for the same barcode: a cell type, a niche, or any other label. The dataset layout, split CSVs and
patch embeddings are the ones of the expression benchmark (``bench/benchmark.py``), so embeddings are
shared with it, and results are laid out like its ``ST_pred_results``:

    <results_dir>/run_<time>/                      (or <exp_code>::<time>)
        dataset_results.csv, dataset_results.json  every dataset x encoder
        <dataset>/enc_results.json                 encoders, best macro F1 first
        <dataset>/_targets/targets_<hash>.npy      true classes, shared by the encoders
        <dataset>/<encoder>/results_kfold.json     mean/std over splits
        <dataset>/<encoder>/split<i>/
            config.json, benchmark_manifest.json   settings, versions and inputs
            model.pkl                              {"pipeline", "classes", "label_col", ...}
            results.json                           accuracy, balanced accuracy, macro/weighted F1,
                                                   macro AUROC, per-class metrics, confusion matrix
            summary.json                           results.json plus training/test counts
            inference_dump.pkl                     preds_all (P(class), patches x classes), classes,
                                                   test_sample_ids, test_sample_barcodes, targets_file

Read predictions as a table with ``load_predictions(split_dir)``.

Patches without a label (NaN) are skipped. Classes with fewer than ``min_cells_per_class`` training
patches are dropped from that split; test patches of classes the model does not know are excluded
from the metrics and counted in ``n_test_unknown_class``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

__all__ = ["benchmark_classification", "classify_patches", "classification_metrics", "load_predictions",
           "read_patch_labels"]

METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "weighted_f1", "macro_auroc")
PRIMARY = METRICS[0]  # ranks the encoders
_COUNTS = ("n_train", "n_test", "n_test_unknown_class", "dropped_rare_classes", "train_class_counts")


def _decode(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.asarray(values).ravel()]


def read_patch_labels(expr_path, barcodes, label_col: str = "cell_type") -> np.ndarray:
    """Label of each patch barcode from ``obs[label_col]`` of an h5ad (object array, NaN if unlabelled)."""
    import anndata as ad

    adata = ad.read_h5ad(expr_path, backed="r")
    try:
        if label_col not in adata.obs.columns:
            raise KeyError(f"{expr_path}: obs has no '{label_col}' column")
        labels = adata.obs[label_col]
        labels = pd.Series(labels.astype(object).where(labels.notna()).to_numpy(),
                           index=pd.Index(_decode(adata.obs_names)))
    finally:
        adata.file.close()
    missing = pd.Index(barcodes).difference(labels.index)
    if len(missing):
        raise ValueError(f"{len(missing)} patch barcodes absent from {expr_path} (first: {list(missing[:3])})")
    return labels.reindex(barcodes).to_numpy(dtype=object)


def _collapse_labels(labels, keep_classes, other_label):
    """Labels outside keep_classes become other_label; missing labels stay missing."""
    if not keep_classes:
        return labels
    keep = set(keep_classes)
    return np.array([v if pd.isna(v) or v in keep else other_label for v in labels], dtype=object)


def _write_json(path, content):
    Path(path).write_text(json.dumps(content, sort_keys=True, indent=4))


def load_predictions(split_dir) -> pd.DataFrame:
    """Test predictions of a split: sample_id, barcode, label, pred and prob_<class> columns.

    Also reads the ``predictions.csv`` of results saved before the ``ST_pred_results`` layout.
    """
    from gutdecoder.utils.inference_dump import load_inference_dump

    split_dir = Path(split_dir)
    if not (split_dir / "inference_dump.pkl").is_file() and (split_dir / "predictions.csv").is_file():
        return pd.read_csv(split_dir / "predictions.csv")
    dump = load_inference_dump(split_dir / "inference_dump.pkl")
    classes = np.asarray(dump["classes"], dtype=object)
    codes = dump["test_sample_barcodes"]
    table = pd.DataFrame({
        "sample_id": np.repeat(np.asarray(dump["test_sample_ids"], dtype=object), [len(c) for c in codes]),
        "barcode": [b for c in codes for b in c],
        "label": classes[dump["targets_all"].argmax(axis=1)],
        # Models with their own thresholds save the labels they called; otherwise the likeliest class.
        "pred": np.asarray(dump["pred_labels"], dtype=object) if "pred_labels" in dump
        else classes[dump["preds_all"].argmax(axis=1)]})
    for j, c in enumerate(classes):
        table[f"prob_{c}"] = dump["preds_all"][:, j]
    return table


def _make_classifier(method: str, seed: int, class_weight, dimreduce, latent_dim):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("scaler", StandardScaler())]
    if dimreduce == "PCA":
        from sklearn.decomposition import PCA
        steps.append(("pca", PCA(n_components=latent_dim, random_state=seed)))
    if method == "logistic":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=seed)
    elif method == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        clf = KNeighborsClassifier(n_neighbors=15, weights="distance")
    elif method == "mlp":
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=200, random_state=seed)
    else:
        raise ValueError(f"Unknown classification method: {method!r} (logistic, knn, mlp)")
    steps.append(("clf", clf))
    return Pipeline(steps)


def classification_metrics(y_true, y_pred, proba, classes) -> dict:
    """Overall, per-class and confusion-matrix metrics; AUROC is one-vs-rest per class."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_recall_fscore_support, roc_auc_score)

    classes = list(classes)
    present = [c for c in classes if np.any(y_true == c)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)
    aurocs = {}
    for i, c in enumerate(classes):
        positive = y_true == c
        if 0 < positive.sum() < len(y_true):
            aurocs[c] = float(roc_auc_score(positive, proba[:, i]))
    per_class = [{"name": c, "precision": float(p), "recall": float(r), "f1": float(f),
                  "support": int(s), "auroc": aurocs.get(c)}
                 for c, p, r, f, s in zip(classes, precision, recall, f1, support)]
    return {
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        # Macro scores average the classes present in the test set.
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
        "macro_auroc": float(np.mean(list(aurocs.values()))) if aurocs else None,
        "per_class": per_class,
        "confusion_matrix": {"labels": classes,
                             "matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist()},
    }


def _ensure_embeddings(rows, dataset_dir, embedding_dir, encoder_name, weights_root, custom_encoder,
                       device, batch_size, num_workers, overwrite):
    """Embed each sample's patches once, reusing the benchmark's extraction code and cache.

    Saved embeddings are checked against the patches first; see ``artifacts.embeddings_are_current``.
    """
    from types import SimpleNamespace

    from gutdecoder.bench.benchmark import _extract_sample_embeddings, get_bench_weights
    from gutdecoder.bench.cpath_model_zoo.inference_models import inf_encoder_factory
    from gutdecoder.utils.artifacts import embeddings_are_current

    embedding_dir.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(batch_size=batch_size, num_workers=num_workers)
    # A custom encoder cannot be identified by name, so cached embeddings may be stale.
    overwrite = overwrite or custom_encoder is not None
    encoder = None
    for sample_id, patches_path in rows:
        embed_path = embedding_dir / f"{sample_id}.h5"
        if not overwrite and embeddings_are_current(embed_path, dataset_dir / patches_path):
            continue
        if encoder is None:
            encoder = custom_encoder if custom_encoder is not None else \
                inf_encoder_factory(encoder_name)(get_bench_weights(str(weights_root), encoder_name))
            encoder.eval()
            encoder.to(device)
        logger.info(f"Embedding {sample_id} with {encoder_name}")
        _extract_sample_embeddings(str(dataset_dir / patches_path), str(embed_path), encoder, args, device)


def _load_split(frame, dataset_dir, embedding_dir, label_col, keep_classes=None, other_label="Other"):
    from hest.bench.utils.file_utils import read_assets_from_h5

    X, y, sample_ids, barcodes = [], [], [], []
    for row in frame.itertuples(index=False):
        assets, _ = read_assets_from_h5(str(embedding_dir / f"{row.sample_id}.h5"))
        codes = _decode(assets["barcodes"])
        labels = _collapse_labels(read_patch_labels(dataset_dir / row.expr_path, codes, label_col),
                                  keep_classes, other_label)
        keep = pd.notna(labels)
        X.append(np.asarray(assets["embeddings"], dtype=np.float32)[keep])
        y.append(labels[keep].astype(str))
        sample_ids += [row.sample_id] * int(keep.sum())
        barcodes += list(np.asarray(codes, dtype=object)[keep])
    if not X:
        return np.zeros((0, 0), np.float32), np.array([], dtype=str), [], []
    return np.concatenate(X), np.concatenate(y), sample_ids, barcodes


def _subsample_per_class(y, max_per_class, rng):
    if max_per_class is None:
        return np.arange(len(y))
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        keep.append(idx if len(idx) <= max_per_class else rng.choice(idx, max_per_class, replace=False))
    return np.sort(np.concatenate(keep))


def classify_patches(dataset_dir, results_dir, *, label_col: str = "cell_type",
                     encoder: str = "resnet50", weights_root="eval/fm_v1", embed_dir=None,
                     method: str = "logistic", class_weight: str | None = "balanced",
                     min_cells_per_class: int = 10, max_train_per_class: int | None = None,
                     dimreduce: str | None = None, latent_dim: int = 256, seed: int = 1,
                     batch_size: int = 256, num_workers: int = 0, overwrite: bool = False,
                     device=None, custom_encoder=None, keep_classes=None, other_label: str = "Other",
                     targets_dir=None) -> dict:
    """Train and evaluate a patch-embedding classifier for one encoder on every saved split.

    Writes ``split<i>/`` and ``results_kfold.json`` straight into ``results_dir``; use
    ``benchmark_classification`` to compare encoders in one run folder.

    ``dataset_dir`` holds ``patches/``, ``adata/`` and ``splits/train_<i>.csv``/``test_<i>.csv``
    (from ``prepare_cell_centered_dataset``, ``create_cell_splits`` or
    ``create_benchmark_data_multislide``). Embeddings are cached under
    ``<embed_dir>/<dataset name>/<encoder>/`` (default ``<dataset_dir>/ST_data_emb``), the same
    location ``train_cell_centered`` uses, so name the dataset folder after its patch
    configuration. ``class_weight='balanced'`` reweights rare classes;
    ``max_train_per_class`` subsamples abundant ones. With ``keep_classes``, all other labels
    become ``other_label``. ``targets_dir``: folder for the true classes, shared by encoders; if None
    they are saved inside inference_dump.pkl.
    """
    import joblib
    import torch

    from gutdecoder.utils.inference_dump import save_inference_dump
    from gutdecoder.utils.provenance import write_manifest

    dataset_dir, results_dir = Path(dataset_dir).resolve(), Path(results_dir).resolve()
    split_dir = dataset_dir / "splits"
    n_splits = len(list(split_dir.glob("train_*.csv")))
    if n_splits < 1 or any(not (split_dir / f"{k}_{i}.csv").is_file()
                           for i in range(n_splits) for k in ("train", "test")):
        raise ValueError(f"Expected paired, consecutively numbered train/test CSVs in {split_dir}")
    model_name = "custom_encoder" if custom_encoder is not None else encoder
    embed_root = Path(embed_dir).resolve() if embed_dir else dataset_dir / "ST_data_emb"
    embedding_dir = embed_root / dataset_dir.name / model_name
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    splits = [(pd.read_csv(split_dir / f"train_{i}.csv"), pd.read_csv(split_dir / f"test_{i}.csv"))
              for i in range(n_splits)]
    all_rows = pd.concat([f for pair in splits for f in pair]).drop_duplicates("sample_id")
    _ensure_embeddings(
        all_rows[["sample_id", "patches_path"]].itertuples(index=False, name=None),
        dataset_dir, embedding_dir, model_name, weights_root, custom_encoder,
        device, batch_size, num_workers, overwrite)

    config = {"task": "classification", "label_col": label_col, "keep_classes": keep_classes,
              "other_label": other_label if keep_classes else None, "encoder": model_name, "method": method,
              "class_weight": class_weight, "min_cells_per_class": min_cells_per_class,
              "max_train_per_class": max_train_per_class, "dimreduce": dimreduce,
              "latent_dim": latent_dim, "seed": seed, "dataset_dir": str(dataset_dir),
              "embedding_dir": str(embedding_dir)}
    split_results = []
    for i, (train_df, test_df) in enumerate(splits):
        save_dir = results_dir / f"split{i}"
        save_dir.mkdir(parents=True, exist_ok=True)
        X_train, y_train, _, _ = _load_split(train_df, dataset_dir, embedding_dir, label_col, keep_classes, other_label)
        X_test, y_test, test_ids, test_barcodes = _load_split(
            test_df, dataset_dir, embedding_dir, label_col, keep_classes, other_label)

        classes, counts = np.unique(y_train, return_counts=True)
        dropped = sorted(classes[counts < min_cells_per_class].tolist())
        classes = classes[counts >= min_cells_per_class]
        if len(classes) < 2:
            raise ValueError(f"split {i}: fewer than two classes with >= {min_cells_per_class} training patches")
        train_keep = np.isin(y_train, classes)
        X_train, y_train = X_train[train_keep], y_train[train_keep]
        idx = _subsample_per_class(y_train, max_train_per_class, np.random.default_rng(seed))
        X_train, y_train = X_train[idx], y_train[idx]
        known = np.isin(y_test, classes)
        if not known.any():
            raise ValueError(f"split {i}: no labelled test patches of a trained class")

        pipeline = _make_classifier(method, seed, class_weight, dimreduce, latent_dim)
        logger.info(f"split {i}: fitting {method} on {len(y_train)} patches, {len(classes)} classes")
        if method == "mlp":
            # MLPClassifier's early stopping fails on string labels, so it is trained on positions
            # in the sorted class list; the bundle's "classes" maps predictions back to names.
            model_classes, codes = np.unique(y_train, return_inverse=True)
            model_classes = model_classes.tolist()
            pipeline.fit(X_train, codes)
        else:
            pipeline.fit(X_train, y_train)
            model_classes = list(pipeline.classes_)
        proba = pipeline.predict_proba(X_test[known])
        pred = np.asarray(model_classes, dtype=object)[proba.argmax(axis=1)]
        metrics = classification_metrics(y_test[known], pred, proba, model_classes)
        metrics.update({"n_train": int(len(y_train)), "n_test_unknown_class": int((~known).sum()),
                        "dropped_rare_classes": dropped,
                        "train_class_counts": {c: int(n) for c, n in zip(*np.unique(y_train, return_counts=True))}})

        ids, codes = np.asarray(test_ids, dtype=object)[known], np.asarray(test_barcodes, dtype=object)[known]
        sample_ids = list(dict.fromkeys(ids))  # rows are grouped by sample
        save_inference_dump(save_dir / "inference_dump.pkl", {
            "preds_all": proba,
            "targets_all": (y_test[known][:, None] == np.asarray(model_classes, dtype=object)).astype(np.int8),
            "classes": [str(c) for c in model_classes],
            "test_sample_ids": sample_ids,
            "test_sample_barcodes": [codes[ids == s].tolist() for s in sample_ids]}, targets_dir)
        _write_json(save_dir / "results.json", {k: v for k, v in metrics.items() if k not in _COUNTS})
        _write_json(save_dir / "summary.json", metrics)
        inputs = [split_dir / f"train_{i}.csv", split_dir / f"test_{i}.csv"]
        split_config = {**config, "train_split": str(inputs[0]), "test_split": str(inputs[1])}
        _write_json(save_dir / "config.json", split_config)
        write_manifest(save_dir / "benchmark_manifest.json", split_config, inputs)
        joblib.dump({"pipeline": pipeline, "classes": model_classes, "label_col": label_col,
                     "encoder": model_name, "task": "classification"}, save_dir / "model.pkl")
        logger.info(f"split {i}: accuracy={metrics['accuracy']:.3f} "
                    f"balanced_accuracy={metrics['balanced_accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f}")
        split_results.append(metrics)

    summary = _merge_splits(split_results)
    _write_json(results_dir / "results_kfold.json", summary)
    return summary


def _merge_splits(results: list[dict]) -> dict:
    """Mean/std over splits, named as in the expression benchmark (mean_per_split is the macro F1)."""
    out = {}
    for key in METRICS:
        values = [r[key] for r in results if r.get(key) is not None]
        out[f"{key}_mean"] = float(np.mean(values)) if values else None
        out[f"{key}_std"] = float(np.std(values)) if values else None
        out[f"{key}_per_split"] = [r.get(key) for r in results]
    out["mean_per_split"] = out[f"{PRIMARY}_per_split"]
    per_class = {}
    for r in results:
        for c in r["per_class"]:
            if c["support"]:
                per_class.setdefault(c["name"], []).append(c["f1"])
    out["f1_scores"] = sorted(({"name": k, "f1_scores": v, "mean": float(np.mean(v)), "std": float(np.std(v))}
                               for k, v in per_class.items()), key=lambda d: d["mean"], reverse=True)
    labels = sorted({c for r in results for c in r["confusion_matrix"]["labels"]})
    total = pd.DataFrame(0, index=labels, columns=labels)
    for r in results:
        cm = r["confusion_matrix"]
        total = total.add(pd.DataFrame(cm["matrix"], index=cm["labels"], columns=cm["labels"]), fill_value=0)
    out["confusion_matrix"] = {"labels": labels, "matrix": total.astype(int).values.tolist()}
    out["n_test"] = int(sum(r["n_test"] for r in results))
    return out


def _score(value):
    return float("-inf") if value is None else value


def benchmark_classification(dataset_dirs, results_dir, encoders, *, exp_code: str | None = None, **kwargs):
    """Classify every dataset with every encoder into one new run folder (layout: module docstring).

    ``kwargs`` go to ``classify_patches``. An encoder that fails is logged and left out of the summary
    files; the others still run. Returns (run folder, results per dataset, encoders that failed).
    """
    from datetime import datetime

    from gutdecoder.utils.inference_dump import TARGETS_DIRNAME

    dataset_dirs = [dataset_dirs] if isinstance(dataset_dirs, (str, os.PathLike)) else list(dataset_dirs)
    encoders = [encoders] if isinstance(encoders, str) else list(encoders)
    now = datetime.now().strftime("%y-%m-%d-%H-%M-%S")
    run_dir = Path(results_dir).resolve() / (f"run_{now}" if exp_code is None else f"{exp_code}::{now}")
    run_dir.mkdir(parents=True)  # a new folder each time, so earlier runs are never overwritten
    logger.info(f"Results: {run_dir}")

    dataset_perfs, failed = [], []
    for dataset_dir in map(Path, dataset_dirs):
        perfs = []
        for encoder in encoders:
            logger.info(f"Classification task: {dataset_dir.name}, encoder: {encoder}")
            try:
                summary = classify_patches(dataset_dir, run_dir / dataset_dir.name / encoder, encoder=encoder,
                                           targets_dir=run_dir / dataset_dir.name / TARGETS_DIRNAME, **kwargs)
            except Exception as exc:
                logger.exception(f"{dataset_dir.name}, {encoder} failed: {type(exc).__name__}: {exc}")
                failed.append((dataset_dir.name, encoder))
                continue
            perfs.append({"encoder_name": encoder,
                          **{f"{m}_{k}": summary[f"{m}_{k}"] for m in METRICS for k in ("mean", "std")}})
        perfs.sort(key=lambda p: _score(p[f"{PRIMARY}_mean"]), reverse=True)
        (run_dir / dataset_dir.name).mkdir(exist_ok=True)
        _write_json(run_dir / dataset_dir.name / "enc_results.json", {"results": perfs})
        dataset_perfs.append({"dataset_name": dataset_dir.name, "results": perfs})

    # One row per dataset and metric; the expression benchmark has one metric, so one row per dataset.
    pd.DataFrame([{"dataset": d["dataset_name"], "metric": m,
                   **{f"{p['encoder_name']}_{k}": p[f"{m}_{k}"] for p in d["results"] for k in ("mean", "std")}}
                  for d in dataset_perfs for m in METRICS]).to_csv(run_dir / "dataset_results.csv")
    scores = {}
    for d in dataset_perfs:
        for p in d["results"]:
            scores.setdefault(p["encoder_name"], []).append(p[f"{PRIMARY}_mean"])
    _write_json(run_dir / "dataset_results.json",
                {"results": dataset_perfs, "average": {k: float(np.mean(v)) for k, v in scores.items()}})
    return run_dir, dataset_perfs, failed
