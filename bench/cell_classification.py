"""Cell-type classification from cell-centred H&E patches.

Each patch in ``patches/<sample>.h5`` is one cell; its class is ``obs[label_col]`` (default
``cell_type``) of ``adata/<sample>.h5ad`` for the same barcode. The dataset layout, split CSVs and
patch embeddings are the ones used by the expression benchmark (``bench/cell_centered.py``),
so embeddings computed for regression are reused here and vice versa.

Per split, a classifier is fitted on the training samples' embeddings and evaluated on the
held-out samples:

    <results_dir>/split<i>/config.json
    <results_dir>/split<i>/model.pkl          {"pipeline", "classes", "label_col", ...}
    <results_dir>/split<i>/results.json       accuracy, balanced accuracy, macro/weighted F1,
                                              macro AUROC, per-class metrics, confusion matrix
    <results_dir>/split<i>/predictions.csv    sample_id, barcode, label, pred, prob_<class>...
    <results_dir>/results_kfold.json          mean/std over splits

Cells without a label (NaN) are skipped. Classes with fewer than ``min_cells_per_class``
training cells are dropped from that split; test cells of classes the model does not know are
excluded from the metrics and counted in ``n_test_unknown_class``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

__all__ = ["read_patch_labels", "classify_cell_types", "classification_metrics"]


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


def _load_split(frame, dataset_dir, embedding_dir, label_col):
    from hest.bench.utils.file_utils import read_assets_from_h5

    X, y, sample_ids, barcodes = [], [], [], []
    for row in frame.itertuples(index=False):
        assets, _ = read_assets_from_h5(str(embedding_dir / f"{row.sample_id}.h5"))
        codes = _decode(assets["barcodes"])
        labels = read_patch_labels(dataset_dir / row.expr_path, codes, label_col)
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


def classify_cell_types(dataset_dir, results_dir, *, label_col: str = "cell_type",
                        encoder: str = "resnet50", weights_root="eval/fm_v1", embed_dir=None,
                        method: str = "logistic", class_weight: str | None = "balanced",
                        min_cells_per_class: int = 10, max_train_per_class: int | None = None,
                        dimreduce: str | None = None, latent_dim: int = 256, seed: int = 1,
                        batch_size: int = 256, num_workers: int = 0, overwrite: bool = False,
                        device=None, custom_encoder=None) -> dict:
    """Train and evaluate a patch-embedding cell-type classifier on every saved split.

    ``dataset_dir`` holds ``patches/``, ``adata/`` and ``splits/train_<i>.csv``/``test_<i>.csv``
    (from ``prepare_cell_centered_dataset``, ``create_cell_splits`` or
    ``create_benchmark_data_multislide``). Embeddings are cached under
    ``<embed_dir>/<dataset name>/<encoder>/`` (default ``<dataset_dir>/ST_data_emb``), the same
    location ``train_cell_centered`` uses, so name the dataset folder after its patch
    configuration. ``class_weight='balanced'`` reweights rare cell
    types; ``max_train_per_class`` subsamples abundant ones.
    """
    import joblib
    import torch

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

    config = {"label_col": label_col, "encoder": model_name, "method": method,
              "class_weight": class_weight, "min_cells_per_class": min_cells_per_class,
              "max_train_per_class": max_train_per_class, "dimreduce": dimreduce,
              "latent_dim": latent_dim, "seed": seed, "dataset_dir": str(dataset_dir),
              "embedding_dir": str(embedding_dir)}
    split_results = []
    for i, (train_df, test_df) in enumerate(splits):
        save_dir = results_dir / f"split{i}"
        save_dir.mkdir(parents=True, exist_ok=True)
        X_train, y_train, _, _ = _load_split(train_df, dataset_dir, embedding_dir, label_col)
        X_test, y_test, test_ids, test_barcodes = _load_split(test_df, dataset_dir, embedding_dir, label_col)

        classes, counts = np.unique(y_train, return_counts=True)
        dropped = sorted(classes[counts < min_cells_per_class].tolist())
        classes = classes[counts >= min_cells_per_class]
        if len(classes) < 2:
            raise ValueError(f"split {i}: fewer than two classes with >= {min_cells_per_class} training cells")
        train_keep = np.isin(y_train, classes)
        X_train, y_train = X_train[train_keep], y_train[train_keep]
        idx = _subsample_per_class(y_train, max_train_per_class, np.random.default_rng(seed))
        X_train, y_train = X_train[idx], y_train[idx]
        known = np.isin(y_test, classes)
        if not known.any():
            raise ValueError(f"split {i}: no labelled test cells of a trained class")

        pipeline = _make_classifier(method, seed, class_weight, dimreduce, latent_dim)
        logger.info(f"split {i}: fitting {method} on {len(y_train)} cells, {len(classes)} classes")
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

        predictions = pd.DataFrame({"sample_id": np.asarray(test_ids, dtype=object)[known],
                                    "barcode": np.asarray(test_barcodes, dtype=object)[known],
                                    "label": y_test[known], "pred": pred})
        for j, c in enumerate(model_classes):
            predictions[f"prob_{c}"] = proba[:, j]
        predictions.to_csv(save_dir / "predictions.csv", index=False)
        (save_dir / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (save_dir / "config.json").write_text(json.dumps(
            {**config, "train_split": str(split_dir / f"train_{i}.csv"),
             "test_split": str(split_dir / f"test_{i}.csv")}, indent=2) + "\n")
        joblib.dump({"pipeline": pipeline, "classes": model_classes, "label_col": label_col,
                     "encoder": model_name, "task": "cell_type_classification"}, save_dir / "model.pkl")
        logger.info(f"split {i}: accuracy={metrics['accuracy']:.3f} "
                    f"balanced_accuracy={metrics['balanced_accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f}")
        split_results.append(metrics)

    summary = _merge_splits(split_results)
    summary["config"] = config
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results_kfold.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _merge_splits(results: list[dict]) -> dict:
    out = {}
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_auroc"):
        values = [r[key] for r in results if r.get(key) is not None]
        out[key] = {"mean": float(np.mean(values)) if values else None,
                    "std": float(np.std(values)) if values else None, "per_split": values}
    per_class = {}
    for r in results:
        for c in r["per_class"]:
            if c["support"]:
                per_class.setdefault(c["name"], []).append(c["f1"])
    out["per_class_f1"] = sorted(({"name": k, "mean": float(np.mean(v)), "std": float(np.std(v)),
                                   "n_splits": len(v)} for k, v in per_class.items()),
                                 key=lambda d: d["mean"], reverse=True)
    labels = sorted({c for r in results for c in r["confusion_matrix"]["labels"]})
    total = pd.DataFrame(0, index=labels, columns=labels)
    for r in results:
        cm = r["confusion_matrix"]
        total = total.add(pd.DataFrame(cm["matrix"], index=cm["labels"], columns=cm["labels"]), fill_value=0)
    out["confusion_matrix"] = {"labels": labels, "matrix": total.astype(int).values.tolist()}
    out["n_test"] = int(sum(r["n_test"] for r in results))
    return out
