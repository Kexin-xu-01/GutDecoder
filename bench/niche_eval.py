"""Evaluate niche predictions where false calls on niche-free tissue matter most.

For Hirschsprung disease a neuron call on aganglionic tissue is the worst error, and macro F1 hides it.
A sample is "free" of the target class if none of its patches has that label; this comes from the labels,
not from ROI names. Main numbers:

    recall, precision         at the labels the model actually called
    worst_free_rate           highest share of patches called target in any free sample
    average_precision         ranking quality, no threshold
    oracle_recall_at_cap      recall at the lowest threshold that keeps every free *test* sample within the
                              cap. It uses test labels: compare models with it, never report it as performance.

Report an existing classification run, e.g. the current baselines:

    python -m gutdecoder.bench.niche_eval <run>/<dataset>/<encoder> --target "Neural niche (neuron-containing)"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["cap_threshold", "sample_table", "summarise", "label_coverage", "load_run"]


def cap_threshold(scores, samples, cap: float) -> float:
    """Lowest t such that, in every sample, at most a share ``cap`` of scores is >= t.

    Pass only patches that should not be called, usually those of free samples.
    """
    scores, samples = np.asarray(scores, dtype=float), np.asarray(samples)
    if not 0 <= cap < 1:
        raise ValueError("cap must be in [0, 1)")
    if not len(scores):
        raise ValueError("No scores to set a threshold from")
    threshold = 0.0
    for s in np.unique(samples):
        ranked = np.sort(scores[samples == s])[::-1]
        allowed = int(np.floor(cap * len(ranked)))
        # Just above the first score that must not be called; also right when scores are tied.
        threshold = max(threshold, float(np.nextafter(ranked[allowed], np.inf)))
    return threshold


def _ratio(a, b):
    return float(a) / float(b) if b else float("nan")


def _average_precision(truth, score):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(truth, score)) if 0 < truth.sum() < len(truth) else float("nan")


def sample_table(preds: pd.DataFrame, target: str) -> pd.DataFrame:
    """One row per sample; ``false_<class>`` counts false target calls by their true class."""
    others = sorted(set(preds["label"]) - {target})
    rows = []
    for sample, d in preds.groupby("sample_id", sort=True):
        truth, called = d["label"].eq(target).to_numpy(), d["pred"].eq(target).to_numpy()
        found = int((truth & called).sum())
        rows.append({"sample_id": sample, "patches": len(d), "positive": int(truth.sum()),
                     "called": int(called.sum()), "found": found, "free": not truth.any(),
                     "recall": _ratio(found, truth.sum()), "precision": _ratio(found, called.sum()),
                     "average_precision": _average_precision(truth, d[f"prob_{target}"].to_numpy()),
                     "false_rate": _ratio((called & ~truth).sum(), (~truth).sum()),
                     **{f"false_{c}": int((called & d["label"].eq(c).to_numpy()).sum()) for c in others}})
    return pd.DataFrame(rows)


def summarise(preds: pd.DataFrame, target: str, cap: float = 0.001) -> dict:
    """Pooled metrics of a set of predictions (one split, or one held-out patient)."""
    table = sample_table(preds, target)
    truth, score = preds["label"].eq(target).to_numpy(), preds[f"prob_{target}"].to_numpy()
    free = table[table["free"]]
    out = {"patches": len(preds), "positive": int(truth.sum()), "called": int(table["called"].sum()),
           "recall": _ratio(table["found"].sum(), truth.sum()),
           "precision": _ratio(table["found"].sum(), table["called"].sum()),
           "average_precision": _average_precision(truth, score),
           "free_samples": len(free),
           "false_in_free": int(free["called"].sum()),
           "worst_free_rate": float(free["false_rate"].max()) if len(free) else float("nan"),
           "oracle_recall_at_cap": float("nan")}
    if len(free) and truth.any():
        in_free = preds["sample_id"].isin(free["sample_id"]).to_numpy()
        t = cap_threshold(score[in_free], preds["sample_id"].to_numpy()[in_free], cap)
        out["oracle_recall_at_cap"] = float((score[truth] >= t).mean())
    return out


def label_coverage(dataset_dir, label_col: str = "cell_type") -> pd.DataFrame:
    """Labelled rows of each adata that have no patch (they are never scored), by label."""
    import anndata as ad
    from gutdecoder.utils.gene_score import dataset_samples, patch_barcodes

    rows = []
    for r in dataset_samples(dataset_dir).itertuples(index=False):
        adata = ad.read_h5ad(Path(dataset_dir) / r.expr_path, backed="r")
        try:
            labels = adata.obs[label_col].astype(object)
            labels.index = labels.index.astype(str)
        finally:
            adata.file.close()
        has_patch = labels.index.isin(patch_barcodes(Path(dataset_dir) / "patches" / f"{r.sample_id}.h5"))
        for value, d in labels.groupby(labels.astype(str)):
            kept = has_patch[labels.index.isin(d.index)]
            rows.append({"sample_id": r.sample_id, "label": value, "labelled": len(d),
                         "without_patch": int((~kept).sum())})
    return pd.DataFrame(rows)


def load_run(encoder_dir) -> pd.DataFrame:
    """Predictions of every split below an encoder folder, with a ``split`` column."""
    from gutdecoder.bench.classification import load_predictions

    dirs = sorted(Path(encoder_dir).glob("split*"), key=lambda p: int(p.name[5:]))
    if not dirs:
        raise FileNotFoundError(f"No split folders in {encoder_dir}")
    return pd.concat([load_predictions(d).assign(split=d.name) for d in dirs], ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("encoder_dirs", nargs="+", type=Path, help="<run>/<dataset>/<encoder> folders")
    parser.add_argument("--target", required=True, help='Class that must not be called on free tissue, e.g. "yes"')
    parser.add_argument("--cap", type=float, default=0.001, help="Allowed share of false calls per free sample")
    parser.add_argument("--dataset-dir", type=Path, help="Also count labelled rows without a patch")
    parser.add_argument("--label-col", default="cell_type")
    parser.add_argument("--out", type=Path, help="Folder for samples.csv and splits.csv")
    args = parser.parse_args(argv)

    samples, splits = [], []
    for folder in args.encoder_dirs:
        preds = load_run(folder)
        name = f"{folder.parent.name}/{folder.name}"
        for split, d in preds.groupby("split", sort=False):
            samples.append(sample_table(d, args.target).assign(model=name, split=split))
            splits.append({"model": name, "split": split, **summarise(d, args.target, args.cap)})
    samples, splits = pd.concat(samples, ignore_index=True), pd.DataFrame(splits)
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_rows", 500):
        print(splits.round(4).to_string(index=False), "\n")
        print(samples.round(4).to_string(index=False))
        if args.dataset_dir:
            print("\n" + label_coverage(args.dataset_dir, args.label_col).to_string(index=False))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        samples.to_csv(args.out / "samples.csv", index=False)
        splits.to_csv(args.out / "splits.csv", index=False)


if __name__ == "__main__":
    main()
