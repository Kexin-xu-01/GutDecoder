"""Gene-set scores on prepared patch datasets, and binarising them into a class label.

A prepared dataset (``patches/``, ``adata/``, ``splits/{train,test}_<i>.csv``) is scored per patch as
the mean log1p(CP10k) of a gene set, using library size over all genes and only the patches in each
sample's patch file. ``write_binary_dataset`` turns a threshold on that score, and ``binarise_vars``
a threshold on raw vars (e.g. per-patch niche cell counts), into a label-only dataset (linked
patches, copied splits, obs-only h5ads) that
``gutdecoder.bench.cell_classification.classify_cell_types`` can train on.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from loguru import logger


def dataset_samples(dataset_dir) -> pd.DataFrame:
    """One row per sample (sample_id, patches_path, expr_path) from the dataset's split CSVs."""
    split_dir = Path(dataset_dir) / "splits"
    files = sorted(split_dir.glob("train_*.csv")) + sorted(split_dir.glob("test_*.csv"))
    if not files:
        raise FileNotFoundError(f"No train_<i>.csv / test_<i>.csv in {split_dir}; is the dataset prepared?")
    rows = pd.concat([pd.read_csv(p) for p in files]).drop_duplicates("sample_id")
    return rows.sort_values("sample_id").reset_index(drop=True)


def patch_barcodes(patch_path) -> list[str]:
    """Barcodes stored in a HEST patch h5 (``barcode`` or ``barcodes``)."""
    import h5py

    with h5py.File(patch_path, "r") as f:
        key = "barcode" if "barcode" in f else "barcodes"
        return [b.decode() if isinstance(b, bytes) else str(b) for b in np.asarray(f[key]).ravel()]


def score_sample(expr_path, genes, barcodes=None) -> pd.DataFrame:
    """Per-patch mean log1p(CP10k) of ``genes`` plus each gene's value and ``total_counts``.

    ``barcodes`` restricts scoring to those observations (e.g. the patches actually saved).
    Genes missing from the panel are skipped with a warning.
    """
    import anndata as ad

    adata = ad.read_h5ad(expr_path)
    adata.obs_names = adata.obs_names.astype(str)
    if barcodes is not None:
        codes = pd.Index(barcodes)
        missing = codes.difference(adata.obs_names)
        if len(missing):
            logger.warning(f"{Path(expr_path).name}: {len(missing)} barcodes not in adata; skipped")
        adata = adata[codes.intersection(adata.obs_names, sort=False)]
    present = [g for g in genes if g in adata.var_names]
    absent = sorted(set(genes) - set(present))
    if absent:
        logger.warning(f"{Path(expr_path).name}: genes absent from panel: {absent}")
    if not present:
        raise ValueError(f"{expr_path}: none of the genes are in the panel")
    lib = np.asarray(adata.X.sum(axis=1)).ravel()
    G = adata[:, present].X
    G = G.toarray() if sp.issparse(G) else np.asarray(G)
    norm = np.log1p(G / np.maximum(lib, 1)[:, None] * 1e4)
    df = pd.DataFrame(norm, index=adata.obs_names, columns=present)
    df.insert(0, "score", norm.mean(axis=1))
    df.insert(1, "total_counts", lib)
    return df


def score_patches(dataset_dir, genes, groups: dict | pd.Series | None = None) -> pd.DataFrame:
    """Score every sample's saved patches; ``groups`` maps sample_id -> group (e.g. zone)."""
    dataset_dir = Path(dataset_dir)
    groups = pd.Series(groups if groups is not None else {}, dtype=object)
    parts = []
    for r in dataset_samples(dataset_dir).itertuples(index=False):
        df = score_sample(dataset_dir / r.expr_path, genes, patch_barcodes(dataset_dir / r.patches_path))
        df.insert(0, "group", groups.get(r.sample_id, "unknown"))
        df.insert(0, "sample_id", r.sample_id)
        parts.append(df)
        logger.info(f"{r.sample_id}: {len(df)} patches, group={df['group'].iloc[0]}")
    return pd.concat(parts)


def otsu_threshold(x, bins: int = 256) -> float:
    """Otsu's two-class threshold on a 1-D array."""
    hist, edges = np.histogram(np.asarray(x, dtype=float), bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    c = np.cumsum(hist * mids)
    m0 = c / np.maximum(w0, 1)
    m1 = (c[-1] - c) / np.maximum(w1, 1)
    return float(mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def suggest_cutoffs(scores: pd.DataFrame, reference_group: str | None = None,
                    quantiles=(0.95, 0.99)) -> dict:
    """Otsu on all scores, plus upper quantiles of ``reference_group`` (a group expected negative)."""
    cutoffs = {"otsu": otsu_threshold(scores["score"])}
    ref = scores.loc[scores["group"] == reference_group, "score"] if reference_group else []
    if len(ref):
        cutoffs |= {f"{reference_group}_p{round(q * 100)}": float(ref.quantile(q)) for q in quantiles}
    elif reference_group:
        logger.warning(f"reference_group {reference_group!r} has no patches")
    return cutoffs


def write_label_dataset(dataset_dir, out_dir, obs_by_sample: dict) -> None:
    """Write a label-only copy of a prepared dataset for ``classify_cell_types``.

    Patches are symlinked and splits copied; ``adata/<sample>.h5ad`` holds only ``obs_by_sample[sample]``
    (index = patch barcodes). Refuses to touch an existing ``out_dir``.
    """
    import anndata as ad

    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; remove it to rebuild")
    (out_dir / "patches").mkdir(parents=True)
    (out_dir / "adata").mkdir()
    shutil.copytree(dataset_dir / "splits", out_dir / "splits")
    for r in dataset_samples(dataset_dir).itertuples(index=False):
        (out_dir / r.patches_path).symlink_to((dataset_dir / r.patches_path).resolve())
        obs = obs_by_sample[r.sample_id].copy()
        obs.index = obs.index.astype(str)
        ad.AnnData(X=np.zeros((len(obs), 0), np.float32), obs=obs).write_h5ad(out_dir / r.expr_path)


def write_binary_dataset(dataset_dir, out_dir, scores: pd.DataFrame, name: str, threshold: float) -> pd.DataFrame:
    """Label-only dataset from a score: score > threshold -> ``name``, else ``no_<name>``.

    obs holds <name>_score, <name>_bin and group. Returns the group x label counts.
    """
    labels = np.where(scores["score"] > threshold, name, f"no_{name}")
    obs = pd.DataFrame({f"{name}_score": scores["score"].to_numpy(), f"{name}_bin": labels,
                        "group": scores["group"].astype(str).to_numpy()}, index=scores.index)
    write_label_dataset(dataset_dir, out_dir,
                        {sid: obs[(scores["sample_id"] == sid).to_numpy()] for sid in scores["sample_id"].unique()})
    counts = pd.crosstab(scores["group"], labels)
    logger.info(f"Binary dataset {out_dir} (threshold {threshold}):\n{counts}")
    return counts


def binarise_vars(dataset_dir, out_dir, labels: dict, threshold: float = 0,
                  positive: str = "yes", negative: str = "no") -> pd.DataFrame:
    """Label-only dataset with one binary label per var: X[:, var] > threshold -> positive, else negative.

    ``labels`` maps output label name -> var name (e.g. a niche count column). obs holds
    <label> and <label>_value per label. Writes label_counts.csv (sample x label x value counts)
    to ``out_dir`` and returns it.
    """
    import anndata as ad

    dataset_dir = Path(dataset_dir)
    obs_by_sample, rows = {}, []
    for r in dataset_samples(dataset_dir).itertuples(index=False):
        adata = ad.read_h5ad(dataset_dir / r.expr_path)
        missing = [v for v in labels.values() if v not in adata.var_names]
        if missing:
            raise KeyError(f"{r.expr_path}: vars not found: {missing}")
        obs = pd.DataFrame(index=adata.obs_names.astype(str))
        for name, var in labels.items():
            x = adata[:, var].X
            x = np.asarray(x.toarray() if sp.issparse(x) else x).ravel()
            obs[name] = np.where(x > threshold, positive, negative)
            obs[f"{name}_value"] = x
            rows += [{"sample_id": r.sample_id, "label": name, "value": v, "n": int((obs[name] == v).sum())}
                     for v in (positive, negative)]
        obs_by_sample[r.sample_id] = obs
    write_label_dataset(dataset_dir, out_dir, obs_by_sample)
    counts = pd.DataFrame(rows).pivot_table(index="sample_id", columns=["label", "value"], values="n")
    counts.to_csv(Path(out_dir) / "label_counts.csv")
    logger.info(f"Binary-label dataset {out_dir} ({threshold=}):\n{counts}")
    return counts


def binarise_gene_score(dataset_dir, score_dir, genes, name: str, threshold: float | None = None,
                        out_dataset_dir=None, groups=None, reference_group: str | None = None) -> dict:
    """Score, summarise, plot and (if ``threshold`` is set) write the binary dataset.

    ``score_dir/scores.csv`` is reused when present (delete it after changing ``genes``).
    Writes summary_by_group.csv, summary_by_sample.csv, suggested_cutoffs.csv and plots to ``score_dir``.
    """
    from gutdecoder.vis.gene_score import plot_gene_score

    score_dir = Path(score_dir)
    score_dir.mkdir(parents=True, exist_ok=True)
    scores_csv = score_dir / "scores.csv"
    if scores_csv.exists():
        logger.info(f"Reusing {scores_csv}")
        scores = pd.read_csv(scores_csv, index_col=0)
        scores.index = scores.index.astype(str)
    else:
        scores = score_patches(dataset_dir, genes, groups)
        scores.to_csv(scores_csv)

    cutoffs = suggest_cutoffs(scores, reference_group)
    pd.Series(cutoffs, name="score").to_csv(score_dir / "suggested_cutoffs.csv")
    by_group = scores.groupby("group")["score"].describe(percentiles=[.5, .9, .95, .99])
    by_group.to_csv(score_dir / "summary_by_group.csv")
    scores.groupby(["sample_id", "group"])["score"].describe().to_csv(score_dir / "summary_by_sample.csv")
    logger.info(f"Score by group:\n{by_group}\nSuggested cut-offs: {cutoffs}")
    plot_gene_score(scores, genes, score_dir, cutoffs=cutoffs, threshold=threshold)

    result = {"scores_csv": str(scores_csv), "cutoffs": cutoffs}
    if threshold is None:
        logger.info("threshold is None -> no binary dataset written")
        return result
    if out_dataset_dir is None:
        raise ValueError("out_dataset_dir is required when threshold is set")
    result["counts"] = write_binary_dataset(dataset_dir, out_dataset_dir, scores, name, float(threshold))
    return result
