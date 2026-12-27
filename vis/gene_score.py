"""Plots for per-patch gene-set scores (``gutdecoder.utils.gene_score``)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_gene_score(scores: pd.DataFrame, genes, out_dir, cutoffs: dict | None = None,
                    threshold: float | None = None) -> list[Path]:
    """Score histogram per group, per-sample boxplot coloured by group, and gene x group mean heatmap.

    ``scores`` has columns sample_id, group, score and one column per gene (from ``score_patches``).
    """
    out_dir = Path(out_dir)
    groups = sorted(scores["group"].astype(str).unique())
    colours = dict(zip(groups, plt.get_cmap("tab10").colors))
    sample_group = scores.groupby("sample_id")["group"].first().astype(str)
    paths = []

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(scores["score"].min(), scores["score"].max(), 80)
    for g in groups:
        x = scores.loc[scores["group"].astype(str) == g, "score"]
        ax.hist(x, bins=bins, density=True, histtype="step", lw=1.5, color=colours[g], label=f"{g} (n={len(x)})")
    for (k, v), ls in zip((cutoffs or {}).items(), (":", "--", "-.")):
        ax.axvline(v, color="grey", ls=ls, lw=1, label=f"{k} = {v:.3f}")
    if threshold is not None:
        ax.axvline(threshold, color="k", lw=1.5, label=f"threshold = {threshold}")
    ax.set(xlabel="score (mean log1p CP10k)", ylabel="density", yscale="log")
    ax.legend(fontsize=7)
    paths.append(out_dir / "score_hist_by_group.png")
    fig.tight_layout(); fig.savefig(paths[-1], dpi=200); plt.close(fig)

    order = sample_group.sort_values().index
    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(order)), 4))
    bp = ax.boxplot([scores.loc[scores["sample_id"] == s, "score"] for s in order],
                    patch_artist=True, showfliers=False)
    for box, s in zip(bp["boxes"], order):
        box.set_facecolor(colours[sample_group[s]])
    if threshold is not None:
        ax.axhline(threshold, color="k", lw=1)
    ax.set_xticks(range(1, len(order) + 1), order, rotation=90, fontsize=7)
    ax.set_ylabel("score")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=colours[g]) for g in groups], groups, fontsize=7)
    paths.append(out_dir / "score_box_by_sample.png")
    fig.tight_layout(); fig.savefig(paths[-1], dpi=200); plt.close(fig)

    present = [g for g in genes if g in scores.columns]
    mean = scores.assign(group=scores["group"].astype(str)).groupby("group")[present].mean().reindex(groups)
    fig, ax = plt.subplots(figsize=(0.35 * len(present) + 2, 0.4 * len(groups) + 1.5))
    im = ax.imshow(mean.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(present)), present, rotation=90, fontsize=7)
    ax.set_yticks(range(len(groups)), groups, fontsize=8)
    fig.colorbar(im, ax=ax, label="mean log1p CP10k")
    paths.append(out_dir / "gene_mean_by_group.png")
    fig.tight_layout(); fig.savefig(paths[-1], dpi=200); plt.close(fig)
    return paths
