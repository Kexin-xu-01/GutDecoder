"""
classification.py — plots for classification runs, saved in <run>/plots.

Counterpart of ``generate_all_plots`` (expression runs) for ``bench/classification.py`` runs. A class takes
the place of a gene and its F1 the place of the Pearson correlation:

    model_comparison.png            encoders: macro F1, balanced accuracy, macro AUROC
    class_barplot.png               F1 per class (as gene_barplot)
    per_sample.png                  F1 per test sample (as per_sample), also per_sample_by_<metadata>.png
    f1_vs_<metadata>.png            sample F1 against sample metadata (as pearson_vs_<metadata>)
    pred/<sample>.pdf               on the H&E (as pred/): page 1 all classes, then one page per class of
                                    interest with ground truth, prediction and outcome

and plots specific to classification:

    confusion_matrix.png            per split, % of the true class
    precision_recall.png            per class and split, all encoders
    per_sample_class_f1.png         F1 per sample and class
    per_sample_outcome.png          found / missed / false alarms per sample and class
    class_separation.png            AUROC between pairs of classes within a sample
    spatial_overview.png            all samples on one page
    plots.pdf                       all PNGs

Classes of interest are all classes except the background one (``no``, ``no_<name>`` or ``other_label``);
without a background class, all of them. Plots of one model show the best encoder by macro F1.
"""
from __future__ import annotations

import io
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text
from loguru import logger
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from gutdecoder.config import DATA_ROOT, HEST_METADATA_CSV, XENIUM_DATA_ROOT

from ._helpers import _assemble_color_map, _format_title, _pngs_to_pdf, _safe_filename
from ._per_gene import plot_gene_correlation_barplot

__all__ = ["generate_classification_plots", "load_classification_run"]

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OUTCOME = {"found": ("#257de0", "Found (true positive)"), "missed": ("#f47230", "Missed (false negative)"),
           "false_alarm": ("#00b894", "False alarm (false positive)")}
WRONG, LIGHT = "#ec4647", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])
PROB = LinearSegmentedColormap.from_list("prob", ["#cce3fd", "#338ced", "#0e3d7e"])
METADATA_X = ("n_obs_in_tissue", "mean_total_counts_in_tissue", "mean_n_genes_by_counts_in_tissue")
GROUP_BY = ("disease_l0", "disease_l1", "location_l1", "location_l2", "run", "tissue_type")
IMAGE_TEMPLATE = XENIUM_DATA_ROOT + "/Xenium{run}/slide{slide}/ROI{roi}/downscaled_fullres.jpeg"


# ---------------------------------------------------------------- loading

def _split_dirs(encoder_dir):
    return sorted(Path(encoder_dir).glob("split*"), key=lambda p: int(p.name[5:]))


def load_classification_run(run_dir, dataset: str | None = None):
    """Dataset name, encoder table (best macro F1 first) and settings of a classification run."""
    run_dir = Path(run_dir)
    results = json.loads((run_dir / "dataset_results.json").read_text())["results"]
    entry = next((d for d in results if dataset in (None, d["dataset_name"])), None)
    if entry is None or not entry["results"]:
        raise ValueError(f"{run_dir}: no encoder results for dataset {dataset!r}")
    encoders = pd.DataFrame(entry["results"])
    if "macro_f1_mean" not in encoders:
        raise ValueError(f"{run_dir} is not a classification run")
    encoders = encoders.sort_values("macro_f1_mean", ascending=False, ignore_index=True)
    first = _split_dirs(run_dir / entry["dataset_name"] / encoders["encoder_name"][0])[0]
    return entry["dataset_name"], encoders, json.loads((first / "config.json").read_text())


def _load_encoder(encoder_dir, label_col):
    from gutdecoder.bench.classification import load_predictions
    d = pd.concat([load_predictions(d).assign(split=d.name) for d in _split_dirs(encoder_dir)], ignore_index=True)
    d = d.rename(columns={c: f"prob_{_readable(c[5:], label_col)}" for c in d.columns if c.startswith("prob_")})
    for c in ("label", "pred"):
        d[c] = d[c].map({v: _readable(v, label_col) for v in d[c].unique()})
    return d


def _readable(name, label_col):
    """``yes``/``no`` say nothing outside their column: show <label_col> and no_<label_col>."""
    return {"yes": label_col, "no": f"no_{label_col}"}.get(name, name)


def _is_background(name, other_label):
    return name == other_label or name.lower() == "no" or name.startswith("no_")


def _f1(true, pred, c):
    """F1 of class c, NaN if it is absent from the true labels."""
    t, p = (true == c).to_numpy(), (pred == c).to_numpy()
    return 2 * (t & p).sum() / (t.sum() + p.sum()) if t.any() else np.nan


def _sample_key(s):
    import re
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def _short(names):
    """Drop the prefix all samples share, up to the last non-letter (XeniumPR11S1ROI10 -> S1ROI10)."""
    import os
    import re
    prefix = re.match(r"(.*?\d+)(?=S\d+ROI)", os.path.commonprefix(names) + "0ROI") if len(names) > 1 else None
    return {n: n[len(prefix.group(1)):] if prefix and n.startswith(prefix.group(1)) else n for n in names}


# ---------------------------------------------------------------- summary plots

def _clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plot_model_comparison(encoders, dataset):
    metrics = [("macro_f1", "Macro F1"), ("balanced_accuracy", "Balanced accuracy"), ("macro_auroc", "Macro AUROC")]
    fig, axes = plt.subplots(1, 3, figsize=(max(9, 1.1 * len(encoders) * 3), 4.5), layout="constrained")
    x = np.arange(len(encoders))
    for ax, (key, label) in zip(axes, metrics):
        mean, std = encoders[f"{key}_mean"].astype(float), encoders[f"{key}_std"].astype(float)
        ax.errorbar(x, mean, yerr=std, fmt="o", capsize=5, markersize=8, color=SERIES[0])
        for i, m in enumerate(mean):
            ax.annotate(f"{m:.2f}", (i, m), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9, color=MUTED)
        ax.set_xticks(x, encoders["encoder_name"], rotation=45, ha="right")
        ax.set_xlim(-0.5, len(x) - 0.2)
        ax.set_ylabel(f"{label} (mean ± std over splits)")
        _clean(ax)
    fig.suptitle(f"Dataset: {dataset}", fontsize=12)
    return fig


def plot_confusion_matrices(preds, classes, dataset, encoder):
    splits, n = sorted(preds["split"].unique(), key=_sample_key), len(classes)
    side = max(3.8, 0.75 * n + 1.8)
    fig, axes = plt.subplots(1, len(splits), figsize=(side * len(splits) + 1.5, side), layout="constrained", squeeze=False)
    for k, (ax, sp) in enumerate(zip(axes[0], splits)):
        d = preds[preds["split"] == sp]
        cm = pd.crosstab(d["label"], d["pred"]).reindex(index=classes, columns=classes, fill_value=0).to_numpy()
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(pct, cmap=BLUES, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                text = f"{pct[i, j]:.0%}" + (f"\n{cm[i, j]:,}" if n <= 4 else "") if cm[i].sum() else "–"
                ax.text(j, i, text, ha="center", va="center", fontsize=9, color="white" if pct[i, j] > 0.6 else INK)
        ax.set_xticks(range(n), classes, rotation=40, ha="right")
        ax.set_yticks(range(n), classes if k == 0 else [])
        ax.set_xlabel("predicted")
        ax.set_title(f"{sp}: {d['sample_id'].nunique()} test samples", fontsize=10, loc="left")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0, 0].set_ylabel("true (each row adds up to 100%)")
    fig.suptitle(_format_title("Confusion matrix", dataset, encoder), fontsize=11)
    return fig


def plot_precision_recall(all_preds, focus, dataset):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    splits = sorted(next(iter(all_preds.values()))["split"].unique(), key=_sample_key)
    # One row per class, or for many classes one block of rows per split.
    per_class = len(focus) <= 3
    cols = len(splits) if per_class else min(5, len(focus))
    block = int(np.ceil(len(focus) / cols))
    rows = len(focus) if per_class else block * len(splits)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), layout="constrained", squeeze=False)
    used = set()
    for i, c in enumerate(focus):
        for j, sp in enumerate(splits):
            ax = axes[i, j] if per_class else axes[j * block + i // cols, i % cols]
            used.add(ax)
            for k, (enc, d) in enumerate(all_preds.items()):
                d = d[d["split"] == sp]
                truth = (d["label"] == c).to_numpy()
                if k == 0:
                    chance = truth.mean()
                if not truth.any() or f"prob_{c}" not in d:
                    continue
                score = d[f"prob_{c}"].to_numpy()
                prec, rec, _ = precision_recall_curve(truth, score)
                # Thin along recall: a rare class has nearly all its points at almost the same recall.
                keep = np.unique(np.r_[0, np.searchsorted(-rec, -np.linspace(1, 0, 1000)).clip(max=len(rec) - 1), len(rec) - 1])
                ax.plot(rec[keep], prec[keep], color=SERIES[k % len(SERIES)], lw=2,
                        label=f"{enc} (AP {average_precision_score(truth, score):.2f})")
            ax.axhline(chance, color=MUTED, lw=1, ls=":", label=f"chance ({chance:.3f})")
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="recall", ylabel="precision")
            ax.set_title(f"{c}\n{sp}", fontsize=9, loc="left")
            ax.legend(fontsize=7, frameon=False)
            _clean(ax, "both")
    for ax in set(axes.ravel()) - used:
        ax.set_visible(False)
    fig.suptitle(f"Precision-recall | Data: {dataset}", fontsize=11)
    return fig


def sample_scores(preds, classes, focus):
    """Per sample and class: patches, F1, found / missed / false alarms."""
    rows = []
    for s, d in preds.groupby("sample_id", sort=False):
        for c in classes:
            t, p = d["label"] == c, d["pred"] == c
            rows.append({"test_sample": s, "class": c, "of_interest": c in focus, "patches": len(d),
                         "positive": int(t.sum()), "f1": _f1(d["label"], d["pred"], c), "found": int((t & p).sum()),
                         "missed": int((t & ~p).sum()), "false_alarm": int((~t & p).sum())})
    return pd.DataFrame(rows)


def _class_colors(focus):
    if len(focus) <= 3:
        return dict(zip(focus, SERIES))
    if len(focus) > 10:
        return _assemble_color_map(focus)
    tab10 = list(plt.get_cmap("tab10").colors)
    tab10[7] = (0, 0, 0)  # its grey disappears on the H&E and looks like "correct"
    return dict(zip(focus, tab10))


def plot_f1_by_sample(scores, focus, dataset, encoder, group_by=None):
    """Bar = mean F1 of the classes of interest present in the sample, dots = the classes."""
    d = scores[scores["of_interest"]]
    mean = d.groupby("test_sample")["f1"].mean()
    if group_by:
        groups = d.drop_duplicates("test_sample").set_index("test_sample")[group_by].astype(object)
        groups = groups.where(groups.notna(), "unknown").astype(str)
        order_g = mean.groupby(groups).mean().sort_values(ascending=False).index.tolist()
        order = [s for g in order_g for s in mean[groups == g].sort_values(ascending=False, na_position="last").index]
        colors = dict(zip(order_g, SERIES)) if len(order_g) <= len(SERIES) else _assemble_color_map(order_g)
    else:
        order = mean.sort_values(ascending=False, na_position="last").index.tolist()
    short = _short(order)
    fig, ax = plt.subplots(figsize=(max(9, 0.6 * len(order) + 3), 5), layout="constrained")
    bar = [colors[groups[s]] for s in order] if group_by else SERIES[0]
    ax.bar(range(len(order)), mean[order].fillna(0), width=0.65, color=bar, alpha=0.75 if len(focus) > 1 else 1)
    if len(focus) > 1:
        for i, s in enumerate(order):
            y = d.loc[d["test_sample"] == s, "f1"].dropna()
            ax.scatter(np.linspace(i - 0.18, i + 0.18, len(y)) if len(y) > 1 else [i] * len(y), y, s=20, color=INK, ec="white", lw=0.6, zorder=3)
    for i, s in enumerate(order):
        if np.isnan(mean[s]):
            ax.text(i, 0.01, "absent", rotation=90, ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(order)), [short[s] for s in order], rotation=60, ha="right")
    ax.set_ylim(0, 1)
    what = f"F1 of {focus[0]}" if len(focus) == 1 else "Mean F1 of the classes present (dots: classes)"
    ax.set(xlabel=f"Test sample (grouped by {group_by})" if group_by else "Test sample", ylabel=what)
    if group_by:
        ax.legend(handles=[Rectangle((0, 0), 1, 1, color=colors[g]) for g in order_g], labels=order_g, title=group_by,
                  bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.set_title(_format_title("Per-sample F1", dataset, encoder), fontsize=11)
    _clean(ax)
    return fig


def plot_sample_class_f1(scores, focus, dataset, encoder):
    order = sorted(scores["test_sample"].unique(), key=_sample_key)
    f1 = scores.pivot(index="class", columns="test_sample", values="f1").reindex(index=focus, columns=order)
    n = scores.pivot(index="class", columns="test_sample", values="positive").reindex(index=focus, columns=order)
    short = _short(order)
    fig, ax = plt.subplots(figsize=(0.85 * len(order) + 4, 0.55 * len(focus) + 2.2), layout="constrained")
    im = ax.imshow(np.ma.masked_invalid(f1.to_numpy(float)), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i, c in enumerate(focus):
        for j, s in enumerate(order):
            v = f1.loc[c, s]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}\nn={n.loc[c, s]:,}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(order)), [short[s] for s in order], rotation=45, ha="right")
    ax.set_yticks(range(len(focus)), focus)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, label="F1", shrink=0.8)
    ax.set_title(_format_title("F1 per sample and class (– = class absent)", dataset, encoder), fontsize=10, loc="left")
    return fig


def plot_sample_outcome(scores, focus, dataset, encoder):
    order = sorted(scores["test_sample"].unique(), key=_sample_key)
    short, cols = _short(order), min(3, len(focus))
    rows = int(np.ceil(len(focus) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols + 1, (0.32 * len(order) + 1.3) * rows + 0.5),
                             layout="constrained", squeeze=False)
    for ax, c in zip(axes.ravel(), focus):
        d = scores[scores["class"] == c].set_index("test_sample").loc[order]
        left = np.zeros(len(order))
        for key, (color, label) in OUTCOME.items():
            ax.barh(range(len(order)), d[key], left=left, height=0.65, color=color, ec="white", lw=1, label=label)
            left += d[key].to_numpy()
        for i, (f, p) in enumerate(zip(d["found"], d["positive"])):
            ax.annotate(f"{f:,}/{p:,} found", (left[i], i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(range(len(order)), [short[s] for s in order], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(left.max(), 1) * 1.3)
        ax.set_xlabel("patches")
        ax.set_title(c, fontsize=10, loc="left")
        _clean(ax, "x")
    for ax in axes.ravel()[len(focus):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(_format_title("Outcome per sample", dataset, encoder), fontsize=11)
    return fig


def class_separation(preds, focus):
    """AUROC of class a vs b within each sample: patches truly a or b, ranked by P(a) / (P(a) + P(b))."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for s, d in preds[preds["label"].isin(focus)].groupby("sample_id", sort=False):
        label = d["label"].to_numpy()
        for a, b in combinations(focus, 2):
            m = (label == a) | (label == b)
            na, nb = int((label == a).sum()), int((label == b).sum())
            if na and nb:
                pa, pb = d[f"prob_{a}"].to_numpy()[m], d[f"prob_{b}"].to_numpy()[m]
                total = pa + pb
                ratio = np.divide(pa, total, out=np.full(len(pa), 0.5), where=total > 0)
                rows.append({"test_sample": s, "class_a": a, "class_b": b, "n_a": na, "n_b": nb,
                             "auroc": roc_auc_score(label[m] == a, ratio)})
    return pd.DataFrame(rows, columns=["test_sample", "class_a", "class_b", "n_a", "n_b", "auroc"])


def plot_class_separation(table, focus, dataset, encoder):
    """Two classes: one dot per sample and encoder. More: median over samples for each pair, best encoder."""
    if len(focus) == 2:
        encoders = list(dict.fromkeys(table["encoder"]))
        fig, ax = plt.subplots(figsize=(1.6 * len(encoders) + 3, 5), layout="constrained")
        for i, enc in enumerate(encoders):
            y = np.sort(table.loc[table["encoder"] == enc, "auroc"].to_numpy())
            ax.scatter(i + np.linspace(-0.15, 0.15, len(y)), y, s=40, color=SERIES[i % len(SERIES)], ec="white", lw=0.8, zorder=3)
            ax.plot([i - 0.22, i + 0.22], [np.median(y)] * 2, color=INK, lw=2, zorder=4)
            ax.text(i, 1.015, f"{np.median(y):.2f}", ha="center", fontsize=9, color=MUTED)
        ax.axhline(0.5, color=MUTED, lw=1, ls=":")
        ax.text(-0.45, 0.51, "chance", fontsize=8, color=MUTED)
        ax.set_xticks(range(len(encoders)), encoders)
        ax.set(xlim=(-0.5, len(encoders) - 0.5), ylim=(min(0.4, table["auroc"].min() - 0.05), 1.06), ylabel="AUROC within one sample")
        ax.set_title(f"{focus[0]} vs {focus[1]}\n(dot = sample with both, bar and number = median)", fontsize=10, loc="left")
        _clean(ax)
        return fig
    med = table[table["encoder"] == encoder].groupby(["class_a", "class_b"])["auroc"].median()
    n = len(focus)
    grid = np.full((n, n), np.nan)
    for (a, b), v in med.items():
        grid[focus.index(b), focus.index(a)] = v
    fig, ax = plt.subplots(figsize=(0.75 * n + 3.5, 0.6 * n + 2.5), layout="constrained")
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=BLUES, vmin=0.5, vmax=1)
    for i, j in zip(*np.nonzero(~np.isnan(grid))):
        ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if grid[i, j] > 0.8 else INK)
    ax.set_xticks(range(n), focus, rotation=40, ha="right")
    ax.set_yticks(range(n), focus)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, label="AUROC within a sample, median (0.5 = chance)", shrink=0.8)
    ax.set_title(_format_title("Separation of class pairs", dataset, encoder), fontsize=10, loc="left")
    return fig


def plot_f1_vs_metadata(scores, column, dataset, encoder):
    d = scores[scores["of_interest"]].groupby("test_sample").agg(f1=("f1", "mean"), x=(column, "first"))
    d["x"] = pd.to_numeric(d["x"], errors="coerce")
    d = d.dropna()
    if len(d) < 2:
        return None
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    ax.scatter(d["x"], d["f1"], s=60, color=SERIES[0], ec="white")
    ax.set(xlabel=column, ylabel="Mean F1 of the classes of interest present")
    ax.set_title(_format_title(f"F1 vs {column}", dataset, encoder), fontsize=10)
    _clean(ax, "both")
    texts = [ax.text(d.loc[s, "x"], d.loc[s, "f1"], name, fontsize=8, color=MUTED) for s, name in _short(d.index.tolist()).items()]
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color=LIGHT, lw=0.5))
    return fig


# ---------------------------------------------------------------- maps

def _level0_size(handle, image_path):
    """Width and height of the slide the patches were cut from (level 0)."""
    attrs = handle["coords"].attrs
    if "level0_width" in attrs:
        return float(attrs["level0_width"]), float(attrs["level0_height"])
    import tifffile
    slide = Path(str(handle.attrs.get("image_path", "")))  # not stored by older patch files
    if not slide.is_file() and image_path is not None:
        slide = image_path.with_name("aligned_fullres_HE.tif")  # full-size copy beside the small image
    with tifffile.TiffFile(slide) as tif:
        page = tif.pages[0]
        return float(page.imagewidth), float(page.imagelength)


def load_positions(patch_h5, image_path=None):
    """Patch centres by barcode (level-0 pixels), square side (None for cell-centred patches), image size or None."""
    import h5py
    with h5py.File(patch_h5, "r") as f:
        codes = [b.decode() if isinstance(b, bytes) else str(b) for b in f["barcodes" if "barcodes" in f else "barcode"][:].ravel()]
        if "centers" in f:
            xy, side = f["centers"][:].astype(float), None
        else:
            side = float(f["coords"].attrs.get("patch_size_level0", f["coords"].attrs.get("patch_size", 0))) or None
            xy = f["coords"][:].astype(float) + (side or 0) / 2
        try:
            size = _level0_size(f, image_path)
        except Exception as error:
            logger.warning(f"{Path(patch_h5).name}: H&E size not found, no background ({type(error).__name__}: {error})")
            size = None
    return pd.DataFrame(xy, index=codes, columns=["x", "y"]), side, size


def _background_path(sample, meta, template):
    if not template or sample not in meta.index:
        return None
    path = Path(template.format(sample_id=sample, **{k: str(v) for k, v in meta.loc[sample].items()}))
    if not path.is_file():
        logger.warning(f"{sample}: no H&E at {path}, no background")
        return None
    return path


def _load_background(sample, path, size, xy):
    if path is None or size is None:
        return None
    image = plt.imread(path)
    same_shape = abs(image.shape[1] / image.shape[0] / (size[0] / size[1]) - 1) < 0.02
    if not same_shape or (xy.max().to_numpy() > np.array(size) * 1.02).any():
        logger.warning(f"{sample}: {path} does not match the patch positions, no background")
        return None
    step = max(1, max(image.shape[:2]) // 2000)
    return image[::step, ::step]


def _draw(ax, d, side, colors, dot, alpha=None):
    if d.empty:
        return
    if side:
        ax.add_collection(PatchCollection([Rectangle(p, side, side) for p in d[["x", "y"]].to_numpy() - side / 2],
                                          facecolors=colors, edgecolors="none", alpha=alpha, rasterized=True))
    else:
        ax.scatter(d["x"], d["y"], s=dot, c=colors, lw=0, rasterized=True)


def _map_views(classes, focus):
    """Titles of the three maps and their legend entries."""
    color = _class_colors(focus)
    if len(focus) == len(classes):
        titles = ["Ground truth", "Predicted class", "Wrong predictions"]
        legend = [(color[c], c) for c in focus] + [(WRONG, "wrong"), (LIGHT, "correct")]
    elif len(focus) == 1:
        titles = [f"Ground truth: {focus[0]}", f"P({focus[0]})", "Outcome"]
        legend = [(INK, f"true {focus[0]}")] + list(OUTCOME.values())
    else:
        titles = ["Ground truth", "Prediction for the true\npatches of these classes", "All patches predicted\nas these classes"]
        legend = [(color[c], c) for c in focus] + [(LIGHT, "missed (predicted background)")]
    return titles, legend


def _draw_tissue(axes, item, alpha):
    d, side, size, image = item
    pad = side or 0.01 * (d["x"].max() - d["x"].min())
    for ax in axes:
        if image is not None:
            ax.imshow(image, extent=(0, size[0], size[1], 0), alpha=alpha)
        ax.set_xlim(d["x"].min() - pad, d["x"].max() + pad)
        ax.set_ylim(d["y"].max() + pad, d["y"].min() - pad)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color(GRID)


def _draw_outcome(ax, d, side, name, dot, alpha=None):
    t, p = d["label"] == name, d["pred"] == name
    for mask, key in ((~t & p, "false_alarm"), (t & ~p, "missed"), (t & p, "found")):  # found on top
        _draw(ax, d[mask], side, OUTCOME[key][0], dot, alpha)


def _draw_sample(axes, item, classes, focus, dot):
    d, side = item[:2]
    _draw_tissue(axes, item, 0.45)
    color = _class_colors(focus)
    if len(focus) == len(classes):
        for ax, col in zip(axes, ("label", "pred")):
            for c in d[col].value_counts().index:  # rare classes on top
                _draw(ax, d[d[col] == c], side, [color[c]], dot)
        wrong = d["label"] != d["pred"]
        _draw(axes[2], d[~wrong], side, LIGHT, dot)
        _draw(axes[2], d[wrong], side, WRONG, dot)
    elif len(focus) == 1:
        _draw(axes[0], d[d["label"] == focus[0]], side, INK, dot)
        by_prob = d.sort_values(f"prob_{focus[0]}")
        _draw(axes[1], by_prob, side, PROB(by_prob[f"prob_{focus[0]}"].to_numpy()), dot)
        _draw_outcome(axes[2], d, side, focus[0], dot)
    else:
        true, called = d[d["label"].isin(focus)], d[d["pred"].isin(focus)]
        _draw(axes[0], true, side, true["label"].map(color).tolist(), dot)
        shown = true.assign(c=true["pred"].map(color).fillna(LIGHT)).sort_values("c", key=lambda s: s != LIGHT, kind="stable")
        _draw(axes[1], shown, side, shown["c"].tolist(), dot)
        _draw(axes[2], called, side, called["pred"].map(color).tolist(), dot)


def _add_legend(fig, legend, ncol):
    fig.legend(handles=[Line2D([], [], marker="s", ls="", color=c, label=n) for c, n in legend],
               loc="outside lower center", ncol=ncol, frameon=False, fontsize=10)


def _prob_bar(fig, ax, name):
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), PROB), ax=ax, shrink=0.6, pad=0.01, label=f"P({name})")


def _class_page(item, name, title):
    """Ground truth, prediction and outcome of one class in one sample."""
    d, side = item[:2]
    t, p = d["label"] == name, d["pred"] == name
    alpha, dot = 0.8 if side else None, 2
    fig, axes = plt.subplots(1, 3, figsize=(16, 8), layout="constrained")
    _draw_tissue(axes, item, 0.6)
    _draw(axes[0], d[t], side, SERIES[0], dot, alpha)
    _draw(axes[1], d[p], side, SERIES[0], dot, alpha)
    _draw_outcome(axes[2], d, side, name, dot, alpha)
    for ax, text in zip(axes, (f"Ground truth: {t.sum():,} patches", f"Prediction: {p.sum():,} patches",
                               f"Outcome: {(t & p).sum():,} found,\n{(t & ~p).sum():,} missed, {(~t & p).sum():,} false alarms")):
        ax.set_title(text, fontsize=11, loc="left")
    _add_legend(fig, list(OUTCOME.values()), 3)
    n, called = t.sum(), p.sum()
    score = f"F1 {2 * (t & p).sum() / (n + called):.2f}" if n else "none present"
    fig.suptitle(f"{name} | {title} | {score}", fontsize=12)
    return fig


def _as_image(fig):
    """Rendered page: as JPEG in the PDF the H&E stays small, whatever the number of classes."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, pil_kwargs={"compress_level": 1})
    plt.close(fig)
    return Image.open(buffer).convert("RGB")


def _plot_maps(preds, scores, classes, focus, patch_dir, meta, template, title, outdir):
    """pred/<sample>.pdf for every sample, and the overview figure."""
    samples = sorted(preds["sample_id"].unique(), key=_sample_key)
    titles, legend = _map_views(classes, focus)
    binary, ncol = len(focus) == 1 and len(classes) > 1, min(len(legend), 5)
    (outdir / "pred").mkdir(exist_ok=True)
    over, grid = plt.subplots(3, len(samples), figsize=(2.3 * len(samples) + 1, 11.5), layout="constrained", squeeze=False)
    short, by_sample = _short(samples), dict(tuple(preds.groupby("sample_id", sort=False)))
    f1 = scores[scores["of_interest"]].groupby("test_sample")["f1"].mean()
    for j, s in enumerate(samples):
        path = _background_path(s, meta, template)
        xy, side, size = load_positions(patch_dir / f"{s}.h5", path)
        d = by_sample[s].set_index("barcode").join(xy)
        lost = d["x"].isna()
        if lost.any():
            logger.warning(f"{s}: {int(lost.sum())} predictions have no patch position, not drawn")
            d = d[~lost]
        item = (d, side, size, _load_background(s, path, size, xy))
        score = "none present" if np.isnan(f1[s]) else f"F1 {f1[s]:.2f}"
        _draw_sample(grid[:, j], item, classes, focus, 1.5 if len(focus) < len(classes) else 0.15)
        grid[0, j].set_title(f"{short[s]}\n{score}", fontsize=10)
        fig, axes = plt.subplots(1, 3, figsize=(16, 8), layout="constrained")
        _draw_sample(axes, item, classes, focus, 4 if len(focus) < len(classes) else 1)
        for ax, t in zip(axes, titles):
            ax.set_title(t.replace("\n", " "), fontsize=11, loc="left")
        if binary:
            _prob_bar(fig, axes[1], focus[0])
        _add_legend(fig, legend, ncol)
        fig.suptitle(f"{s} | {title} | {score}", fontsize=12)
        pages = [_as_image(fig)] + [_as_image(_class_page(item, c, f"{s} | {title}")) for c in focus]
        pages[0].save(outdir / "pred" / f"{_safe_filename(s)}.pdf", save_all=True, append_images=pages[1:], resolution=200, quality=88)
    for ax, t in zip(grid[:, 0], titles):
        ax.set_ylabel(t, fontsize=10)
    if binary:
        _prob_bar(over, grid[1, :], focus[0])
    _add_legend(over, legend, ncol)
    over.suptitle(title, fontsize=12)
    return over


# ---------------------------------------------------------------- entry point

def generate_classification_plots(run_dir, *, dataset: str | None = None, encoder: str | None = None,
                                  data_root=DATA_ROOT, metadata_csv=HEST_METADATA_CSV, group_by=GROUP_BY,
                                  metadata_x=METADATA_X, image_template: str | None = IMAGE_TEMPLATE,
                                  maps: bool = True) -> dict:
    """Write all plots of a classification run to ``<run_dir>/plots``; returns {name: path}.

    ``encoder``: model shown in the single-model plots (default: best macro F1). ``group_by`` and
    ``metadata_x`` are columns of ``metadata_csv``; missing or constant ones are skipped. ``image_template``
    gives the H&E background from the same columns, e.g. ``.../Xenium{run}/slide{slide}/ROI{roi}/x.jpeg``.
    Tables behind the plots: ``per_sample_scores.csv`` and ``class_separation.csv``.
    """
    run_dir = Path(run_dir)
    dataset, encoders, config = load_classification_run(run_dir, dataset)
    names = encoders["encoder_name"].tolist()
    encoder = encoder or names[0]
    if encoder not in names:
        raise ValueError(f"encoder {encoder!r} not in this run: {names}")
    outdir = run_dir / "plots"
    outdir.mkdir(exist_ok=True)
    arts = {}

    def save(name, fig):
        if fig is not None:
            fig.savefig(outdir / f"{name}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
            arts[name] = outdir / f"{name}.png"

    all_preds = {e: _load_encoder(run_dir / dataset / e, config["label_col"]) for e in names}
    preds = all_preds[encoder]
    classes = sorted(set(preds["label"]) | {c[5:] for c in preds.columns if c.startswith("prob_")})
    focus = [c for c in classes if not _is_background(c, config.get("other_label"))]
    logger.info(f"{run_dir.name}: {dataset}, {encoder}, classes of interest: {focus}")

    scores = sample_scores(preds, classes, focus)
    meta = pd.DataFrame()
    if metadata_csv and Path(metadata_csv).is_file():
        meta = pd.read_csv(metadata_csv).drop_duplicates("sample_id").set_index("sample_id")
        scores = scores.merge(meta[[c for c in dict.fromkeys((*group_by, *metadata_x)) if c in meta]],
                              left_on="test_sample", right_index=True, how="left")
    scores.to_csv(outdir / "per_sample_scores.csv", index=False)

    save("model_comparison", plot_model_comparison(encoders, dataset))
    kfold = json.loads((run_dir / dataset / encoder / "results_kfold.json").read_text())["f1_scores"]
    fig = plot_gene_correlation_barplot(
        pd.DataFrame({"gene": [_readable(k["name"], config["label_col"]) for k in kfold], "mean_corr": [k["mean"] for k in kfold], "std_corr": [k["std"] for k in kfold]}),
        dataset, encoder, figsize=(10, 0.4 * len(kfold) + 2))
    fig.axes[0].set(xlabel="F1 (mean ± std over splits)", title=_format_title("F1 per class", dataset, encoder), xlim=(0, 1))
    save("class_barplot", fig)
    save("confusion_matrix", plot_confusion_matrices(preds, classes, dataset, encoder))
    save("precision_recall", plot_precision_recall(all_preds, focus, dataset))
    save("per_sample", plot_f1_by_sample(scores, focus, dataset, encoder))
    for g in group_by:
        if g in scores and scores[g].nunique() > 1:
            save(f"per_sample_by_{g}", plot_f1_by_sample(scores, focus, dataset, encoder, g))
    save("per_sample_class_f1", plot_sample_class_f1(scores, focus, dataset, encoder))
    save("per_sample_outcome", plot_sample_outcome(scores, focus, dataset, encoder))
    for x in metadata_x:
        if x in scores:
            save(f"f1_vs_{x}", plot_f1_vs_metadata(scores, x, dataset, encoder))
    if len(focus) > 1:
        used = names if len(focus) == 2 else [encoder]
        table = pd.concat([class_separation(all_preds[e], focus).assign(encoder=e) for e in used], ignore_index=True)
        table.to_csv(outdir / "class_separation.csv", index=False)
        if len(table):
            save("class_separation", plot_class_separation(table, focus, dataset, encoder))
    if maps:
        save("spatial_overview", _plot_maps(preds, scores, classes, focus, Path(data_root) / dataset / "patches", meta,
                                            image_template, f"Data: {dataset} | Model: {encoder}", outdir))
    arts["plots_pdf"] = _pngs_to_pdf(list(arts.values()), outdir / "plots.pdf")
    return arts
