"""Called niches on H&E-only slides next to the Xenium section of the same block, where the niches are known.

The sections are consecutive cuts, not the same cells, and they are not registered: compare where ganglia lie and how many
there are, not single cells.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from gutdecoder.bench.hierarchical import GANGLION, GLIA, NEURON, link_groups

__all__ = ["thumbnail", "plot_blocks"]

COLOURS = {"neuron": "tab:red", "glia": "tab:blue"}


def thumbnail(image, max_px=2400, block=2048):
    """(small RGB image, full-resolution pixels per small pixel) of a ``SlideRegionArray``."""
    height, width = image.shape[:2]
    if hasattr(image.slide, "get_thumbnail"):
        small = np.asarray(image.slide.get_thumbnail((max_px, max_px)).convert("RGB"))
        return small, width / small.shape[1]
    step = max(1, int(np.ceil(max(height, width) / max_px)))
    block = max(1, block // step) * step
    small = np.full((-(-height // step), -(-width // step), 3), 255, np.uint8)
    for top in range(0, height, block):
        for left in range(0, width, block):
            part = image[top:min(height, top + block), left:min(width, left + block), :][::step, ::step]
            small[top // step:top // step + part.shape[0], left // step:left // step + part.shape[1]] = part
    return small, float(step)


def _xenium_view(cfg, sample):
    """Slide path, um per pixel, and pixel positions of the true neuron and glia cells of one Xenium region."""
    import h5py

    from gutdecoder.bench.he_niche import _grid_dirs, _true_cells
    xy, y = _true_cells(cfg, [sample])[sample]
    with h5py.File(_grid_dirs(cfg)[0] / "patches" / f"{sample}.h5", "r") as f:
        path = f.attrs["image_path"]
        mpp = cfg.get("patch_um", 112) / float(f.attrs["patch_size_native"])
    path = Path(path.decode() if isinstance(path, bytes) else str(path))
    return {"title": f"Xenium {sample}\nground truth", "path": path, "mpp": mpp, "truth": True,
            "points": {"neuron": xy[y == NEURON] / mpp, "glia": xy[y == GLIA] / mpp}}


def _slide_view(folder, row):
    result = json.loads((folder / row.slide_id / "result.json").read_text())
    points = pd.read_csv(folder / row.slide_id / "points.csv.gz")
    return {"title": f"{row.slide_id} ({row.status})\nprediction", "path": Path(row.path), "mpp": result["mpp"], "truth": False,
            "points": {c: points.loc[points["call"] == c, ["x_px", "y_px"]].to_numpy() for c in COLOURS}}


def _largest_groups(view, n, min_cells):
    """Centres in pixels of the largest neuron groups."""
    px = view["points"]["neuron"]
    if not len(px):
        return []
    group = link_groups(np.ones(len(px), bool), np.zeros(len(px), int), px * view["mpp"], min_cells, GANGLION[1])
    order = np.argsort(-np.bincount(group[group >= 0]), kind="stable")[:n] if (group >= 0).any() else []
    return [px[group == g].mean(axis=0) for g in order]


def _scale_bar(ax, um, mpp, width, height):
    ax.plot([width * .04, width * .04 + um / mpp], [height * .96] * 2, c="black", lw=3)
    ax.text(width * .04, height * .94, f"{um / 1000:g} mm" if um >= 1000 else f"{um:g} um", va="bottom")


def _draw_overview(ax, view, image):
    small, scale = thumbnail(image)
    ax.imshow(small)
    for c, px in view["points"].items():
        ax.scatter(*(px / scale).T, s=2, c=COLOURS[c], lw=0)
    ax.set(xlim=(0, small.shape[1]), ylim=(small.shape[0], 0))
    ax.set_title(view["title"], fontsize=9)
    _scale_bar(ax, 1000, view["mpp"] * scale, small.shape[1], small.shape[0])


def _draw_example(ax, view, image, centre, um):
    half = int(um / view["mpp"] / 2)
    x0, y0 = (int(round(v)) - half for v in centre)
    height, width = image.shape[:2]
    left, top, right, bottom = max(0, x0), max(0, y0), min(width, x0 + 2 * half), min(height, y0 + 2 * half)
    ax.imshow(image[top:bottom, left:right, :], extent=(left, right, bottom, top))
    for c, px in view["points"].items():
        near = ((px > [left, top]) & (px < [right, bottom])).all(axis=1)
        ax.scatter(*px[near].T, s=14, facecolors="none", edgecolors=COLOURS[c], lw=.7)
    ax.set(xlim=(x0, x0 + 2 * half), ylim=(y0 + 2 * half, y0))


def plot_blocks(cfg, blocks, slides, folder, out_dir, *, examples=6, example_um=400):
    """Two figures per block: whole sections, and close-ups of the largest neuron groups in each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gutdecoder.reader.xenium_cells import open_he_image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for block, samples in blocks.items():
        rows = slides[slides["block"] == block]
        if not len(rows):
            logger.warning(f"{block}: no finished slide")
            continue
        views = [_xenium_view(cfg, s) for s in samples] + [_slide_view(folder, r) for r in rows.itertuples()]
        n_true = len(samples)
        columns = max(n_true, len(rows))
        whole, axes = plt.subplots(2, columns, figsize=(6 * columns, 12), squeeze=False)
        close, small_axes = plt.subplots(len(views), examples, figsize=(2.6 * examples, 2.8 * len(views)), squeeze=False)
        for ax in [*axes.flat, *small_axes.flat]:
            ax.axis("off")
        for k, view in enumerate(views):
            image = open_he_image(view["path"])
            try:
                _draw_overview(axes[0, k] if view["truth"] else axes[1, k - n_true], view, image)
                small_axes[k, 0].set_title(view["title"], fontsize=8, loc="left")
                centres = _largest_groups(view, examples, cfg.get("min_ganglion", 5))
                for ax, centre in zip(small_axes[k], centres):
                    _draw_example(ax, view, image, centre, example_um)
                if not centres:
                    small_axes[k, 0].text(0, .5, "no neuron ganglion", transform=small_axes[k, 0].transAxes)
            finally:
                image.close()
        whole.suptitle(f"{block}: neuron (red) and glia-only (blue) niches. Consecutive cuts, not aligned")
        close.suptitle(f"{block}: largest neuron groups in each section, {example_um} um wide", y=1.0)
        for fig, name in ((whole, "sections"), (close, "ganglia")):
            fig.savefig(out_dir / f"{block}_{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        logger.info(f"{block}: {n_true} Xenium region(s), {len(rows)} slide(s)")
