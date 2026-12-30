"""Nuclei of H&E slides with CellViT, run through HEST's ``CellViTSegmenter``.

    python -m gutdecoder.wrappers.cellvit_wrapper slide.ndpi nuclei.parquet --weights CellViT-SAM-H-x40.pth --work-dir tmp/

What this adds to HEST: any slide format this package reads (HEST takes .tif and .svs only), weights from any folder (HEST
looks inside its own installation), positions in full-resolution pixels of the original slide, and a check that the nuclei
lie on dark spots of the slide, so a wrong pixel size or coordinate system is an error instead of a wrong result.

The output is a GeoParquet file, one row per nucleus: ``geometry`` (contour), ``class`` (Neoplastic, Inflammatory,
Connective, Dead or Epithelial; CellViT has no class for neurons or glia), ``x_px``, ``y_px`` and ``area_um2``.

Needs ``pip install cellvit-light`` and a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from loguru import logger

__all__ = ["segment_nuclei", "convert_slide", "share_on_dark_spots"]

TARGET_MPP = 0.25  # what the x40 model was trained on
WEIGHTS_ID = "1tVYAapUo1Xt8QgCN22Ne1urbbCZkah8q"  # CellViT-SAM-H-x40.pth, the file HEST downloads


def _check_weights(weights) -> Path:
    weights = Path(weights).absolute()
    if not weights.is_file():
        raise FileNotFoundError(f"No CellViT weights at {weights}. Download them where there is internet access:\n"
                                f"    gdown {WEIGHTS_ID} -O {weights}")
    return weights


def convert_slide(slide_path, out_path, mpp):
    """Pyramidal TIFF of any slide for CellViT. Returns (um per pixel of the TIFF, slide pixels per TIFF pixel)."""
    import pyvips

    from gutdecoder.stain_norm._readers_tiled import SlideSource, write_tiled_ome_tiff
    out_path = Path(out_path)
    flat = out_path.with_name(out_path.stem + "_flat.ome.tif")
    with SlideSource(slide_path, target_mpp=TARGET_MPP) as source:
        write_tiled_ome_tiff(source, flat, lambda rgb: rgb, overlap=0)
        ratio = float(source.downsample)
    # CellViT makes a thumbnail, which would read a TIFF without smaller levels completely.
    pixels_per_mm = 1000 / (mpp * ratio)
    pyvips.Image.new_from_file(str(flat), access="sequential").tiffsave(
        str(out_path), tile=True, tile_width=256, tile_height=256, pyramid=True, bigtiff=True, compression="jpeg", Q=90,
        xres=pixels_per_mm, yres=pixels_per_mm, resunit="cm")
    flat.unlink()
    return mpp * ratio, ratio


def _slide_for_cellvit(slide_path, folder, name, mpp):
    """(path, um per pixel, slide pixels per pixel) of a file HEST accepts: a link to the slide itself, or a copy."""
    import openslide
    suffix = slide_path.suffix.lower()
    if suffix in (".tif", ".tiff", ".svs") and openslide.OpenSlide.detect_format(str(slide_path)):
        link = folder / f"{name}{'.svs' if suffix == '.svs' else '.tif'}"
        link.symlink_to(slide_path.resolve())
        return link, mpp, 1.0
    copy = folder / f"{name}.tif"
    logger.info(f"{name}: converting {slide_path.name} for CellViT")
    return (copy, *convert_slide(slide_path, copy, mpp))


def _run_cellvit(slide, name, mpp, weights, folder, batch_size, processes, gpu) -> Path:
    """Preprocess with HEST, then segment as HEST does. Returns the GeoJSON file of the contours."""
    import cellvit_light
    from hest.segmentation.cell_segmenters import CellViTSegmenter
    argv, cwd = sys.argv, os.getcwd()
    os.chdir(folder)  # HEST writes its settings to ./debug_seg
    try:
        out = Path(CellViTSegmenter()._preprocess(str(slide), name, mpp, TARGET_MPP, str(folder / "cellvit"), processes=processes))
        patched = [p for p in out.iterdir() if p.is_dir()]
        if len(patched) != 1:
            raise RuntimeError(f"{name}: expected one folder of CellViT patches in {out}, found {[p.name for p in patched]}")
        # HEST's own call of this command cannot take weights from another folder.
        sys.argv = ["", "--gpu_ids", str(gpu), "--model", str(weights), "--geojson", "--batch_size", str(batch_size),
                    "--magnification", "40", "process_wsi", "--wsi_path", str(slide), "--patched_slide_path", str(patched[0])]
        cellvit_light.segment_cells()
    finally:
        sys.argv = argv
        os.chdir(cwd)
    return patched[0] / "cell_detection" / "cells.geojson"


def share_on_dark_spots(image, xy_px, mpp, n=400, seed=0) -> float:
    """Share of nuclei whose centre is darker in red, which haematoxylin absorbs, than the 30 um around it.

    Well above one half if the nuclei are where the slide has them; random places in tissue are mostly below it.
    """
    xy = np.asarray(xy_px, float)
    xy = xy[np.random.default_rng(seed).permutation(len(xy))[:n]]
    half, core, hits = max(2, int(round(15 / mpp))), max(1, int(round(1.5 / mpp))), []
    for x, y in np.floor(xy).astype(int):
        if half <= x < image.shape[1] - half and half <= y < image.shape[0] - half:
            red = image[y - half:y + half + 1, x - half:x + half + 1, :][..., 0].astype(float)
            centre = red[half - core:half + core + 1, half - core:half + core + 1]
            hits.append(centre.mean() < red.mean())
    return float(np.mean(hits)) if hits else float("nan")


def segment_nuclei(slide_path, out_path, weights, work_dir, *, name=None, mpp=None, batch_size=4, processes=8, gpu=0,
                   min_on_dark=0.6) -> dict:
    """Segment one slide and write the nuclei to ``out_path``. Returns the contents of the ``.json`` file next to it.

    ``mpp``: um per pixel at full resolution (default: from the file). ``work_dir`` takes a copy of the slide and CellViT's
    patches; the folder of this slide is emptied first and removed at the end, and kept if something fails.
    """
    from gutdecoder.reader.xenium_cells import open_he_image
    slide_path, out_path, weights = Path(slide_path).absolute(), Path(out_path).absolute(), _check_weights(weights)
    name = name or out_path.stem
    if mpp is None:
        from gutdecoder.stain_norm._readers_tiled import SlideSource
        with SlideSource(slide_path) as source:
            mpp = source.native_mpp
    folder = Path(work_dir).absolute() / f"cellvit_{name}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    slide, slide_mpp, ratio = _slide_for_cellvit(slide_path, folder, name, float(mpp))
    contours = _run_cellvit(slide, name, slide_mpp, weights, folder, batch_size, processes, gpu)

    from hest.io.seg_readers import GeojsonCellReader
    cells = GeojsonCellReader().read_gdf(str(contours)).drop(columns="cell_id")
    if not len(cells):
        raise ValueError(f"{name}: CellViT found no nuclei")
    cells = cells.set_geometry(cells.geometry.scale(ratio, ratio, origin=(0, 0)))
    centre = cells.geometry.centroid
    cells["x_px"], cells["y_px"] = centre.x.to_numpy(), centre.y.to_numpy()
    cells["area_um2"] = cells.geometry.area.to_numpy() * mpp ** 2

    image = open_he_image(slide_path)
    try:
        inside = ((cells["x_px"] < image.shape[1]) & (cells["y_px"] < image.shape[0])).mean()
        dark = share_on_dark_spots(image, cells[["x_px", "y_px"]].to_numpy(), mpp)
    finally:
        image.close()
    if inside < 0.99 or not dark >= min_on_dark:
        raise ValueError(f"{name}: nuclei do not match the slide ({inside:.0%} inside the image, {dark:.0%} on dark spots, need "
                         f"{min_on_dark:.0%}). Is {mpp:.4f} um per pixel right? CellViT's output is in {folder}")
    info = {"slide": str(slide_path), "mpp": float(mpp), "nuclei": len(cells), "on_dark_spots": dark, "weights": weights.name,
            "converted": not slide.is_symlink(), "classes": {str(k): int(v) for k, v in cells["class"].value_counts().items()},
            "median_area_um2": float(cells["area_um2"].median())}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    partial = out_path.with_name(out_path.name + ".partial")
    cells.to_parquet(partial)
    partial.replace(out_path)  # last: marks the slide as finished
    shutil.rmtree(folder)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slide")
    parser.add_argument("output", help="GeoParquet file")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--work-dir", required=True, help="needs space for a copy of the slide")
    parser.add_argument("--mpp", type=float, help="um per pixel, if the file does not record it")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args(argv)
    print(json.dumps(segment_nuclei(args.slide, args.output, args.weights, args.work_dir, mpp=args.mpp,
                                    batch_size=args.batch_size, processes=args.processes), indent=2))


if __name__ == "__main__":
    main()
