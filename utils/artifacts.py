"""Structural completion checks compatible with existing HEST outputs."""
import hashlib
import json
import logging
import math
import os
from functools import lru_cache
from pathlib import Path

import h5py


def _slide_changed(attrs):
    size, image = attrs.get("image_size_bytes"), Path(attrs["image_path"])
    return size is not None and image.exists() and image.stat().st_size != int(size)


def slide_changed(path):
    """True if a coords-only patch file was made from a slide that has since been replaced."""
    with h5py.File(path, "r") as handle:
        return "img" not in handle and handle.attrs.get("storage") == "coords" and _slide_changed(handle.attrs)


def patch_is_complete(path, settings=None, require_images=False):
    """Check a patch file; coords-only files pass unless ``require_images``."""
    path = Path(path)
    try:
        with h5py.File(path, "r") as handle:
            barcode_key = "barcodes" if "barcodes" in handle else "barcode"
            coords_only = "img" not in handle and handle.attrs.get("storage") == "coords"
            if coords_only and require_images:
                return False
            if not {"coords", barcode_key}.issubset(handle) or not (coords_only or "img" in handle):
                return False
            coords, barcodes = handle["coords"], handle[barcode_key]
            if coords_only:
                n = coords.shape[0]
                patch_size = (int(handle.attrs["patch_size_target"]),) * 2
                if not Path(handle.attrs["image_path"]).exists() or _slide_changed(handle.attrs):
                    return False
            else:
                images = handle["img"]
                n, patch_size = images.shape[0], images.shape[1:3]
                if images.ndim != 4:
                    return False
            if coords.shape != (n, 2) or barcodes.shape[0] != n:
                return False
            if settings and patch_size != (settings["target_patch_size"],) * 2:
                return False
            if settings and "target_magnification" in coords.attrs:
                if not math.isclose(float(coords.attrs["target_magnification"]),
                                    10.0 / settings["target_pixel_size"], rel_tol=1e-6):
                    return False
            # Read boundary records to catch truncated datasets without scanning gigabytes.
            if n:
                coords[-1], barcodes[-1]
                if not coords_only:
                    images[0], images[-1]
        metadata = path.with_suffix(".complete.json")
        if metadata.exists() and settings is not None:
            return json.loads(metadata.read_text())["settings"] == settings
        # Legacy outputs have no manifest: accept structural validity and patch size.
        return True
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return False


def patch_signature(path):
    """Text identifying how patches were made, e.g. ``cell_112px_<hash>`` or ``spot_224px_<hash>``.

    ``cell`` patches are centred on cells, ``spot`` patches are on the HEST grid. The
    hash covers patch size, source crop size, padding, coordinates and barcodes, but not whether
    images are stored: coords-only files give identical pixels, so they share embeddings.
    """
    with h5py.File(path, "r") as handle:
        stored = "img" in handle
        attrs = {**handle.attrs, **(handle["img"].attrs if stored else {})}
        schema = attrs.get("schema", "")
        schema = schema.decode() if isinstance(schema, bytes) else str(schema)
        kind = "cell" if schema.startswith("gutdecoder.cell_centered") else "spot"
        size = int(handle["img"].shape[1] if stored else attrs["patch_size_target"])
        source = next((attrs[k] for k in ("patch_size_native", "patch_size_src", "img_patch_size_src")
                       if k in attrs), None)
        source = None if source is None else int(source)
        padding = int(attrs.get("padding_value", 0))
        digest = hashlib.blake2b(f"{kind}|{size}|{source}|{padding}|".encode(), digest_size=6)
    coords, barcodes = _patch_rows(_file_id(path))
    digest.update(coords.astype("<i8").tobytes())
    digest.update(b"\n".join(barcodes))
    return f"{kind}_{size}px_{digest.hexdigest()}"


def _file_id(path):
    info = os.stat(path)
    return os.path.realpath(path), info.st_mtime_ns, info.st_size


# Cached: HEST stores these one row per chunk, so reading them can take half a minute, and every
# encoder (and every dataset linking to the same patches) needs them again.
@lru_cache(maxsize=1024)
def _patch_rows(patch_id):
    """Coordinates and barcodes (as bytes) of a patch file."""
    with h5py.File(patch_id[0], "r") as handle:
        barcodes = handle["barcodes" if "barcodes" in handle else "barcode"][:].reshape(-1)
        return handle["coords"][:], [b if isinstance(b, bytes) else str(b).encode() for b in barcodes]


@lru_cache(maxsize=4096)
def _signature_of(patch_id):
    return patch_signature(patch_id[0])


# Cached: every fold of a benchmark asks about the same samples again.
@lru_cache(maxsize=65536)
def _compare_embeddings(embed_id, patch_id):
    try:
        with h5py.File(embed_id[0], "r") as handle:
            n = handle["embeddings"].shape[0]
            signature = handle.attrs.get("patch_signature")
            coords = handle["coords"][:] if "coords" in handle else None
            key = next((k for k in ("barcodes", "barcode") if k in handle), None)
            barcodes = handle[key][:].reshape(-1) if key else None
    except (OSError, KeyError):
        return "damaged"  # cut off while it was written
    if signature is not None:
        return "same" if str(signature) == _signature_of(patch_id) else "different"
    # Files from before signatures were recorded: compare the rows themselves.
    patch_coords, patch_barcodes = _patch_rows(patch_id)
    if barcodes is not None:
        rows = [b if isinstance(b, bytes) else str(b).encode() for b in barcodes]
        position = {b: i for i, b in enumerate(patch_barcodes)}
        if len(position) == len(patch_barcodes) and len(rows) == n and all(b in position for b in rows):
            index = [position[b] for b in rows]
            # The same patches, but with rows repeated (two jobs wrote the file), missing or out of order.
            if (coords is None or (len(coords) == n and (coords == patch_coords[index]).all())) \
                    and index != list(range(len(patch_barcodes))):
                return "damaged"
    if n > len(patch_coords) or any(a is not None and len(a) != n for a in (coords, barcodes)):
        return "different"
    if coords is not None and not (coords == patch_coords[:n]).all():
        return "different"
    if barcodes is not None:
        # Old files may hold fixed-width barcodes, cut to the width of the first batch.
        width = barcodes.dtype.itemsize if barcodes.dtype.kind == "S" else None
        if [b if isinstance(b, bytes) else str(b).encode() for b in barcodes] != [b[:width] for b in patch_barcodes[:n]]:
            return "different"
    return "same" if n == len(patch_coords) else "damaged"


def embeddings_are_current(embed_path, patch_path):
    """Whether saved embeddings can be reused for a patch file.

    False if there are none, or if they are damaged: rows missing after an interrupted run, or
    repeated because two jobs wrote the file at the same time. Raises ValueError if they
    were made from other patches: ``<dataset>/<encoder>/<sample>.h5`` holds one patch
    configuration per dataset folder, so another configuration needs its own dataset name.
    """
    if not os.path.isfile(embed_path):
        return False
    state = _compare_embeddings(_file_id(embed_path), _file_id(patch_path))
    if state == "different":
        raise ValueError(
            f"{embed_path} was made from different patches than {patch_path}. Give each patch configuration "
            "its own dataset folder name (e.g. XeniumPR11_cell_centered_112_um_25_mpp), or use overwrite "
            "to replace the old embeddings.")
    if state == "damaged":
        logging.getLogger(__name__).warning("%s has missing or repeated rows (interrupted run, or two jobs writing it); embedding it again", embed_path)
    return state == "same"


def hest_is_complete(directory):
    directory = Path(directory)
    try:
        with h5py.File(directory / "aligned_adata.h5ad", "r") as handle:
            if not {"obs", "var", "X", "obsm"}.issubset(handle) or "spatial" not in handle["obsm"]:
                return False
        metrics = json.loads((directory / "metrics.json").read_text())
        if metrics.get("pixel_size_um_estimated", 0) <= 0:
            return False
        from tifffile import TiffFile
        with TiffFile(directory / "aligned_fullres_HE.tif") as image:
            return all(size > 0 for size in image.pages[0].shape[:2])
    except (OSError, ValueError, KeyError, TypeError):
        return False
