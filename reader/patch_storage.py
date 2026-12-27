"""Patch files with or without stored images.

A patch ``.h5`` normally holds every crop under ``img``. A *coords-only* file (as in TRIDENT)
has the same ``coords`` / ``barcode`` datasets but no ``img``; its attributes say which slide the
patches come from and how to crop them, and the pixels are read from the slide when needed:

    storage             "coords"
    patch_reader        "cell_centered" (CellCenteredPatcher) or "hest" (HEST/TRIDENT patcher)
    image_path          the slide (or SpatialData Zarr store, with ``image_key``)
    image_size_bytes    size of the slide file, to notice when it has been replaced
    patch_size_target   output patch size in pixels

Crops are made by the same code that writes ``img``. Files are checked against the original
pixels before images are left out.

Convert existing files (every patch is compared before a file is replaced):

    python -m gutdecoder.reader.patch_storage xenium_data/XeniumPR1/slide1/*/patches/*.h5 --in-place
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

__all__ = ["has_images", "PatchImages", "CoordsPatchDataset", "drop_images"]

CELL_SCHEMA = "gutdecoder.cell_centered.v1"


def has_images(path) -> bool:
    """True if the patch file stores its images, False if it is coords-only."""
    with h5py.File(path, "r") as f:
        if "img" in f:
            return True
        if _text(f.attrs.get("storage", "")) == "coords":
            return False
    raise KeyError(f"{path} has no 'img' dataset and is not a coords-only patch file")


def _text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def image_attrs(image_path, image_key=None) -> dict:
    """Attributes identifying the source image of a coords-only file."""
    # Not resolved: HEST samples are found through the folder holding the image symlink.
    image_path = Path(image_path).absolute()
    if not image_path.exists():
        raise FileNotFoundError(f"Source image not found: {image_path}")
    attrs = {"storage": "coords", "image_path": str(image_path)}
    if image_path.is_file():
        attrs["image_size_bytes"] = image_path.stat().st_size
    if image_key is not None:
        attrs["image_key"] = str(image_key)
    return attrs


def spatialdata_image(sdata, image_key):
    """RGB image of a SpatialData object as a (lazy) H x W x 3 array."""
    image = sdata[image_key]
    if hasattr(image, "dims"):
        return image.transpose("y", "x", "c").data
    return np.moveaxis(image, 0, -1)


def _open_cell_centered(attrs, data):
    from gutdecoder.reader.cell_patching import CellCenteredPatcher

    path = Path(attrs["image_path"])
    if "image_key" in attrs:
        import spatialdata as sd
        image, close = spatialdata_image(sd.read_zarr(str(path)), attrs["image_key"]), None
    else:
        from gutdecoder.reader.xenium_cells import open_he_image
        image = open_he_image(path)
        close = image.close
    patcher = CellCenteredPatcher(image, data["centers"], int(attrs["patch_size_native"]),
                                  padding_value=int(attrs["padding_value"]),
                                  output_size=int(attrs["patch_size_target"]))
    return patcher.crop, close


def _open_hest(attrs, data):
    # Open the slide through the sample folder, exactly as when the patches were made.
    from gutdecoder.wrappers._common import load_hest_sample

    coords = np.asarray(data["coords"]).astype(int)
    wsi = load_hest_sample(Path(attrs["image_path"]).parent).wsi
    patcher = wsi.create_patcher(int(attrs["patch_size_target"]), float(attrs["src_pixel_size"]),
                                 float(attrs["target_pixel_size"]), mask=None, custom_coords=coords)
    if len(patcher) != len(coords):
        raise ValueError(f"Patcher returned {len(patcher)} patches for {len(coords)} coordinates")

    def read(i):
        tile, x, y = patcher[i]
        if (int(x), int(y)) != tuple(coords[i].tolist()):
            raise ValueError(f"Patcher returned position {(x, y)} for patch {i} at {coords[i].tolist()}")
        return np.asarray(tile)

    return read, None


_READERS = {"cell_centered": _open_cell_centered, "hest": _open_hest}


class PatchImages:
    """Patch images of either kind of file: ``images[i]`` is one H x W x 3 uint8 patch.

    The slide is opened on first use, so an instance can be passed to DataLoader workers.
    """

    def __init__(self, path):
        self.path = str(path)
        self.stored = has_images(path)
        with h5py.File(path, "r") as f:
            if self.stored:
                self.shape = tuple(f["img"].shape)
            else:
                self.attrs = {k: _text(v) if isinstance(v, (bytes, str)) else v for k, v in f.attrs.items()}
                self.data = {k: f[k][:] for k in ("coords", "centers") if k in f}
                size = int(self.attrs["patch_size_target"])
                self.shape = (len(self.data["coords"]), size, size, 3)
        self._read = self._close = None

    def _open(self):
        if self.stored:
            handle = h5py.File(self.path, "r")
            return handle["img"].__getitem__, handle.close
        image = Path(self.attrs["image_path"])
        if not image.exists():
            raise FileNotFoundError(f"{self.path} stores coordinates only and its slide is missing: {image}. "
                                    "If the slide moved, update the file's 'image_path' attribute.")
        expected = self.attrs.get("image_size_bytes")
        if expected is not None and image.stat().st_size != int(expected):
            raise ValueError(f"{image} has changed since {self.path} was written; "
                             "recreate the patches or restore the original slide")
        return _READERS[self.attrs["patch_reader"]](self.attrs, self.data)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        i = int(i)
        if not 0 <= i < len(self):
            raise IndexError(i)
        if self._read is None:
            self._read, self._close = self._open()
        return self._read(i)

    def close(self):
        if self._close is not None:
            self._close()
        self._read = self._close = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getstate__(self):  # open slides cannot be sent to worker processes
        return {**self.__dict__, "_read": None, "_close": None}


class CoordsPatchDataset:
    """Same items as HEST's ``H5PatchDataset``, for a DataLoader; reads coords-only files and stored images."""

    def __init__(self, path, img_transform=None):
        self.images, self.img_transform = PatchImages(path), img_transform
        with h5py.File(path, "r") as f:
            self.coords = f["coords"][:]
            barcodes = f["barcodes" if "barcodes" in f else "barcode"][:]
        self.barcodes = [_text(b) for b in np.asarray(barcodes).reshape(-1)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = self.images[i]
        if self.img_transform is not None:
            from PIL import Image
            image = self.img_transform(Image.fromarray(image))
        return {"imgs": image, "coords": self.coords[i], "barcodes": self.barcodes[i]}


def check_images(path, expected, n=None):
    """Raise unless patches read from the slide equal ``expected(i)`` (all, or ``n`` spread evenly)."""
    with PatchImages(path) as images:
        total = len(images)
        indices = range(total) if n is None or n >= total else np.linspace(0, total - 1, n).astype(int)
        for i in indices:
            if not np.array_equal(images[i], expected(int(i))):
                raise ValueError(f"Patch {i} read from {images.attrs['image_path']} differs from the "
                                 "original pixels; keeping images is required for this sample")


def _hest_attrs(handle, src, sample_dir, src_pixel_size, target_pixel_size):
    if target_pixel_size is None:
        manifest = src.with_suffix(".complete.json")
        if manifest.exists():
            target_pixel_size = json.loads(manifest.read_text())["settings"]["target_pixel_size"]
        elif "target_magnification" in handle["coords"].attrs:
            target_pixel_size = 10.0 / float(handle["coords"].attrs["target_magnification"])
        else:
            raise ValueError(f"{src}: target pixel size unknown; pass target_pixel_size")
    if src_pixel_size is None:
        from gutdecoder.wrappers._common import load_hest_sample
        src_pixel_size = load_hest_sample(sample_dir).pixel_size
    return {"patch_reader": "hest", "src_pixel_size": float(src_pixel_size),
            "target_pixel_size": float(target_pixel_size)}


def _cell_attrs(handle):
    native = handle["img"].attrs.get("patch_size_native", handle["coords"].attrs["patch_size"])
    return {"patch_reader": "cell_centered", "patch_size_native": int(native)}


def drop_images(src, dst=None, *, sample_dir=None, src_pixel_size=None, target_pixel_size=None,
                n_check=None) -> Path:
    """Write a coords-only copy of a patch file that stores images.

    src : patch file made by ``patch_hest_samples`` or ``CellCenteredPatcher``.
    dst : output path; None replaces ``src`` (symlinks are followed).
    sample_dir : HEST sample folder with ``aligned_fullres_HE.tif``; default is the folder
        above ``patches/``.
    src_pixel_size, target_pixel_size : microns per pixel used by HEST; read from the sample and
        the patch file's metadata when None. Unused for cell-centred files.
    n_check : number of patches compared with the slide first; None compares all of them.
        If any differs, an error is raised and nothing is written.
    """
    src = Path(src).resolve()
    dst = src if dst is None else Path(dst)
    if not has_images(src):
        raise ValueError(f"{src} is already coords-only")
    sample_dir = src.parent.parent if sample_dir is None else Path(sample_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".coords-only-", dir=dst.parent) as staging:
        staged = Path(staging) / dst.name
        with h5py.File(src, "r") as f:
            size = f["img"].shape[1:3]
            if size[0] != size[1]:
                raise ValueError(f"{src}: patches are not square")
            image = sample_dir / "aligned_fullres_HE.tif"
            if _text(f.attrs.get("schema", "")) == CELL_SCHEMA:
                # The original file name decides which slide reader is used.
                if not image.exists() and (sample_dir / "metrics.json").exists():
                    image = Path(json.loads((sample_dir / "metrics.json").read_text())["img_path"])
                attrs = {**image_attrs(image.resolve()), **_cell_attrs(f)}
            else:
                attrs = image_attrs(image)
                attrs.update(_hest_attrs(f, src, sample_dir, src_pixel_size, target_pixel_size))
            with h5py.File(staged, "w") as out:
                for key in f:
                    if key != "img":
                        f.copy(key, out)
                for key, value in f.attrs.items():
                    out.attrs[key] = value
                for key, value in f["img"].attrs.items():
                    out.attrs[f"img_{key}"] = value
                out.attrs.update(attrs, patch_size_target=int(size[0]))
            check_images(staged, f["img"].__getitem__, n_check)
        staged.replace(dst)
    return dst


def main(argv=None):
    parser = argparse.ArgumentParser(description="Remove stored images from patch files, keeping coordinates")
    parser.add_argument("files", nargs="+", help="Patch .h5 files, normally <sample>/patches/<name>.h5")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--in-place", action="store_true", help="Replace each file after checking every patch")
    where.add_argument("--output-dir", help="Write coords-only copies here and keep the originals")
    parser.add_argument("--sample-dir", help="Folder with aligned_fullres_HE.tif, if not above patches/")
    parser.add_argument("--target-pixel-size", type=float, help="Only if it is not recorded with the patches")
    args = parser.parse_args(argv)
    names = [Path(p).name for p in args.files]
    if args.output_dir and len(set(names)) != len(names):
        parser.error("files with the same name would overwrite each other in --output-dir")
    if args.sample_dir and len(args.files) > 1:
        parser.error("--sample-dir applies to a single file")
    failures = []
    for path in args.files:
        try:
            if not has_images(path):
                print(f"{path}: already coords-only")
                continue
            before = Path(path).stat().st_size
            out = drop_images(path, Path(args.output_dir) / Path(path).name if args.output_dir else None,
                              sample_dir=args.sample_dir, target_pixel_size=args.target_pixel_size)
            print(f"{path}: {before / 1e6:.1f} MB -> {out.stat().st_size / 1e6:.1f} MB")
        except Exception as exc:  # leave this file as it was and carry on
            failures.append(f"{path}: {type(exc).__name__}: {exc}")
    if failures:
        raise SystemExit(f"{len(failures)} file(s) left unchanged:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
