"""Cell-centred RGB crops adapted from the Broad challenge quickstarter notebook.

Coordinates are (x, y) in native image pixels. Crops retain their centres at
image boundaries by padding, rather than shifting the crop into the image.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import h5py
import numpy as np


def _numpy(value):
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    elif hasattr(value, "compute"):
        value = value.compute()
    return np.asarray(value)


def extract_spatial_positions(sdata, cell_id_list, label_key="HE_nuc_original"):
    """Return integer centroids in requested cell order; absent labels raise.

    Accepts the notebook's SpatialData mapping with a (1, H, W) label image,
    or a mapping containing a plain (H, W) integer array. Numeric strings and
    integer cell IDs match the same segmentation label. Background ID 0 is
    never considered a cell. Centroids are floored as in the source notebook.
    """
    from skimage.measure import regionprops_table

    labels = _numpy(sdata[label_key])
    if labels.ndim == 3 and labels.shape[0] == 1:
        labels = labels[0]
    if labels.ndim != 2 or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("Segmentation must be a nonnegative 2D integer label image")
    ids = []
    for value in cell_id_list:
        try:
            label = int(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid cell ID: {value!r}") from exc
        if str(label) != str(value) and not isinstance(value, (int, np.integer)):
            raise ValueError(f"Cell ID must be an integer or its decimal string: {value!r}")
        ids.append(label)
    # Relabel compactly: regionprops otherwise allocates by the largest label ID.
    unique, inverse = np.unique(labels, return_inverse=True)
    compact = inverse.reshape(labels.shape) + 1
    compact[labels == 0] = 0
    props = regionprops_table(compact, properties=("label", "centroid"))
    centres = {
        int(unique[label - 1]): (int(x), int(y))
        for label, y, x in zip(props["label"], props["centroid-0"], props["centroid-1"])
    }
    missing = [label for label in ids if label == 0 or label not in centres]
    if missing:
        raise ValueError(f"Cell IDs absent from segmentation (first 10): {missing[:10]}")
    return np.asarray([centres[label] for label in ids], dtype=np.int64).reshape(-1, 2)


class CellCenteredPatcher:
    """Stream fixed-size crops from a uint8 HWC image, including lazy arrays.

    Fractional centres are floored. For even patch sizes the centre pixel is at
    index ``patch_size_target // 2``. ``coords`` saved in HDF5 are top-left
    native pixel coordinates (possibly negative); ``centers`` retain the cell
    locations. ``patch_size_target`` is the native crop size; when
    ``output_size`` is given, each crop is resized (bilinear) to that size,
    as HEST does when ``target_pixel_size`` differs from the slide's.
    """

    def __init__(self, image, coords, patch_size_target=32, name=None, *, padding_value=0,
                 output_size=None):
        if len(image.shape) != 3 or image.shape[2] != 3 or np.dtype(image.dtype) != np.uint8:
            raise ValueError("image must be an H x W x 3 uint8 RGB array")
        if not isinstance(patch_size_target, (int, np.integer)) or patch_size_target <= 0:
            raise ValueError("patch_size_target must be a positive integer")
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
            raise ValueError("coords must be a finite N x 2 array in (x, y) order")
        if not 0 <= padding_value <= 255 or int(padding_value) != padding_value:
            raise ValueError("padding_value must be an integer between 0 and 255")
        if output_size is not None and (not isinstance(output_size, (int, np.integer)) or output_size <= 0):
            raise ValueError("output_size must be a positive integer or None")
        self.image, self.name = image, name
        self.height, self.width = image.shape[:2]
        if ((coords < 0).any() or (coords[:, 0] >= self.width).any()
                or (coords[:, 1] >= self.height).any()):
            raise ValueError("Cell centres must fall inside the image")
        self.coords = np.floor(coords).astype(np.int64)
        self.patch_size_target = int(patch_size_target)
        self.padding_value = int(padding_value)
        self.output_size = int(output_size) if output_size is not None else self.patch_size_target

    def __len__(self):
        return len(self.coords)

    def crop(self, i):
        """Patch ``i`` as an ``output_size`` x ``output_size`` x 3 uint8 array."""
        size = self.patch_size_target
        x, y = self.coords[i]
        left, top = x - size // 2, y - size // 2
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(self.width, left + size), min(self.height, top + size)
        patch = np.full((size, size, 3), self.padding_value, dtype=np.uint8)
        patch[y0-top:y1-top, x0-left:x1-left] = _numpy(self.image[y0:y1, x0:x1, :])
        if self.output_size != size:
            from PIL import Image
            patch = np.asarray(Image.fromarray(patch).resize(
                (self.output_size, self.output_size), Image.BILINEAR))
        return patch

    def __iter__(self):
        for i, (x, y) in enumerate(self.coords):
            yield self.crop(i), int(x), int(y)

    def to_h5(self, path, barcodes=None, *, coords_only=False, image_path=None, image_key=None):
        """Atomically write HEST-compatible img/coords/barcode datasets.

        Barcodes are variable-length UTF-8 strings of shape (N, 1), shared
        with the plural alias ``barcodes``. Existing output survives failure.

        ``coords_only=True`` leaves out ``img`` and records ``image_path`` (and ``image_key`` for
        a SpatialData Zarr store) so patches are cropped from the slide when they are read; see
        ``gutdecoder.reader.patch_storage``. A sample of patches is re-read to check the source.
        """
        if coords_only and image_path is None:
            raise ValueError("coords_only=True needs image_path, the slide to read patches from")
        if not len(self):
            raise ValueError("Cannot write an empty patch dataset")
        if barcodes is None:
            barcodes = [str(i) for i in range(len(self))]
        barcodes = np.asarray(barcodes).reshape(-1).astype(str)
        if len(barcodes) != len(self) or len(set(barcodes)) != len(self):
            raise ValueError("barcodes must be unique and match the number of cells")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        size, out = self.patch_size_target, self.output_size
        with tempfile.TemporaryDirectory(prefix=".cell-patches-", dir=path.parent) as staging:
            staged = Path(staging) / path.name
            with h5py.File(staged, "w") as f:
                f.attrs.update(schema="gutdecoder.cell_centered.v1", padding_value=self.padding_value)
                if coords_only:
                    from gutdecoder.reader.patch_storage import check_images, image_attrs
                    f.attrs.update(image_attrs(image_path, image_key), patch_reader="cell_centered")
                    owner = f
                else:
                    owner = images = f.create_dataset("img", (len(self), out, out, 3), dtype="u1",
                                                      chunks=(1, out, out, 3))
                owner.attrs["patch_size_target"] = out
                owner.attrs["patch_size_native"] = size
                if self.name is not None:
                    owner.attrs["name"] = str(self.name)
                coords = f.create_dataset("coords", data=self.coords - size // 2)
                coords.attrs.update(coordinate_convention="top_left", patch_size=size,
                                    coordinate_space="native_pixels")
                f.create_dataset("centers", data=self.coords)
                f.create_dataset("barcode", data=barcodes.astype(object).reshape(-1, 1),
                                 dtype=h5py.string_dtype("utf-8"))
                f["barcodes"] = f["barcode"]
                if not coords_only:
                    for i, (patch, _, _) in enumerate(self):
                        images[i] = patch
            if coords_only:
                check_images(staged, self.crop, n=16)
            staged.replace(path)
        return path
