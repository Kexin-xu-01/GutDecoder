"""Coords-only patch files must give the same patches as files that store images."""
import json
import pickle
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gutdecoder.reader import patch_storage
from gutdecoder.reader.cell_patching import CellCenteredPatcher
from gutdecoder.reader.patch_storage import CoordsPatchDataset, PatchImages, drop_images, has_images
from gutdecoder.utils.artifacts import patch_is_complete

IMAGE = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
CENTRES = [[0, 0], [49, 39], [20, 10], [7, 33]]
BARCODES = ["a", "long-β-cell", "c", "d"]


class ArraySlide:
    """Image array with the ``close`` method of ``SlideRegionArray``."""

    def __init__(self, array):
        self.array, self.shape, self.dtype = array, array.shape, array.dtype

    def __getitem__(self, key):
        return self.array[key]

    def close(self):
        pass


@pytest.fixture
def slide(tmp_path, monkeypatch):
    """A sample folder whose 'slide' is a .npy file, opened in place of a TIFF."""
    from gutdecoder.reader import xenium_cells
    path = tmp_path / "sample" / "aligned_fullres_HE.tif"
    path.parent.mkdir()
    with open(path, "wb") as f:
        np.save(f, IMAGE)
    monkeypatch.setattr(xenium_cells, "open_he_image", lambda p: ArraySlide(np.load(p)))
    return path


def _both_files(slide, size=8):
    patcher = CellCenteredPatcher(IMAGE, CENTRES, size, name="s", padding_value=3)
    folder = slide.parent / "patches"
    return (patcher.to_h5(folder / "full.h5", BARCODES),
            patcher.to_h5(folder / "coords.h5", BARCODES, coords_only=True, image_path=slide))


def _assert_same_patches(full, coords):
    assert has_images(full) and not has_images(coords)
    with PatchImages(full) as a, PatchImages(coords) as b:
        assert a.shape == b.shape
        for i in range(len(a)):
            np.testing.assert_array_equal(a[i], b[i])
    with h5py.File(full, "r") as a, h5py.File(coords, "r") as b:
        assert "img" not in b
        np.testing.assert_array_equal(a["coords"][:], b["coords"][:])
        assert list(a["barcode"][:].ravel()) == list(b["barcode"][:].ravel())


def test_default_still_stores_images(slide):
    full, _ = _both_files(slide)
    with h5py.File(full, "r") as f:
        assert f["img"].shape == (4, 8, 8, 3)
        assert "storage" not in f.attrs


def test_cell_centred_coords_only_gives_identical_patches(slide):
    _assert_same_patches(*_both_files(slide))


def test_dataset_items_and_worker_pickling(slide):
    _, coords = _both_files(slide)
    dataset = CoordsPatchDataset(coords)
    dataset[0]  # opens the slide
    copy = pickle.loads(pickle.dumps(dataset))
    assert copy.images._read is None and len(copy) == 4
    item = copy[1]
    assert set(item) == {"imgs", "coords", "barcodes"} and item["barcodes"] == "long-β-cell"
    np.testing.assert_array_equal(item["coords"], [45, 35])
    np.testing.assert_array_equal(item["imgs"], dataset[1]["imgs"])


def test_wrong_source_image_is_rejected_before_writing(slide):
    out = slide.parent / "patches" / "wrong.h5"
    patcher = CellCenteredPatcher(255 - IMAGE, CENTRES, 8)
    with pytest.raises(ValueError, match="differs"):
        patcher.to_h5(out, BARCODES, coords_only=True, image_path=slide)
    assert not out.exists()
    with pytest.raises(ValueError, match="image_path"):
        patcher.to_h5(out, BARCODES, coords_only=True)


def test_missing_or_replaced_slide_is_an_error(slide):
    _, coords = _both_files(slide)
    with open(slide, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="changed"):
        PatchImages(coords)[0]
    slide.unlink()
    with pytest.raises(FileNotFoundError, match="slide is missing"):
        PatchImages(coords)[0]


def test_completion_check(slide):
    full, coords = _both_files(slide)
    settings = {"target_patch_size": 8, "target_pixel_size": 0.5}
    assert patch_is_complete(full, settings) and patch_is_complete(coords, settings)
    assert patch_is_complete(full, settings, require_images=True)
    assert not patch_is_complete(coords, settings, require_images=True)
    assert not patch_is_complete(coords, {**settings, "target_patch_size": 9})


def test_drop_images_from_cell_centred_file(slide):
    full, _ = _both_files(slide)
    out = drop_images(full, slide.parent / "converted.h5")
    _assert_same_patches(full, out)
    # One differing pixel anywhere keeps the original file.
    with h5py.File(full, "r+") as f:
        patch = f["img"][2]
        patch[0, 0, 0] ^= 1
        f["img"][2] = patch
    before = full.read_bytes()
    with pytest.raises(ValueError, match="differs"):
        drop_images(full)
    assert full.read_bytes() == before


class FakeWSI:
    """Stands in for the HEST/TRIDENT slide: nearest-neighbour patches at top-left coords."""

    def create_patcher(self, size, src, dst, mask=None, custom_coords=None):
        step = int(round(dst / src))
        return [(IMAGE[y:y + size * step:step, x:x + size * step:step], x, y) for x, y in custom_coords]


@pytest.fixture
def hest_file(slide, monkeypatch):
    from gutdecoder.wrappers import _common
    monkeypatch.setattr(_common, "load_hest_sample", lambda d: SimpleNamespace(wsi=FakeWSI(), pixel_size=0.25))
    coords = np.array([[0, 0], [10, 5], [30, 20]])
    path = slide.parent / "patches" / "ROI1.h5"
    path.parent.mkdir(exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("img", data=np.stack([t for t, _, _ in FakeWSI().create_patcher(6, 0.25, 0.5, None, coords)]))
        f.create_dataset("coords", data=coords)
        f.create_dataset("barcode", data=np.array([b"x", b"y", b"z"]).reshape(-1, 1))
    return path


def test_drop_images_from_hest_file(hest_file):
    with pytest.raises(ValueError, match="target pixel size"):
        drop_images(hest_file)
    hest_file.with_suffix(".complete.json").write_text(json.dumps({"settings": {"target_pixel_size": 0.5}}))
    out = drop_images(hest_file, hest_file.parent / "coords.h5")
    _assert_same_patches(hest_file, out)
    # In place, through the command line.
    patch_storage.main([str(hest_file), "--in-place"])
    assert not has_images(hest_file)


def test_patching_wrapper_coords_only(slide, hest_file, monkeypatch):
    from gutdecoder.wrappers import patching_wrapper
    source = hest_file.rename(slide.parent / "source.h5")

    def dump_patches(patch_save_dir, name, **kwargs):
        with open(f"{patch_save_dir}/{name}.h5", "wb") as f:
            f.write(source.read_bytes())

    sample = SimpleNamespace(wsi=FakeWSI(), pixel_size=0.25, dump_patches=dump_patches)
    monkeypatch.setattr(patching_wrapper, "load_hest_sample", lambda d: sample)
    root, out = slide.parent.parent, slide.parent / "patches" / "sample.h5"
    kwargs = dict(ids=["sample"], target_patch_size=6, target_pixel_size=0.5, verbose=0)

    patching_wrapper.patch_hest_samples(root, **kwargs)  # default: coords-only
    _assert_same_patches(source, out)
    before = out.stat().st_mtime_ns
    patching_wrapper.patch_hest_samples(root, **kwargs)  # a rerun does not bring the images back
    assert not has_images(out) and out.stat().st_mtime_ns == before
    with h5py.File(out, "r+") as f:  # as if the slide had been replaced by one of another size
        f.attrs["image_size_bytes"] = int(f.attrs["image_size_bytes"]) + 1
    patching_wrapper.patch_hest_samples(root, **kwargs)
    _assert_same_patches(source, out)  # patched again
    patching_wrapper.patch_hest_samples(root, coords_only=False, **kwargs)  # images only on request
    assert has_images(out)
    patching_wrapper.patch_hest_samples(root, coords_only=True, **kwargs)  # complete, so skipped
    assert has_images(out)


def test_embeddings_are_identical(slide, tmp_path):
    torch = pytest.importorskip("torch")
    from gutdecoder.bench.benchmark import _extract_sample_embeddings

    class Encoder(torch.nn.Module):
        precision = torch.float32

        @staticmethod
        def eval_transforms(image):
            return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255

        def forward(self, images):
            return images.flatten(1)

    args = SimpleNamespace(batch_size=3, num_workers=0)
    outputs = []
    for path in _both_files(slide):
        out = tmp_path / f"emb_{path.name}"
        _extract_sample_embeddings(str(path), str(out), Encoder(), args, "cpu")
        with h5py.File(out, "r") as f:
            outputs.append({k: f[k][:] for k in f})
    stored, lazy = outputs
    assert stored.keys() == lazy.keys()
    for key in stored:
        assert stored[key].dtype == lazy[key].dtype
        np.testing.assert_array_equal(stored[key], lazy[key])
