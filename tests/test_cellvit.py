"""CellViT nuclei: the way through HEST with a stand-in for the network, and nuclei per called group."""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gutdecoder.inference.he_slides import nuclei_in_groups


def test_nuclei_are_counted_in_the_group_that_holds_them():
    # Points at (i + .5) * 10 um, 0.5 um per pixel: point 0 covers 0-20 px, point 1 20-40 px, point 5 100-120 px.
    points = pd.DataFrame({"x_px": [10., 30., 110., 210.], "y_px": 10., "group": [0, 0, 1, -1]})
    groups = pd.DataFrame({"niche": ["neuron", "glia", "neuron"], "points": [2, 1, 1]})
    nuclei = pd.DataFrame({"x_px": [1, 19.9, 39.9, 40.1, 105, 205], "y_px": 5., "area_um2": [10., 20, 60, 99, 30, 99],
                           "class": ["Connective", "Connective", "Epithelial", "Dead", "Connective", "Dead"]})
    out = nuclei_in_groups(groups, points, nuclei, mpp=.5, step_um=10)
    assert out["nuclei"].tolist() == [3, 1, 0] and out["median_nucleus_um2"].tolist()[:2] == [20, 30]
    assert out["largest_nucleus_um2"].iloc[0] == 60 and np.isnan(out["largest_nucleus_um2"].iloc[2])
    assert out["nuclei_connective"].tolist() == [2, 1, 0] and out["nuclei_epithelial"].tolist() == [1, 0, 0]
    assert nuclei_in_groups(groups, points, nuclei.iloc[:0], .5, 10)["nuclei"].tolist() == [0, 0, 0]
    assert len(nuclei_in_groups(groups.iloc[:0], points.iloc[:0], nuclei, .5, 10)) == 0
    with pytest.raises(ValueError, match="predict again"):
        nuclei_in_groups(groups, points.drop(columns="group"), nuclei, .5, 10)


def _slide(path, mpp, size=1600, n=300):
    """Pink slide with dark blue nuclei of 3 um radius; returns their centres in pixels."""
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(0)
    image = np.full((size, size, 3), [230, 170, 200], np.uint8)
    xy = rng.uniform(80, size - 80, (n, 2))
    yy, xx = np.mgrid[:size, :size]
    for x, y in xy:
        x0, y0 = int(x) - 30, int(y) - 30
        part = np.s_[y0:y0 + 60, x0:x0 + 60]
        image[part][(xx[part] - x) ** 2 + (yy[part] - y) ** 2 <= (3 / mpp) ** 2] = [70, 50, 130]
    tifffile.imwrite(path, image, photometric="rgb", tile=(256, 256), resolution=(1e4 / mpp, 1e4 / mpp), resolutionunit="CENTIMETER")
    return xy


def _fake_cellvit(monkeypatch, find):
    """``cellvit_light`` that takes HEST's settings and command line, and writes the nuclei ``find(slide)`` returns."""
    yaml, seen = pytest.importorskip("yaml"), {}

    def run_preprocessing(config):
        seen["config"] = yaml.safe_load(Path(config).read_text())
        (Path(seen["config"]["output_path"]) / "patched").mkdir(parents=True)

    def segment_cells():
        seen["args"] = args = dict(zip(sys.argv[1:], sys.argv[2:]))
        out = Path(args["--patched_slide_path"]) / "cell_detection"
        out.mkdir()
        squares = [[[[x - 5, y - 5], [x + 5, y - 5], [x + 5, y + 5], [x - 5, y + 5], [x - 5, y - 5]]] for x, y in find(args["--wsi_path"])]
        (out / "cells.geojson").write_text(json.dumps([
            {"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": part},
             "properties": {"objectType": "annotation", "classification": {"name": name, "color": [0, 0, 0]}}}
            for name, part in (("Connective", squares[::2]), ("Epithelial", squares[1::2]))]))
    monkeypatch.setitem(sys.modules, "cellvit_light", types.SimpleNamespace(run_preprocessing=run_preprocessing, segment_cells=segment_cells))
    return seen


@pytest.fixture
def weights(tmp_path):
    (tmp_path / "w.pth").write_text("x")
    return tmp_path / "w.pth"


def _sorted(xy):
    return xy[np.lexsort(np.asarray(xy).T)]


def test_a_tiff_goes_through_hest_as_it_is(tmp_path, monkeypatch, weights):
    pytest.importorskip("hest.segmentation.cell_segmenters")
    gpd = pytest.importorskip("geopandas")
    from gutdecoder.wrappers.cellvit_wrapper import segment_nuclei
    xy = _slide(tmp_path / "a slide.tif", .25)
    seen, before = _fake_cellvit(monkeypatch, lambda slide: xy), (list(sys.argv), os.getcwd())
    info = segment_nuclei(tmp_path / "a slide.tif", tmp_path / "out" / "nuclei.parquet", weights, tmp_path / "work", name="a", mpp=.25)
    assert (sys.argv, os.getcwd()) == before
    assert seen["config"]["wsi_properties"]["slide_mpp"] == .25 and seen["args"]["--model"] == str(weights)
    cells = gpd.read_parquet(tmp_path / "out" / "nuclei.parquet")
    np.testing.assert_allclose(_sorted(cells[["x_px", "y_px"]].to_numpy()), _sorted(xy))
    np.testing.assert_allclose(cells["area_um2"], 100 * .25 ** 2)
    assert info["nuclei"] == 300 and info["classes"] == {"Connective": 150, "Epithelial": 150} and not info["converted"]
    assert info["on_dark_spots"] > .95 and not any((tmp_path / "work").iterdir())


def test_nuclei_in_the_wrong_place_are_an_error(tmp_path, monkeypatch, weights):
    pytest.importorskip("hest.segmentation.cell_segmenters")
    from gutdecoder.wrappers.cellvit_wrapper import segment_nuclei
    xy = _slide(tmp_path / "a.tif", .25)
    _fake_cellvit(monkeypatch, lambda slide: xy * .88)  # as if they were in pixels of a rescaled image
    with pytest.raises(ValueError, match="do not match the slide"):
        segment_nuclei(tmp_path / "a.tif", tmp_path / "nuclei.parquet", weights, tmp_path / "work", mpp=.25)
    assert not (tmp_path / "nuclei.parquet").exists()


def test_other_formats_are_converted_and_scaled_back(tmp_path, monkeypatch, weights):
    pytest.importorskip("hest.segmentation.cell_segmenters")
    openslide = pytest.importorskip("openslide")
    try:
        import pyvips  # noqa: F401
    except Exception as exc:
        pytest.skip(f"pyvips: {exc}")
    from gutdecoder.wrappers import cellvit_wrapper as w
    xy = _slide(tmp_path / "a.tif", .125)  # finer than CellViT needs, so the copy has other pixels than the slide
    monkeypatch.setattr(openslide.OpenSlide, "detect_format", staticmethod(lambda path: None))
    ratio = []

    def find(slide):
        with openslide.OpenSlide(slide) as copy:
            ratio.append(1600 / copy.dimensions[0])
        return xy / ratio[0]
    _fake_cellvit(monkeypatch, find)
    info = w.segment_nuclei(tmp_path / "a.tif", tmp_path / "nuclei.parquet", weights, tmp_path / "work", mpp=.125)
    cells = pd.read_parquet(tmp_path / "nuclei.parquet", columns=["x_px", "y_px", "area_um2"])
    np.testing.assert_allclose(_sorted(cells[["x_px", "y_px"]].to_numpy()), _sorted(xy), atol=1e-6)
    np.testing.assert_allclose(cells["area_um2"], (10 * ratio[0] * .125) ** 2)
    assert info["converted"] and info["on_dark_spots"] > .95


def test_missing_weights_say_how_to_get_them(tmp_path):
    from gutdecoder.wrappers.cellvit_wrapper import segment_nuclei
    with pytest.raises(FileNotFoundError, match="gdown"):
        segment_nuclei(tmp_path / "a.tif", tmp_path / "o.parquet", tmp_path / "none.pth", tmp_path)
