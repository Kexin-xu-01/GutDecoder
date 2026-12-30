"""H&E-only pipeline: grid points, scan, slide table, and one run from synthetic slides to called ganglia."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gutdecoder.bench.he_niche import (compare, contains_ens, fit_models, nearest_values, score_group_sizes,
                                       true_group_table)
from gutdecoder.inference.he_slides import (block_of, choose_model, match_files, points_in_tiles, read_slide_table,
                                            slide_metrics, slide_status, tissue_tiles)
from gutdecoder.reader.grid_points import (label_points, lattice_centres, make_grid_datasets, point_indices, point_names,
                                           reading_order)
from gutdecoder.reader.sample_meta import patient_key

NEURON_NAME, GLIA_NAME = "Neuron niche", "Glia niche"


def test_points_keep_their_place_and_take_the_nearest_label():
    ij = np.array([[0, 3], [12, 7]])
    assert point_indices(point_names(ij)).tolist() == ij.tolist()
    points, labels = label_points([[105, 105], [305, 105]], ["N", None], 10, label_um=12, tissue_um=30)
    at = {tuple(p): v for p, v in zip(points.tolist(), labels)}
    assert at[10, 10] == "N" and at[12, 10] == "Other" and at[30, 10] is None and (20, 10) not in at
    order = reading_order(np.array([[5000, 0], [10, 10], [5000, 10], [20, 10]]))
    assert order.tolist() == [1, 3, 0, 2]


def test_tile_labels_count_ens_in_the_square():
    ij = np.stack(np.meshgrid(np.arange(9), np.arange(9), indexing="ij"), -1).reshape(-1, 2)
    ens = (ij == [4, 4]).all(axis=1) | (ij == [4, 5]).all(axis=1)
    near = np.abs(ij - [4, 4]).max(axis=1) <= 2
    np.testing.assert_array_equal(contains_ens(ij, ens, 2, 1), near | (np.abs(ij - [4, 5]).max(axis=1) <= 2))
    np.testing.assert_array_equal(contains_ens(ij, ens, 2, 2), near & (np.abs(ij - [4, 5]).max(axis=1) <= 2))


def test_values_come_from_near_points_only():
    out = nearest_values(np.array([[0, 0], [50, 0.]]), np.array([[3, 0], [9, 0.]]), [1, 0], 5, 2)
    assert out.tolist() == [1, 2]
    assert nearest_values(np.zeros((2, 2)), np.empty((0, 2)), np.empty((0, 3)), 5, [0., 0., 1.]).tolist() == [[0, 0, 1]] * 2


def test_touching_tiles_share_no_points_and_leave_no_gap():
    ij = points_in_tiles([[56, 56], [168, 56]], 56, 14)
    assert len(ij) == 16 * 8 and ij.max(axis=0).tolist() == [15, 7]
    assert not len(points_in_tiles(np.empty((0, 2)), 56, 14))
    xy = lattice_centres(points_in_tiles([[100, 100]], 20, 10), 10)
    assert (np.abs(xy - 100) <= 20).all()


def test_tissue_is_coloured():
    image = np.full((1000, 1200, 3), 245, np.uint8)
    image[200:400, 300:600] = [220, 150, 190]
    xy = tissue_tiles(image, 100)
    assert len(xy) == 6 and (xy[:, 0] > 300).all() and (xy[:, 0] < 600).all()


@pytest.mark.parametrize("text, status", [
    ("Aganglionic", "aganglionic"), ("a-ganglionic bowel", "aganglionic"), ("ganglionic", "ganglionic"),
    ("Transition zone", "transition"), ("ganglionic / transition", None), ("hypoganglionic", None), (np.nan, None)])
def test_status_is_read_from_text(text, status):
    assert slide_status(text) == status


@pytest.mark.parametrize("text, key", [
    ("4875/25", "4875/25"), ("4875_25_A", "4875/25"), ("4875_25_01", "4875/25"), ("SLIDE1_4875_25_F", "4875/25"),
    ("1208 21  C - 2025-06-16 11.38.46", "1208/21"), ("H011 - 2025-06-16", "H011 - 2025-06-16"), ("H011", "H011"), (None, None)])
def test_patient_numbers_agree_between_spellings(text, key):
    assert patient_key(text) == key


def test_scans_with_one_name_stay_separate():
    files = {"ndpi": {"4875_25_a": Path("4875_25_A.ndpi"), "1_24_b": Path("1_24_B.tiff")},
             "czi": {"4875_25_a": Path("4875_25_A.czi"), "1_24_b": Path("1_24_B.czi"), "7_22_c_2024": Path("7_22_C 2024.czi")}}
    assert list(match_files("4875/25 A", files)) == ["ndpi", "czi"]
    assert match_files("4875_25_A.czi", files) == {"czi": Path("4875_25_A.czi")}
    assert list(match_files("1_24_B.ndpi", files)) == ["ndpi", "czi"]  # converted to TIFF: the suffix matches no file
    assert list(match_files("7_22_C", files)) == ["czi"] and match_files("9_9", files) == {}
    assert list(match_files("4875_24_A", files, {"4875_24_a": "4875_25_a"})) == ["ndpi", "czi"]


def test_slide_table_finds_its_columns(tmp_path):
    sources = {k: {"slides": str(tmp_path / k)} for k in ("ndpi", "czi")}
    for f in ("ndpi/4875_25_A.ndpi", "czi/4875_24_A.czi", "czi/1111_20_B - 2024-01-02.czi"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_text("x")
    table = tmp_path / "t.csv"
    rows = {"Block": ["4875/25 A", "1111_20_B", "9_9"], "Type": ["Aganglionic", "Ganglionic", "Transition"], "n": [1, 2, 3]}
    pd.DataFrame(rows).to_csv(table, index=False)
    out = read_slide_table(table, sources, same_slide={"4875_24_A": "4875_25_A"})
    assert out["slide_id"].tolist() == ["4875_25_a_ndpi", "4875_25_a_czi", "1111_20_b_czi", "9_9"]
    assert out["path"].map(lambda p: p and p.name).tolist() == ["4875_25_A.ndpi", "4875_24_A.czi", "1111_20_B - 2024-01-02.czi", None]
    assert out["status"].tolist() == ["aganglionic", "aganglionic", "ganglionic", "transition"]
    assert out["patient"].tolist()[:3] == ["4875/25", "4875/25", "1111/20"] and pd.isna(out["patient"].iloc[3])
    with pytest.raises(ValueError, match="no column"):
        read_slide_table(table, sources, {"status": "nope"})
    pd.DataFrame({k: v + v[:1] for k, v in rows.items()}).to_csv(table, index=False)
    assert read_slide_table(table, sources)["slide_id"].is_unique  # the same line twice is harmless
    pd.DataFrame({**rows, "Block": ["4875/25 A", "4875_25_A", "9_9"]}).to_csv(table, index=False)
    with pytest.raises(ValueError, match="more than once"):
        read_slide_table(table, sources)


def test_tiles_come_from_the_run_that_fits_the_image(tmp_path):
    import h5py
    from gutdecoder.inference.he_slides import _trident_tiles
    for run, height in (("other", 999), ("right", 2000)):
        for folder in ("patches", "features_enc"):
            (tmp_path / run / folder).mkdir(parents=True)
        with h5py.File(tmp_path / run / "patches" / "s_patches.h5", "w") as f:
            f["coords"] = np.array([[0, 0], [448, 0]])
            f["coords"].attrs.update(patch_size_level0=448, level0_height=height, level0_width=3000)
        with h5py.File(tmp_path / run / "features_enc" / "s.h5", "w") as f:
            f["coords"], f["features"] = np.array([[0, 0], [448, 0]]), np.ones((2, 4))
    image = np.empty((2000, 3000, 3), np.uint8)
    tiles, size, saved = _trident_tiles([tmp_path / "other", tmp_path / "right"], tmp_path / "s.ndpi", "enc", image, .25)
    assert tiles.tolist() == [[224, 224], [672, 224]] and size == 448 and saved.shape == (2, 4)
    assert _trident_tiles([tmp_path / "other"], tmp_path / "s.ndpi", "enc", image, .25) is None


def test_a_training_patient_never_gets_a_model_that_saw_them(tmp_path):
    (tmp_path / "models.json").write_text(json.dumps({"all": "all.pkl", "4875/25": "without_4875_25.pkl"}))
    assert choose_model(tmp_path, "4875/25").name == "without_4875_25.pkl"
    assert choose_model(tmp_path, "1111/20").name == "all.pkl"
    assert choose_model(tmp_path, "4875/25", all_patients=True).name == "all.pkl"  # only if asked for
    with pytest.raises(ValueError, match="4875/25 is"):
        choose_model(tmp_path, "4875/24")
    with pytest.raises(ValueError, match="Patient unknown"):
        choose_model(tmp_path, None)


def test_slides_of_training_patients_are_reported_apart():
    done = pd.DataFrame({"slide_id": list("abcdef"), "block": list("abcdef"), "source": "czi", "tissue_cm2": 1.0,
                         "status": ["ganglionic", "aganglionic", "transition"] * 2, "in_training": [False] * 3 + [True] * 3})
    sizes = {"a": [30, 2], "b": [2], "c": [12], "d": [40, 40, 1], "e": [], "f": [15]}
    groups = {s: pd.DataFrame({"niche": "neuron", "points": v, "area_um2": [200.0 * p for p in v]}) for s, v in sizes.items()}
    xenium = {"d": (1e8, np.array([40, 35])), "e": (1e8, np.array([], int)), "f": (1e8, np.array([12]))}
    out = slide_metrics(done, groups, xenium, [1, 10], lambda k: k).query("source == 'both'").set_index(["patients", "min_cells"])
    assert out.loc[("new", 1), "aganglionic_called"] == 1 and out.loc[("new", 10), "aganglionic_called"] == 0
    assert out.loc[("new", 10), "auroc_groups_cm2"] == 1 and out.loc[("new", 10), "transition_called"] == 1
    assert out["with_xenium"].tolist() == [3, 3, 0, 0] and out.loc[("in training", 10), "pearson_groups"] == pytest.approx(1)
    assert np.isnan(out.loc[("new", 10), "pearson_groups"])


def test_small_groups_are_dropped():
    line = lambda n, x: [(x + 10 * i, 0) for i in range(n)]
    truth = pd.DataFrame(line(12, 0) + line(3, 1000), columns=["x_um", "y_um"]).assign(sample_id="a", y=[0] * 12 + [2] * 3, call=0)
    free = pd.DataFrame(line(4, 0), columns=["x_um", "y_um"]).assign(sample_id="b", y=2, call=0)
    one, ten, many = score_group_sizes(pd.concat([truth, free], ignore_index=True), [1, 10, 20])
    assert one["recall"] == 1 and one["precision"] == pytest.approx(12 / 19) and one["false_in_free"] == 4 and one["free_rois_called"] == 1
    assert ten["recall"] == ten["precision"] == 1 and ten["free_rois_called"] == 0 and ten["ganglia_found"] == 1
    assert many["recall"] == 0 and np.isnan(many["precision"])
    table = true_group_table({"a": (truth[["x_um", "y_um"]].to_numpy(), truth["y"].to_numpy())}, {"a": "p"}, [10, 20])
    assert table["smallest"].tolist() == [12, 12] and table["cells_kept"].tolist() == [1, 0]


@pytest.mark.parametrize("code, block", [("SLIDE1_4875_25_E_long_piece", "4875_25_e"), ("SLIDE2_24285_23_C_left", "24285_23_c"),
                                         ("SLIDE1_SAO_2", None), (np.nan, None)])
def test_block_is_read_from_the_xenium_name(code, block):
    assert block_of(code) == block


def test_czi_regions_equal_the_whole_image():
    from gutdecoder.reader.xenium_cells import _CziSlide
    da = pytest.importorskip("dask.array")
    from functools import lru_cache
    image = np.random.default_rng(0).integers(0, 255, (50, 70, 3), dtype=np.uint8)
    slide = _CziSlide.__new__(_CziSlide)
    slide.array, slide.block, slide.dimensions = da.from_array(image, chunks=(20, 20, 3)), 16, (70, 50)
    slide._decode = lru_cache(maxsize=2)(slide._read_block)
    for x, y, w, h in [(0, 0, 70, 50), (15, 15, 2, 2), (33, 17, 37, 33), (5, 40, 20, 10)]:
        np.testing.assert_array_equal(slide.read_region((x, y), 0, (w, h)), image[y:y + h, x:x + w])


# ---------------------------------------------------------------- slides to ganglia

def _slide(path, neurons, glia, seed):
    """1 um/px slide with pink tissue, purple neuron niches and blue glia niches; returns cells and their labels."""
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("tiffslide")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:1120, :1120]
    image = np.full((1120, 1120, 3), [225, 170, 200], float)
    cells = np.stack(np.meshgrid(np.arange(15, 1110, 11), np.arange(15, 1110, 11)), -1).reshape(-1, 2) + rng.uniform(-3, 3, (10000, 2))
    labels = np.full(len(cells), "Muscle", dtype=object)
    for spots, colour, name in ((neurons, [120, 50, 130], NEURON_NAME), (glia, [90, 110, 200], GLIA_NAME)):
        for x, y in spots:
            image[(xx - x) ** 2 + (yy - y) ** 2 <= 50 ** 2] = colour
            labels[((cells - [x, y]) ** 2).sum(axis=1) <= 50 ** 2] = name
    image = np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    tifffile.imwrite(path, image, photometric="rgb", tile=(256, 256))
    return cells, labels


def _encoder():
    torch = pytest.importorskip("torch")

    class Quadrants(torch.nn.Module):
        """Mean colour of the patch, of its centre and of 4 x 4 fields."""
        precision = torch.float32

        @staticmethod
        def eval_transforms(img):
            return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255

        def forward(self, x):
            n = x.shape[-1]
            fields = torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)
            return torch.cat([x.mean(dim=(2, 3)), x[..., n // 4:-(n // 4), n // 4:-(n // 4)].mean(dim=(2, 3)), fields], 1)
    return Quadrants()


def test_from_slides_to_ganglia(tmp_path):
    import anndata as ad
    import joblib
    import torch
    from gutdecoder.bench.classification import _ensure_embeddings
    from gutdecoder.inference.he_slides import _Embedder, predict_slide
    from gutdecoder.reader.cell_patching import CellCenteredPatcher
    from gutdecoder.reader.xenium_cells import open_he_image
    from gutdecoder.utils.split_plan import write_plan

    # Two patients with three samples each; the third has glia only.
    layout = {"a1": ([(250, 250), (800, 300)], [(600, 800)]), "a2": ([(400, 700)], [(800, 250), (250, 200)]), "a3": ([], [(500, 500)]),
              "b1": ([(300, 800), (850, 850)], [(500, 300)]), "b2": ([(700, 500)], [(250, 850)]), "b3": ([], [(300, 300), (800, 700)])}
    dirs = [tmp_path / "data" / "large", tmp_path / "data" / "small"]
    for k, (s, (neurons, glia)) in enumerate(layout.items()):
        xy, labels = _slide(tmp_path / f"{s}.tif", neurons, glia, k)
        codes = [f"c{i}" for i in range(len(xy))]
        for d, native, size in zip(dirs, (112, 28), (28, 14)):
            image = open_he_image(tmp_path / f"{s}.tif")
            CellCenteredPatcher(image, xy, native, output_size=size).to_h5(d / "patches" / f"{s}.h5", codes, coords_only=True,
                                                                         image_path=tmp_path / f"{s}.tif")
            image.close()
            (d / "adata").mkdir(parents=True, exist_ok=True)
            ad.AnnData(np.zeros((len(xy), 1), np.float32), obs=pd.DataFrame({"cell_type": labels.astype(str)}, index=codes)
                       ).write_h5ad(d / "adata" / f"{s}.h5ad")
    write_plan(dirs[0] / "splits", [(["a1", "a2", "a3"], ["b1", "b2", "b3"]), (["b1", "b2", "b3"], ["a1", "a2", "a3"])])

    cfg = {"cell_datasets": [str(d) for d in dirs], "grid_root": str(tmp_path / "data"), "step_um": 14, "embed_dir": str(tmp_path / "emb"),
           "encoder": "enc", "neuron": NEURON_NAME, "glia": GLIA_NAME, "results_dir": str(tmp_path / "results"),
           "patients": {s: "4875/25" if s[0] == "a" else "24285/23" for s in layout},
           "settings": {"grid": {"scan": False, "datasets": ["large", "small"]}, "scan": {"scan": True, "datasets": ["large", "small"]},
                        "cells": {"scan": False, "train_on": "cells", "datasets": ["large", "small"]},
                        "coarse": {"scan": True, "every": 2, "link_um": 42, "datasets": ["large", "small"]}},
           "scan_recall": 0.9,  # so few tiles that a single one scored too low would otherwise set the cut-off
           "final_setting": "scan", "models_dir": str(tmp_path / "models")}
    grids = make_grid_datasets(cfg["cell_datasets"], cfg["grid_root"], step_um=14)
    for g in [*grids, *dirs]:
        _ensure_embeddings([(s, f"patches/{s}.h5") for s in layout], g, tmp_path / "emb" / g.name / "enc", "enc", None, _encoder(),
                           torch.device("cpu"), 256, 0, False)

    _, table = compare(cfg)
    assert table["setting"].tolist() == [s for s in cfg["settings"] for _ in range(2)]
    assert (table["ganglia"] == 3).all() and (table["ganglia_found"] == 3).all()
    assert (table["free_rois_called"] == 0).all() and (table["recall"] > .6).all() and (table["precision"] > .6).all()
    scanned = table[table["setting"].isin(["scan", "coarse"])]
    assert (scanned["points_checked"] < .7).all() and (scanned["ens_kept_by_scan"] > .9).all()

    models = fit_models(cfg)
    bundle = joblib.load(choose_model(models, "4875/25"))
    assert bundle["model"].training_patients == ["24285/23"] and bundle["sizes"] == {"large": (112.0, 28), "small": (28.0, 14)}
    assert joblib.load(choose_model(models, "1/1"))["model"].training_patients == ["24285/23", "4875/25"]

    embed = _Embedder(tmp_path / "work", "enc", None, num_workers=0, custom_encoder=_encoder())
    embed.device = torch.device("cpu")
    for s, n in (("a1", 2), ("a3", 0)):
        result = predict_slide(s, tmp_path / f"{s}.tif", bundle, embed, tmp_path / "out" / s, mpp=1.0)
        assert result["neuron_ganglia"] == n and result["tiles"] == 100 and 0 < result["tiles_kept"] < 70
        assert result["model_without"] == "4875/25"
    ganglia = pd.read_csv(tmp_path / "out" / "a1" / "ganglia.csv").query("niche == 'neuron' and counted").sort_values("x_px")
    np.testing.assert_allclose(ganglia[["x_px", "y_px"]], [[250, 250], [800, 300]], atol=20)
    assert {p.name for p in (tmp_path / "out" / "a1").iterdir()} == {"points.csv.gz", "ganglia.csv", "ganglia.geojson",
                                                                    "overview.png", "result.json"}
    points = pd.read_csv(tmp_path / "out" / "a1" / "points.csv.gz")
    every = pd.read_csv(tmp_path / "out" / "a1" / "ganglia.csv")
    assert points.loc[points["group"] >= 0, "group"].value_counts().sort_index().tolist() == every["points"].tolist()
    assert (points["group"] >= 0).equals(points["call"] != "other")

    # One nucleus in the middle of every point: as many nuclei as points in each group.
    from gutdecoder.inference.he_slides import _count_nuclei
    pytest.importorskip("pyarrow")
    points[["x_px", "y_px"]].assign(area_um2=30.0, **{"class": "Connective"}).to_parquet(tmp_path / "out" / "a1" / "nuclei.parquet")
    done = pd.DataFrame([json.loads((tmp_path / "out" / s / "result.json").read_text()) for s in ("a1", "a3")])
    groups, per_slide = _count_nuclei(tmp_path / "out", done)
    assert list(groups) == ["a1"] and groups["a1"]["nuclei"].tolist() == every["points"].tolist()
    assert per_slide["nuclei"].tolist() == [len(points)]

    from gutdecoder.vis.he_niche import plot_blocks
    slides = pd.DataFrame({"slide_id": ["a1"], "block": ["block"], "status": ["ganglionic"], "path": [str(tmp_path / "a1.tif")]})
    plot_blocks(cfg, {"block": ["a1", "a2"], "other": ["b1"]}, slides, tmp_path / "out", tmp_path / "plots", examples=2, example_um=200)
    assert {p.name for p in (tmp_path / "plots").iterdir()} == {"block_sections.png", "block_ganglia.png"}
