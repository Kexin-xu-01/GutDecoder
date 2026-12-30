"""Find neuron-containing and glia-only ENS on H&E slides without transcriptomics.

Uses the models of ``python -m gutdecoder.bench.he_niche fit`` and the same config (section ``slides``):

    python -m gutdecoder.inference.he_slides check   --config c.yaml              # slides, labels, patients, tiles found
    python -m gutdecoder.inference.he_slides predict --config c.yaml --shard 0/4  # GPU; finished slides are skipped
    python -m gutdecoder.inference.he_slides nuclei  --config c.yaml --shard 0/4  # GPU, optional: CellViT nuclei
    python -m gutdecoder.inference.he_slides summary --config c.yaml              # calls against slide labels and Xenium
    python -m gutdecoder.inference.he_slides plot    --config c.yaml              # next to Xenium sections of the same block

A slide of a patient who is in the training data is scored by the model fitted without that patient, or by the model of all
patients (``training_patients: all``); ``summary`` reports training patients and new patients apart. Slide labels
(ganglionic / transition / aganglionic) are read by ``check`` and ``summary`` only, never by ``predict``.

Written per slide to ``<output_dir>/<slide>/``: ``points.csv.gz`` (points checked), ``ganglia.csv`` (groups of all sizes),
``ganglia.geojson`` (the same for QuPath, in full-resolution pixels), ``overview.png`` and ``result.json``.

``nuclei`` (section ``slides.nuclei``) segments the slides with CellViT into ``nuclei.parquet``. It does not change any call and
can run before, after or next to ``predict``. ``summary`` then counts the nuclei in each group (``ganglia_nuclei.csv``) and
repeats its table with group sizes in nuclei instead of area / 200 um2 (``metrics_nuclei.csv``). Settings:

    slides:
      nuclei:
        weights: /path/to/CellViT-SAM-H-x40.pth
        batch_size: 4       # 1024 px patches; lower it if the GPU runs out of memory
        processes: 8        # CPU processes that cut patches
        overwrite: false    # apart from slides.overwrite: nuclei stay valid when the models change
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from gutdecoder.bench.hierarchical import GLIA, NEURON, OTHER, Cells, link_groups
from gutdecoder.reader.grid_points import lattice_centres, point_names, reading_order
from gutdecoder.reader.sample_meta import patient_key

__all__ = ["read_slide_table", "slide_status", "choose_model", "points_in_tiles", "tissue_tiles", "predict_slide",
           "nuclei_in_groups", "summarise_slides"]

SLIDE_SUFFIXES = (".ome.tiff", ".ome.tif", ".tiff", ".tif", ".czi", ".ndpi", ".svs", ".mrxs", ".scn")
CLASSES = {NEURON: "neuron", GLIA: "glia"}


# ---------------------------------------------------------------- slide table

def _stem(name) -> str:
    """File name without slide suffix, letters and digits only, so spellings of one slide agree."""
    name = str(name).strip()
    for suffix in SLIDE_SUFFIXES:
        if name.lower().endswith(suffix):
            name = Path(name).name[:-len(suffix)]  # without a suffix, "/" may be part of the name: 4875/25 A
            break
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def slide_status(value) -> str | None:
    """'aganglionic', 'transition' or 'ganglionic' from free text; None if it says none of them or several."""
    text = "" if pd.isna(value) else str(value).lower()
    found = {k for k, p in {"aganglionic": r"\ba[\s-]?ganglion|\ban[\s-]?ganglion", "transition": "transition",
                            "ganglionic": r"(?<![a-z])(?<!a[\s-])ganglion"}.items() if re.search(p, text)}
    return found.pop() if len(found) == 1 else None


def _find_slides(roots) -> dict:
    """Slide files below the folders, by ``_stem``; folders of TRIDENT output are skipped."""
    import os
    out = {}
    for root in roots:
        if not Path(root).is_dir():
            raise FileNotFoundError(f"Slide folder not found: {root}")
        for folder, subfolders, files in os.walk(root):
            subfolders[:] = sorted(d for d in subfolders if not d.startswith((".", "trident")))
            for f in sorted(files):
                if f.lower().endswith(SLIDE_SUFFIXES) and not f.startswith("."):
                    out.setdefault(_stem(f), Path(folder) / f)  # the first folder listed wins
    return out


def match_files(value, files, same_slide=None) -> dict:
    """{source: path} of the scans of one table entry, given {source: {stem: path}}.

    An entry with a suffix (x.ndpi) means that scan only, if it exists; without one it means the scans of all sources.
    """
    key = _stem(value)
    key, found = (same_slide or {}).get(key, key), {}
    for source, known in files.items():
        if key in known:
            found[source] = known[key]
        elif re.search(r"[0-9]_|_[0-9a-z]", key):
            longer = [f for k, f in known.items() if k.startswith(key + "_")]  # e.g. a scan date after the name
            if len(longer) == 1:
                found[source] = longer[0]
    suffix = next((x for x in SLIDE_SUFFIXES if str(value).strip().lower().endswith(x)), None)
    exact = {k: f for k, f in found.items() if suffix and f.name.lower().endswith(suffix)}
    return exact or found


def _source_files(sources, same_slide):
    return {name: {same_slide.get(k, k): f for k, f in _find_slides([s["slides"]]).items()} for name, s in sources.items()}


def _same_slide(names) -> dict:
    return {_stem(k): _stem(v) for k, v in (names or {}).items()}


def read_slide_table(table, sources, columns=None, same_slide=None) -> pd.DataFrame:
    """One row per scan: slide_id (<block>_<source>), block, source, path, status, patient, plus the original columns.

    ``sources`` is {name: {"slides": folder}}. Scans with the same name in different sources are different tissue
    slices and stay separate; both take the label of their table entry. An entry without any file keeps one row with
    path None. ``same_slide`` ({name: name}) lists different spellings of one block.

    ``columns`` may name the ``slide``, ``status`` and ``patient`` columns. Otherwise: the slide column is the one
    that matches most files, the status column the only one saying ganglionic / transition / aganglionic, and the
    patient column the one named patient (else the number at the start of the slide name).
    """
    raw = pd.read_csv(table, dtype=str) if str(table).endswith(".csv") else pd.read_excel(table, dtype=str)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.dropna(how="all").reset_index(drop=True)
    columns = {k: v for k, v in (columns or {}).items() if v}
    unknown = set(columns.values()) - set(raw.columns)
    if unknown:
        raise ValueError(f"{table} has no column {sorted(unknown)}; it has {list(raw.columns)}")
    same_slide = _same_slide(same_slide)
    files = _source_files(sources, same_slide)

    slide_col = columns.get("slide")
    if not slide_col:
        hits = {c: len({f for v in raw[c].dropna() for f in match_files(v, files, same_slide).values()}) for c in raw.columns}
        slide_col = max(hits, key=hits.get)
        if not hits[slide_col]:
            raise ValueError(f"No column of {table} matches a slide file; set columns.slide. Columns: {list(raw.columns)}; "
                             f"files, e.g. {[k for known in files.values() for k in list(known)[:3]]}")
    status_col = columns.get("status")
    if not status_col:
        found = [c for c in raw.columns if raw[c].map(slide_status).notna().any()]
        if len(found) != 1:
            raise ValueError(f"Cannot tell which column of {table} holds the slide status ({found or 'none'} "
                             f"look like it); set columns.status. Columns: {list(raw.columns)}")
        status_col = found[0]
    patient_col = columns.get("patient") or next((c for c in raw.columns if "patient" in c.lower()), None)

    rows = []
    for _, r in raw[raw[slide_col].notna()].iterrows():
        block = same_slide.get(_stem(r[slide_col]), _stem(r[slide_col]))
        patient = patient_key(r[patient_col] if patient_col else block)
        # Without a patient column only a number such as 4875_25 counts; a bare name would hide a shared patient.
        patient = patient if patient and (patient_col or "/" in patient) else None
        for source, path in (match_files(r[slide_col], files, same_slide) or {None: None}).items():
            rows.append({"slide_id": f"{block}_{source}" if source else block, "block": block, "source": source, "path": path,
                         "status": slide_status(r[status_col]), "patient": patient, **r.add_prefix("table_")})
    out = pd.DataFrame(rows)
    kinds = out.fillna({"status": "?", "patient": "?"}).groupby("slide_id")[["status", "patient"]].nunique().max(axis=1)
    if (kinds > 1).any():
        raise ValueError(f"{table}: listed more than once with different status or patient: {list(kinds.index[kinds > 1])[:5]}")
    out = out.drop_duplicates("slide_id").reset_index(drop=True)
    logger.info(f"{table}: slide column '{slide_col}', status column '{status_col}', patient column '{patient_col}'")
    return out


def training_patients(models_dir) -> set:
    return set(json.loads((Path(models_dir) / "models.json").read_text())) - {"all"}


def choose_model(models_dir, patient, all_patients=False) -> Path:
    """Model fitted without this patient if they are in the training data, else the model of all patients.

    ``all_patients``: the model of all patients for everyone. Results of training patients are then optimistic, and
    ``summary`` keeps them apart.
    """
    if not patient or pd.isna(patient):
        raise ValueError("Patient unknown, so it cannot be excluded that the model was trained on them; "
                         "add a patient column to the slide table and set columns.patient")
    index = json.loads((Path(models_dir) / "models.json").read_text())
    alike = [p for p in index if p != patient and "/" in p and p.split("/")[0] == patient.split("/")[0]]
    if patient not in index and alike:  # 24285/24 next to 24285/23: probably a typing error, and then a leak
        raise ValueError(f"Patient {patient} is not in the training data, but {alike[0]} is; if they are one person, "
                         "correct the slide table or add the slide to same_slide")
    return Path(models_dir) / index["all" if all_patients or patient not in index else patient]


# ---------------------------------------------------------------- tiles and points

def points_in_tiles(tile_xy, half_um, step_um):
    """Lattice points (column, row) that lie in any of the square tiles, given tile centres in um."""
    found = []
    for x, y in np.asarray(tile_xy, float).reshape(-1, 2):
        i = np.arange(np.ceil((x - half_um) / step_um - .5), np.ceil((x + half_um) / step_um - .5)).astype(int)
        j = np.arange(np.ceil((y - half_um) / step_um - .5), np.ceil((y + half_um) / step_um - .5)).astype(int)
        found.append(np.stack(np.meshgrid(i[i >= 0], j[j >= 0], indexing="ij"), -1).reshape(-1, 2))
    return np.unique(np.concatenate(found), axis=0) if found else np.empty((0, 2), int)


def tissue_tiles(image, tile_px, min_share=0.2):
    """Centres in pixels of side-by-side tiles with tissue: coloured, not white and not black."""
    height, width = image.shape[:2]
    n = max(1, 2048 // tile_px)
    centres = []
    for top in range(0, height, n * tile_px):
        for left in range(0, width, n * tile_px):
            block = image[top:min(height, top + n * tile_px), left:min(width, left + n * tile_px), :][::8, ::8].astype(int)
            coloured = (np.ptp(block, axis=2) > 20) & (block.mean(axis=2) > 30)
            for r in range(0, min(n * tile_px, height - top), tile_px):
                for c in range(0, min(n * tile_px, width - left), tile_px):
                    part = coloured[r // 8:(r + tile_px) // 8, c // 8:(c + tile_px) // 8]
                    x, y = left + c + tile_px // 2, top + r + tile_px // 2
                    if part.size and part.mean() >= min_share and x < width and y < height:
                        centres.append((x, y))
    return np.array(centres, dtype=int).reshape(-1, 2)


def _trident_tiles(trident_dirs, slide_path, encoder, image, mpp):
    """(tile centres in px, tile px, saved features or None) of the first TRIDENT run that fits this slide, or None."""
    import h5py
    names = {slide_path.name, slide_path.stem, re.sub(r"\.ome$", "", slide_path.stem)}
    for root in map(Path, trident_dirs or []):
        for name in sorted(names, key=len):
            file = root / "patches" / f"{name}_patches.h5"
            if not file.is_file():
                continue
            features, saved = root / f"features_{encoder}" / f"{name}.h5", None
            with h5py.File(file, "r") as f:
                corners, attrs = f["coords"][:].reshape(-1, 2).astype(int), dict(f["coords"].attrs)
            if features.is_file():
                with h5py.File(features, "r") as f:
                    attrs = {**f["coords"].attrs, **attrs}
                    if np.array_equal(f["coords"][:].reshape(-1, 2), corners):
                        saved = f["features"][:].reshape(len(corners), -1).astype(np.float32)
            if not {"patch_size_level0", "level0_height", "level0_width"} <= set(attrs):
                logger.warning(f"{file}: tile or image size not recorded; not used")
                continue
            size, shape = int(attrs["patch_size_level0"]), (int(attrs["level0_height"]), int(attrs["level0_width"]))
            if shape != tuple(image.shape[:2]):
                logger.warning(f"{file}: made from an image of {shape}, this reader gives {image.shape[:2]}; not used")
                continue
            if not 80 <= size * mpp <= 145 or not len(corners):
                logger.warning(f"{file}: tiles are {size * mpp:.0f} um wide, need about 112; not used")
                continue
            return corners + size // 2, size, saved
    return None


# ---------------------------------------------------------------- one slide

class _Embedder:
    """Cuts and embeds patches of one slide; everything is cached under ``work_dir``."""

    def __init__(self, work_dir, encoder, weights_root, batch_size=256, num_workers=6, custom_encoder=None):
        import torch
        self.work_dir, self.name, self.encoder = Path(work_dir), encoder, custom_encoder
        self.weights_root, self.batch_size, self.num_workers = weights_root, batch_size, num_workers
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, slide_id, kind, image, slide_path, centres_px, names, native, size):
        from types import SimpleNamespace

        import h5py

        from gutdecoder.bench.benchmark import _extract_sample_embeddings, get_bench_weights
        from gutdecoder.reader.cell_patching import CellCenteredPatcher
        from gutdecoder.utils.artifacts import embeddings_are_current
        patches = self.work_dir / "patches" / kind / f"{slide_id}.h5"
        saved = self.work_dir / "embeddings" / kind / self.name / f"{slide_id}.h5"
        saved.parent.mkdir(parents=True, exist_ok=True)
        CellCenteredPatcher(image, centres_px, native, name=slide_id, output_size=size).to_h5(
            patches, names, coords_only=True, image_path=slide_path)
        try:
            current = embeddings_are_current(saved, patches)
        except ValueError:  # other points than last time, e.g. after the models were fitted again
            current = False
        if not current:
            if self.encoder is None:
                from gutdecoder.bench.cpath_model_zoo.inference_models import inf_encoder_factory
                self.encoder = inf_encoder_factory(self.name)(get_bench_weights(str(self.weights_root), self.name))
            self.encoder.eval()
            self.encoder.to(self.device)
            logger.info(f"{slide_id}: embedding {len(names)} patches ({kind})")
            _extract_sample_embeddings(str(patches), str(saved), self.encoder,
                                       SimpleNamespace(batch_size=self.batch_size, num_workers=self.num_workers), self.device)
        with h5py.File(saved, "r") as f:
            return f["embeddings"][:].astype(np.float32)


def _same_features(saved, own) -> float:
    a, b = saved / np.linalg.norm(saved, axis=1, keepdims=True), own / np.linalg.norm(own, axis=1, keepdims=True)
    return float(np.median((a * b).sum(axis=1)))


def predict_slide(slide_id, slide_path, bundle, embed, out_dir, *, mpp=None, trident_dirs=None, min_similarity=0.95,
                  min_ganglion=5):
    """Scan, check and call one slide. ``embed`` is an ``_Embedder``. Returns the contents of result.json.

    ganglia.csv lists called groups of every size. Only those of about ``min_ganglion`` cells or more have ``counted``
    set and make up the numbers in result.json and the QuPath file.
    """
    from gutdecoder.reader.xenium_cells import open_he_image
    model, sizes, slide_path = bundle["model"], bundle["sizes"], Path(slide_path)
    out_dir = Path(out_dir)
    if mpp is None:
        from gutdecoder.stain_norm._readers_tiled import SlideSource
        with SlideSource(slide_path) as source:
            mpp = source.native_mpp
    image = open_he_image(slide_path)
    try:
        def native(name):
            return max(1, int(round(sizes[name][0] / mpp)))
        tile = model.tile_name
        found = _trident_tiles(trident_dirs, slide_path, bundle["encoder"], image, mpp)
        if found:
            tiles, tile_px, saved = found
        else:
            tile_px, saved = native(tile), None
            tiles = tissue_tiles(image, tile_px)
        if not len(tiles):
            raise ValueError(f"{slide_id}: no tissue found")
        names = np.array([f"t{i}" for i in range(len(tiles))])
        similarity = None
        if model.scan:
            if saved is not None:  # reuse only if this reader and encoder give the same numbers
                some = np.unique(np.linspace(0, len(tiles) - 1, 64).astype(int))
                own = embed(slide_id, "tile_check", image, slide_path, tiles[some], names[some], tile_px, sizes[tile][1])
                similarity = _same_features(saved[some], own)
                logger.info(f"{slide_id}: saved tile features agree with new ones: cosine {similarity:.3f}")
            if similarity is None or not similarity >= min_similarity:
                saved = embed(slide_id, "tiles", image, slide_path, tiles, names, native(tile), sizes[tile][1])
            score = model.score_tiles(saved)
            kept = score >= model.tile_cut
        else:
            score, kept = np.ones(len(tiles)), np.ones(len(tiles), bool)
        ij = points_in_tiles(tiles[kept] * mpp, tile_px * mpp / 2, model.step_um)
        px = lattice_centres(ij, model.step_um) / mpp
        inside = (px < [image.shape[1], image.shape[0]]).all(axis=1)
        ij, px = ij[inside], px[inside]
        order = reading_order(px)
        ij, px, n = ij[order], px[order], len(order)
        logger.info(f"{slide_id}: {len(tiles)} tissue tiles, {int(kept.sum())} kept by the scan, {n} points to check")
        features = {name: embed(slide_id, name, image, slide_path, px, point_names(ij), native(name), sizes[name][1])
                    for name in model.names} if n else {}
        cells = Cells(np.full(n, slide_id, dtype=object), point_names(ij), np.full(n, OTHER), px * mpp, features)
        proba, called = model.call(cells, np.arange(n))
        min_points, link_um = model.ganglion_rule(min_ganglion)
        tables, member = [], np.full(n, -1)
        for c, name in CLASSES.items():
            group = link_groups(called == c, cells.samples, cells.xy, 1, link_um)
            for g in range(group.max() + 1 if n else 0):
                r = group == g
                member[r] = len(tables)
                (x0, y0), (x1, y1) = px[r].min(axis=0), px[r].max(axis=0)
                pad = model.step_um / mpp / 2
                tables.append({"niche": name, "points": int(r.sum()), "counted": bool(r.sum() >= min_points),
                               "area_um2": float(r.sum() * model.step_um ** 2),
                               "mean_p_neuron": float(proba[r, NEURON].mean()), "x_px": float(px[r, 0].mean()),
                               "y_px": float(px[r, 1].mean()), "x0": x0 - pad, "y0": y0 - pad, "x1": x1 + pad, "y1": y1 + pad})
        groups = pd.DataFrame(tables, columns=["niche", "points", "counted", "area_um2", "mean_p_neuron", "x_px", "y_px",
                                               "x0", "y0", "x1", "y1"])
        every_group, groups = groups, groups[groups["counted"].astype(bool)]
        neuron = groups[groups["niche"] == "neuron"]
        tissue_cm2 = len(tiles) * (tile_px * mpp) ** 2 / 1e8
        result = {"slide_id": slide_id, "path": str(slide_path), "mpp": float(mpp), "tissue_cm2": tissue_cm2,
                  "tiles": len(tiles), "tiles_kept": int(kept.sum()), "tiles_from_trident": bool(found),
                  "tile_feature_similarity": similarity, "points_checked": n, "step_um": model.step_um,
                  "min_ganglion": min_ganglion,
                  "neuron_ganglia": len(neuron), "neuron_ganglia_per_cm2": len(neuron) / tissue_cm2,
                  "neuron_area_um2": float(neuron["area_um2"].sum()),
                  "largest_neuron_ganglion_um2": float(neuron["area_um2"].max()) if len(neuron) else 0.0,
                  "glia_groups": int((groups["niche"] == "glia").sum()),
                  "ens_area_um2": float(groups["area_um2"].sum()),
                  "setting": bundle["setting"], "model_without": bundle["left_out"], "trained_on": model.training_patients}
        out_dir.mkdir(parents=True, exist_ok=True)
        # Rounded per column: four digits are enough for a probability, but not for a position such as 123456 px.
        pd.DataFrame({"x_px": px[:, 0].round(1), "y_px": px[:, 1].round(1), "p_neuron": proba[:, NEURON].round(4),
                      "p_glia": proba[:, GLIA].round(4), "call": [CLASSES.get(c, "other") for c in called],
                      "group": member}).to_csv(out_dir / "points.csv.gz", index=False)  # group: row of ganglia.csv, or -1
        every_group.to_csv(out_dir / "ganglia.csv", index=False)
        (out_dir / "ganglia.geojson").write_text(json.dumps(_geojson(groups)))
        _overview(out_dir / "overview.png", result, tiles, kept, px, called)
        (out_dir / "result.json").write_text(json.dumps(result, indent=2))  # last: marks the slide as finished
        return result
    finally:
        image.close()


def _geojson(groups):
    """Bounding boxes of the called groups as QuPath annotations."""
    colours = {"neuron": [214, 39, 40], "glia": [31, 119, 180]}
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[g.x0, g.y0], [g.x1, g.y0], [g.x1, g.y1],
                                                                             [g.x0, g.y1], [g.x0, g.y0]]]},
         "properties": {"objectType": "annotation", "name": f"{g.niche} p={g.mean_p_neuron:.2f}",
                        "classification": {"name": g.niche, "color": colours[g.niche]}}}
        for g in groups.itertuples()]}


def _overview(path, result, tiles, kept, px, called):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(*tiles.T, s=2, c="0.85", label="tissue")
    ax.scatter(*tiles[kept].T, s=2, c="0.6", label="kept by scan")
    for c, colour in ((GLIA, "tab:blue"), (NEURON, "tab:red")):
        ax.scatter(*px[called == c].T, s=3, c=colour, label=CLASSES[c])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.legend(markerscale=4, loc="upper right")
    ax.set_title(f"{result['slide_id']}: {result['neuron_ganglia']} neuron ganglia, {result['glia_groups']} glia groups")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- nuclei

def nuclei_in_groups(groups, points, nuclei, mpp, step_um) -> pd.DataFrame:
    """``groups`` (ganglia.csv) with the nuclei inside each group: number, sizes in um2 and number per class.

    A nucleus belongs to the grid point whose ``step_um`` square holds its centre. ``points``: points.csv.gz.
    """
    if "group" not in points:
        raise ValueError("points.csv.gz was written before groups were saved in it; predict again with overwrite: true "
                         "(saved embeddings are reused)")
    points = points[points["group"] >= 0]
    at = pd.MultiIndex.from_arrays(np.round(points[["x_px", "y_px"]].to_numpy() * mpp / step_um - .5).astype(int).T)
    of = pd.MultiIndex.from_arrays(np.floor(nuclei[["x_px", "y_px"]].to_numpy() * mpp / step_um).astype(int).T)
    row = at.get_indexer(of)
    inside = nuclei[row >= 0].assign(group=points["group"].to_numpy()[row[row >= 0]])
    area = inside.groupby("group")["area_um2"]
    out = groups.assign(nuclei=area.size().reindex(groups.index, fill_value=0),
                        median_nucleus_um2=area.median().reindex(groups.index),
                        largest_nucleus_um2=area.max().reindex(groups.index))
    classes = pd.crosstab(inside["group"], inside["class"]).reindex(groups.index, fill_value=0)
    return out.join(classes.rename(columns=lambda c: f"nuclei_{str(c).lower()}"))


def _count_nuclei(folder, done):
    """({slide_id: ganglia.csv with nuclei}, table of nuclei per slide) of the finished slides that have nuclei."""
    groups, rows = {}, []
    for r in done.itertuples():
        file = folder / r.slide_id / "nuclei.parquet"
        if not file.is_file():
            continue
        nuclei = pd.read_parquet(file, columns=["x_px", "y_px", "area_um2", "class"])
        g = nuclei_in_groups(pd.read_csv(folder / r.slide_id / "ganglia.csv"), pd.read_csv(folder / r.slide_id / "points.csv.gz"),
                             nuclei, r.mpp, r.step_um)
        g.to_csv(folder / r.slide_id / "ganglia_nuclei.csv", index=False)
        groups[r.slide_id] = g
        neuron = g[(g["niche"] == "neuron") & g["counted"].astype(bool)]
        rows.append({"slide_id": r.slide_id, "nuclei": len(nuclei), "nuclei_per_mm2": len(nuclei) / (r.tissue_cm2 * 100),
                     "nuclei_in_neuron_ganglia": int(neuron["nuclei"].sum())})
    return groups, pd.DataFrame(rows, columns=["slide_id", "nuclei", "nuclei_per_mm2", "nuclei_in_neuron_ganglia"])


# ---------------------------------------------------------------- all slides

def _correlation(a, b, ranks=False) -> float:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    d = d.rank() if ranks else d
    return float(np.corrcoef(d["a"], d["b"])[0, 1]) if len(d) > 2 and d["a"].nunique() > 1 and d["b"].nunique() > 1 else float("nan")


def summarise_slides(d) -> dict:
    """Agreement with the slide labels, and with the Xenium section of the same block where there is one.

    ``d``: columns status, groups_cm2 and area_share, and xenium_groups_cm2 and xenium_share (NaN without Xenium). A slide
    is called if it has a neuron group. Transition slides may or may not contain neurons, so they are only counted.
    """
    out = {}
    for status in ("ganglionic", "transition", "aganglionic"):
        part = d[d["status"] == status]
        out |= {status: len(part), f"{status}_called": int((part["groups_cm2"] > 0).sum()),
                f"{status}_median_groups_cm2": float(part["groups_cm2"].median())}
    clear = d[d["status"].isin(["ganglionic", "aganglionic"])]
    out["auroc_groups_cm2"] = float("nan")
    if clear["status"].nunique() == 2:
        from sklearn.metrics import roc_auc_score
        out["auroc_groups_cm2"] = float(roc_auc_score(clear["status"] == "ganglionic", clear["groups_cm2"]))
    out["with_xenium"] = int(d["xenium_share"].notna().sum())
    for name, a, b in (("groups", "groups_cm2", "xenium_groups_cm2"), ("area", "area_share", "xenium_share")):
        out[f"pearson_{name}"], out[f"spearman_{name}"] = _correlation(d[a], d[b]), _correlation(d[a], d[b], ranks=True)
    return out


def slide_metrics(done, groups, xenium, sizes, points_for) -> pd.DataFrame:
    """One row per patient group, source and smallest group size (1 = without grouping).

    ``done``: finished slides with ``in_training``; ``groups``: {slide_id: ganglia.csv}; ``xenium``: {block: (um2 of
    tissue, sizes of the true neuron groups in cells)}; ``points_for(k)``: points that stand for k cells.
    """
    rows = []
    for k in sizes:
        d = done[["slide_id", "block", "source", "status", "in_training"]].copy()
        cut = [g[(g["niche"] == "neuron") & (g["points"] >= points_for(k))] for g in (groups[s] for s in d["slide_id"])]
        d["groups_cm2"] = [len(g) for g in cut] / done["tissue_cm2"].to_numpy()
        d["area_share"] = [g["area_um2"].sum() for g in cut] / done["tissue_cm2"].to_numpy() / 1e8
        true = [xenium.get(b) for b in d["block"]]
        d["xenium_groups_cm2"] = [np.nan if t is None else (t[1] >= k).sum() / t[0] * 1e8 for t in true]
        d["xenium_share"] = [np.nan if t is None else t[1][t[1] >= k].sum() * 200.0 / t[0] for t in true]
        for seen, part in d.groupby("in_training"):
            for source, p in [("both", part), *part.groupby("source")]:
                rows.append({"patients": "in training" if seen else "new", "source": source, "min_cells": k, "slides": len(p),
                             **summarise_slides(p)})
    return pd.DataFrame(rows).sort_values(["patients", "source", "min_cells"]).reset_index(drop=True)


# ---------------------------------------------------------------- Xenium sections of the same blocks

def xenium_blocks(cfg) -> dict:
    """{block: [Xenium sample ids]} from names such as SLIDE1_4875_25_E_bend in the metadata table."""
    from gutdecoder.bench.he_niche import training_ids
    ids = {s for pair in training_ids(cfg["cell_datasets"][0]) for part in pair for s in part}
    same, out = _same_slide(cfg["slides"].get("same_slide")), {}
    table = pd.read_csv(cfg["metadata_csv"], dtype=str)
    for r in table[table["sample_id"].isin(ids)].sort_values("sample_id").itertuples():
        block = block_of(r.sample_code)
        if block is None:
            logger.warning(f"{r.sample_id}: no block name in sample_code {r.sample_code!r}")
        else:
            out.setdefault(same.get(block, block), []).append(r.sample_id)
    return out


def block_of(sample_code) -> str | None:
    match = re.search(r"(?<!\d)\d{3,6}_\d{2}_[0-9A-Za-z]+", "" if pd.isna(sample_code) else str(sample_code))
    return _stem(match.group()) if match else None


def _xenium_truth(cfg, blocks) -> dict:
    """{block: (um2 of tissue in 112 um squares, sizes of the true neuron groups)}, all regions of a block together."""
    from gutdecoder.bench.he_niche import _true_cells, group_sizes
    truth, out = _true_cells(cfg, sorted({s for ids in blocks.values() for s in ids})), {}
    for block, ids in blocks.items():
        area, found = 0.0, []
        for s in ids:
            xy, y = truth[s]
            squares, count = np.unique(np.floor(xy / 112).astype(int), axis=0, return_counts=True)
            area += float((count >= 5).sum()) * 112 ** 2
            _, group = group_sizes(y == NEURON, np.zeros(len(y), int), xy)
            found.append(np.bincount(group[group >= 0]))
        out[block] = area, np.concatenate(found)
    return out


# ---------------------------------------------------------------- steps

def _slides(cfg):
    s = cfg["slides"]
    return read_slide_table(s["table"], s["sources"], s.get("columns"), s.get("same_slide"))


def _all_patients(cfg) -> bool:
    mode = cfg["slides"].get("training_patients", "without_patient")
    if mode not in ("all", "without_patient"):
        raise ValueError(f"slides.training_patients must be 'all' or 'without_patient', got {mode!r}")
    return mode == "all"


def _source_options(cfg, source) -> dict:
    """Pixel size (None: from the file) and TRIDENT folders of one source."""
    s = cfg["slides"]["sources"][source]
    return {"mpp": s.get("mpp"), "trident_dirs": [s["trident"]] if s.get("trident") else []}


def check(cfg):
    from gutdecoder.reader.xenium_cells import open_he_image
    from gutdecoder.stain_norm._readers_tiled import SlideSource
    s, table, rows = cfg["slides"], _slides(cfg), []
    for r in table.itertuples():
        row = {"slide_id": r.slide_id, "source": r.source, "status": r.status, "patient": r.patient, "file": r.path.name if r.path is not None else "MISSING"}
        try:
            row["model"] = choose_model(cfg["models_dir"], r.patient, _all_patients(cfg)).name
            row["in_training"] = r.patient in training_patients(cfg["models_dir"])
        except (ValueError, FileNotFoundError) as exc:
            row["model"] = f"NONE: {type(exc).__name__}"
        if r.path is not None:
            options = _source_options(cfg, r.source)
            try:
                with SlideSource(r.path) as source:
                    row["mpp"] = options["mpp"] or source.native_mpp
                image = open_he_image(r.path)
                found = _trident_tiles(options["trident_dirs"], Path(r.path), cfg["encoder"], image, row["mpp"])
                image.close()
                row.update(size=f"{image.shape[1]}x{image.shape[0]}", trident_tiles=len(found[0]) if found else 0,
                           saved_features=bool(found and found[2] is not None))
            except Exception as exc:  # show every problem at once
                row["problem"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    rows = pd.DataFrame(rows)
    print(rows.to_string(index=False))
    print("\nScans per status:", rows["status"].value_counts(dropna=False).to_dict())
    listed = set(table["path"].dropna())
    for source, known in _source_files(s["sources"], _same_slide(s.get("same_slide"))).items():
        print(f"{source}: {len(known)} files; not in the table: {sorted(f.name for f in known.values() if f not in listed) or 'none'}")
    return rows


def _each_slide(cfg, shard, finished, overwrite, run):
    """``run(row, folder)`` for the slides of this shard without the file ``finished``; carries on after an error."""
    s, (k, n) = cfg["slides"], map(int, shard.split("/"))
    table = _slides(cfg)
    # Sorted by source, so that every shard gets its part of the slower CZI files.
    table = table[table["path"].notna()].sort_values(["source", "slide_id"]).iloc[k::n]
    failed = []
    for r in table.itertuples():
        folder = Path(s["output_dir"]) / r.slide_id
        if (folder / finished).is_file() and not overwrite:
            logger.info(f"{r.slide_id}: finished already")
            continue
        try:
            logger.info(json.dumps(run(r, folder)))
        except Exception as exc:  # carry on with the other slides
            logger.exception(f"{r.slide_id} failed: {exc}")
            failed.append(r.slide_id)
    if failed:
        raise SystemExit(f"{len(failed)} slide(s) failed: {failed}")


def predict(cfg, shard="0/1"):
    import joblib
    s = cfg["slides"]
    embed = _Embedder(s["work_dir"], cfg["encoder"], cfg["weights_root"], cfg.get("batch_size", 256), cfg.get("num_workers", 6))

    def run(r, folder):
        bundle = joblib.load(choose_model(cfg["models_dir"], r.patient, _all_patients(cfg)))
        return predict_slide(r.slide_id, r.path, bundle, embed, folder, min_ganglion=cfg.get("min_ganglion", 5),
                             **_source_options(cfg, r.source))
    _each_slide(cfg, shard, "result.json", s.get("overwrite"), run)


def nuclei(cfg, shard="0/1"):
    """CellViT nuclei of every slide. Needs no model, and is not redone when the models change."""
    import cellvit_light  # noqa: F401  (fail here, with the real reason, and not once per slide)

    from gutdecoder.wrappers.cellvit_wrapper import _check_weights, segment_nuclei
    s, options = cfg["slides"], dict(cfg["slides"].get("nuclei") or {})
    if not options.get("weights"):
        raise ValueError("Set slides.nuclei.weights to the CellViT weights file")
    _check_weights(options["weights"])
    _each_slide(cfg, shard, "nuclei.parquet", options.get("overwrite"), lambda r, folder: segment_nuclei(
        r.path, folder / "nuclei.parquet", options["weights"], s["work_dir"], name=r.slide_id,
        mpp=_source_options(cfg, r.source)["mpp"], batch_size=options.get("batch_size", 4),
        processes=options.get("processes", 8)))


def summary(cfg):
    from gutdecoder.bench.he_niche import GROUP_SIZES
    folder, table = Path(cfg["slides"]["output_dir"]), _slides(cfg)
    results = [json.loads(p.read_text()) for p in sorted(folder.glob("*/result.json"))]
    if not results:
        raise FileNotFoundError(f"No finished slides in {folder}")
    table["in_training"] = table["patient"].isin(training_patients(cfg["models_dir"]))
    merged = table[["slide_id", "block", "source", "status", "patient", "in_training"]].merge(pd.DataFrame(results), on="slide_id", how="left")
    done = merged[merged["neuron_ganglia"].notna()].reset_index(drop=True)
    if done["setting"].nunique() > 1 or done["step_um"].nunique() > 1:
        raise ValueError(f"Slides were predicted with different settings {done['setting'].unique()}; predict again with overwrite: true")
    step = float(done["step_um"].iloc[0])
    nuclei_groups, per_slide = _count_nuclei(folder, done)
    merged.merge(per_slide, on="slide_id", how="left").to_csv(folder / "slides.csv", index=False)
    xenium, sizes = _xenium_truth(cfg, xenium_blocks(cfg)), cfg.get("group_sizes", GROUP_SIZES)
    metrics = slide_metrics(done, {s: pd.read_csv(folder / s / "ganglia.csv") for s in done["slide_id"]}, xenium,
                            sizes, lambda k: max(1, int(round(k * 200.0 / step ** 2))))
    metrics.to_csv(folder / "metrics.csv", index=False)
    print(done[["slide_id", "status", "patient", "in_training", "neuron_ganglia", "neuron_ganglia_per_cm2", "glia_groups", "tissue_cm2"]]
          .sort_values(["in_training", "status", "slide_id"]).round(2).to_string(index=False))
    print(f"\n{len(done)} of {len(merged)} slides done. New patients and training patients apart; min_cells 1 = without grouping")
    print(metrics.round(3).to_string(index=False))
    if nuclei_groups:
        some = done[done["slide_id"].isin(nuclei_groups)].reset_index(drop=True)
        by_nuclei = slide_metrics(some, {s: g.assign(points=g["nuclei"]) for s, g in nuclei_groups.items()}, xenium, sizes, lambda k: k)
        by_nuclei.to_csv(folder / "metrics_nuclei.csv", index=False)
        print(f"\nThe same with min_cells counted in CellViT nuclei ({len(some)} of {len(done)} slides have them)")
        print(by_nuclei.round(3).to_string(index=False))
    return metrics


def plot(cfg):
    from gutdecoder.vis.he_niche import plot_blocks
    folder, table = Path(cfg["slides"]["output_dir"]), _slides(cfg)
    done = table[[(folder / s / "result.json").is_file() for s in table["slide_id"]]]
    plot_blocks(cfg, xenium_blocks(cfg), done, folder, folder / "xenium_comparison")


def main(argv=None):
    from gutdecoder.utils.workflow_config import load_config
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["check", "predict", "nuclei", "summary", "plot"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--shard", default="0/1", help="k/n: every n-th slide, starting with number k")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.step in ("predict", "nuclei"):
        {"predict": predict, "nuclei": nuclei}[args.step](cfg, args.shard)
    else:
        {"check": check, "summary": summary, "plot": plot}[args.step](cfg)


if __name__ == "__main__":
    main()
