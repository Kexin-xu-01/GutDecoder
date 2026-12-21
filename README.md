# GutDecoder

GutDecoder predicts spatial gene expression in intestinal tissue from routine H&E whole-slide images. Pathology foundation models embed image patches, and regression models trained on matched spatial transcriptomics (10x Xenium and Visium) map those embeddings to gene expression.

The code builds on [HEST](https://github.com/mahmoodlab/HEST) and [TRIDENT](https://github.com/mahmoodlab/TRIDENT) from the Mahmood Lab. It calls into both rather than modifying them.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 1. Read and align samples | `reader/` | Builds HEST objects from Xenium/Visium outputs and H&E images, applies spot and region exclusion rules, and pools cell-level annotations onto a spot grid |
| 2. Stain normalisation | `stain_norm/` | Reinhard, Macenko and Vahadane normalisation of whole slides (OME-TIFF, TIFF, CZI, NDPI, SVS), in memory or tile by tile with identical results |
| 3. Tissue segmentation and patching | `wrappers/` | Segments tissue and extracts 224 px patches at a fixed resolution with HEST |
| 4. Benchmark datasets | `utils/prepare_eval_data.py` | Assembles per-dataset folders of patches and expression, selects genes, and writes patient-level or condition-held-out cross-validation splits |
| 5. Embedding and regression | `bench/` | Embeds patches with a foundation model and trains ridge, random forest, XGBoost or MLP regressors per split |
| 6. Inference | `inference/` | Applies trained models to new slides and attaches predictions and H&E images to AnnData objects |
| 7. Figures | `vis/` | Summary tables and plots across runs, per-gene and per-sample correlations, spatial prediction maps and slide-embedding UMAPs |

## Installation

Requires Python 3.10 or later. A CUDA GPU is recommended for embedding extraction but is not required.

```bash
git clone https://github.com/Kexin-xu-01/GutDecoder.git
cd GutDecoder
pip install -e .
```

`pyproject.toml` pins HEST and TRIDENT to the commits used for this work, and pins `timm` because model definitions change between releases. Local changes made to the HEST and TRIDENT checkouts are kept in `patches/` and are applied with `git -C <checkout> apply patches/<name>.patch`.

Gated models (UNI, CONCH, Virchow and others) require a Hugging Face account with access granted by the model authors.

## Configuration

Data and result locations are set in `config.py`. Every path is derived from `GUTDECODER_HEST_ROOT`, and each can also be set on its own:

```bash
export GUTDECODER_HEST_ROOT=/path/to/hest          # moves all paths below
export GUTDECODER_RESULTS_ROOT=/path/to/results    # overrides one of them
```

## Usage

### Benchmark encoders and regressors

```bash
python -m gutdecoder.bench.benchmark --config benchmark.yaml
```

```yaml
bench_data_root: /path/to/eval/data
embed_dataroot: /path/to/eval/ST_data_emb
weights_root: /path/to/eval/fm_v1
results_dir: /path/to/eval/ST_pred_results
datasets: [XeniumPR1]
encoders: [uni_v2, hoptimus1, virchow2]
gene_list: var_50genes.json
method: ridge
log_normalize: true
library_size_normalize: true
```

### Predict expression on new slides

```python
from gutdecoder.inference.inference import infer

infer(test_embed_dir="embeddings/", model_directory_path="run_<id>/XeniumPR1/uni_v2", out_dir="predictions/")
```

For models trained with slide-level embeddings, pass `slide_emb_dir` as well. To attach the H&E image and plot the predictions:

```bash
python -m gutdecoder.inference.spatial_plot --run_dir predictions/ --wsi_root slides/
```

### Pool annotated cells onto spots

```bash
python -m gutdecoder.reader.spot_pooling <SampleID> --feature-col cell_type
```

### Cell-level samples from Xenium experiments

`reader/xenium_cells.py` reads a Xenium output folder (`experiment.xenium`, `cell_feature_matrix.h5`,
`cells.parquet`) with its post-Xenium H&E and alignment matrix, using the same columns of
`metadata/xenium_directory.xlsx` as the HEST reader (`directory`, `Directory`, `PostHnE`,
`alignment`, `crop_100_um`, `run`, `Slide`, `Roi`). Each ROI becomes a HEST-style folder with one
observation per cell instead of pseudo-spots:

```
xenium_data/XeniumPR1_cell/slide1/ROI1/
  aligned_adata.h5ad        raw counts per cell; obsm['spatial'] = H&E pixel (x, y)
  aligned_fullres_HE.tif    symlink to the H&E image
  metrics.json              pixel sizes, image size, cell/gene counts, Xenium run info
  patches/ROI1.h5           cell-centred crops; barcode == aligned_adata.obs_names
  spatial_plots/cells.png
```

Cells outside the H&E image, inside the `crop_100_um` exclusion regions, or with zero counts are
dropped. The output can be passed straight to `create_benchmark_data_multislide` and the benchmark.

```bash
python -m gutdecoder.reader.xenium_cells XeniumPR1S1ROI1 XeniumPR1S1ROI2 --target-patch-size 32
# resample to a fixed resolution, as HEST does: 64 px at 0.5 µm/px = 32 µm crops
python -m gutdecoder.reader.xenium_cells XeniumPR1S1ROI1 --target-patch-size 64 --target-pixel-size 0.5
```

```python
from gutdecoder.reader.xenium_cells import process_xenium_directory, build_xenium_cell_sample
from gutdecoder.utils.prepare_eval_data import create_benchmark_data_multislide

process_xenium_directory(sample_ids=["XeniumPR1S1ROI1", "XeniumPR1S1ROI2"], target_patch_size=32)
create_benchmark_data_multislide("eval/data/XeniumPR1_cell", K=4, prefix="XeniumPR",
                                 base_root="xenium_data/XeniumPR1_cell", slide_subdirs=["slide1"])
```

### Stain normalisation

```python
from gutdecoder.stain_norm import build_reference, batch_normalize

build_reference(slide_paths=["ref1.ome.tiff", "ref2.ome.tiff"], output_path="reference.tiff")
batch_normalize("raw_slides/", "normalised_slides/", reference="reference.tiff", method="macenko")
```

## Supported encoders

`conch_v1`, `conch_v1_5`, `uni_v1`, `uni_v2`, `ctranspath`, `phikon`, `phikon_v2`, `h0_mini`, `hibou_large`, `kaiko_base_8`, `remedis`, `resnet50`, `gigapath`, `virchow`, `virchow2`, `hoptimus0`, `hoptimus1`, `gpfm`, `gemma4-e4b`, `gemma4-26b`, and through TRIDENT `kaiko-vitb16`, `kaiko-vits8`, `kaiko-vits16`, `kaiko-vitl14`, `lunit-vits8`, `musk`, `midnight12k`, `openmidnight`, `genbio-pathfm` and `keep`.


## Acknowledgements

We thank the Mahmood Lab for HEST and TRIDENT.

### Cell-centred patches and training

The Broad challenge notebook workflow is available as package functions and a CLI.
Install the Zarr reader with `pip install -e '.[spatialdata]'`. Input stores use
`anucleus` (expression and `obs['cell_id']`), `HE_nuc_original` (integer nucleus
labels), and `HE_original` (RGB image in native H&E coordinates). Gene symbols
come from `var['gene_symbols']`; pass `gene_symbol_col=None` to retain gene IDs.

```bash
python -m gutdecoder.bench.cell_centered prepare raw_zarr/ eval/broad_cells/ \
  --sample-ids UC1_NI UC1_I UC6_NI UC6_I --target-patch-size 32
python -m gutdecoder.bench.cell_centered train eval/broad_cells/ results/cell_models/ \
  --encoder resnet50 --weights-root eval/fm_v1 --device cpu
```

Preparation writes `patches/<sample>.h5`, `adata/<sample>.h5ad`, a common
`var_genes.json`, and `splits/train_<fold>.csv` / `test_<fold>.csv`. Patch barcodes
retain the expression table's observation names, including variable-length IDs.
Coordinates use native image pixels: `coords` stores crop top-left positions and
`centers` stores cell locations. Edge crops are padded with zeros so the cell
stays at the centre. A 32 px crop is not rescaled during patching; the selected
encoder's transforms determine its input size. Missing nucleus labels raise an
error instead of assigning artificial locations.

For multiple sections from one patient, use patient-held-out splits:

```python
from gutdecoder.utils.cell_centered import prepare_cell_centered_dataset
from gutdecoder.bench.cell_centered import train_cell_centered

prepare_cell_centered_dataset(
    "raw_zarr/", "eval/broad_cells/",
    sample_ids=["UC1_NI", "UC1_I", "UC6_NI", "UC6_I"],
    groups={"UC1_NI": "UC1", "UC1_I": "UC1", "UC6_NI": "UC6", "UC6_I": "UC6"},
    target_patch_size=32,
)
train_cell_centered("eval/broad_cells/", "results/cell_models/", encoder="resnet50")
```

`prepare_cell_sample(image, adata, output_dir, sample_id)` also accepts an HWC
uint8 array (including lazy arrays) and AnnData with native `(x, y)` coordinates
in `obsm['spatial']`, without SpatialData. Use `size_subset` and `seed` for
reproducible per-sample subsampling. `n_folds` partitions all samples or patient
groups, with each appearing in one test fold; the default holds each group out
once. Existing outputs require `overwrite=True`, and existing split CSVs must
be moved aside before rebuilding. After changing patches, use `overwrite=True`
when training to regenerate embeddings.

Training reuses GutDecoder's encoder and regression implementations, writes the
standard `split*/model.pkl` bundles and `results_kfold.json`, and supports the
existing inference workflow. It preserves expression values by default because
the challenge targets are already normalized. For raw counts, explicitly set
`library_size_normalize=True` and `normalize=True` as appropriate. Encoder weights
follow the existing benchmark layout; `custom_encoder` accepts an initialized
GutDecoder inference encoder for offline use. Tissue sections from one patient
should always share a group when reporting patient-level generalization.
