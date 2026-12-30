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
| 5. Embedding and regression | `bench/` | Embeds patches with a foundation model and trains ridge, random forest, XGBoost, MLP or hurdle regressors per split |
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

#### Hurdle models for genes with many zeros

`method: hurdle_ridge` and `method: hurdle_mlp` split each gene into two parts: the probability that it
is detected (value > 0), and its level when detected. The prediction is `P(detected) * level`, on the
same scale as the other methods, so results, plots and `infer`/`evaluate` work as usual.

| Method | Detection | Level | Compare with |
|---|---|---|---|
| `hurdle_ridge` | logistic regression per gene | ridge on detected rows (`alpha` applies here) | `ridge` |
| `hurdle_mlp` | shared network, one output per gene | same network, second output per gene | `mlp_torch` |

Targets must be non-negative with real zeros, so do not z-score them. In `hurdle_ridge`, genes detected in
no more training rows than there are features use their mean level; the log lists them. Genes are fitted
in batches, on the GPU when there is one.

Change the `hurdle_mlp` network with `method_params` in the config file, e.g.
`method_params: {hidden_dims: [512], dropout: 0.5, n_nets: 3}`; `bench/hurdle.py:HurdleMLP` lists the settings.

For tuning and analysis, set `save_hurdle_parts: true` (`--save-hurdle-parts` in
`bench.cell_centered train`). Each `split<i>/` then also gets:

- `hurdle_parts.npz`: `p_detect`, `level` and `genes`; rows are in the order of `inference_dump.pkl`
- `hurdle_metrics.json`: per-gene detection rate, AUROC and average precision of detection, and Pearson of
  the level on detected rows

### Classify patches

`bench/classification.py` trains a classifier on the same patch embeddings and splits. The label is any
`obs` column of the dataset's `adata/<id>.h5ad`, such as a cell type or niche.

```python
from gutdecoder.bench.classification import benchmark_classification, load_predictions

run_dir, results, failed = benchmark_classification(
    "eval/data/<dataset>", "eval/classification_results", ["uni_v2", "virchow2"],
    label_col="cell_type", embed_dir="eval/ST_data_emb")
load_predictions(run_dir / "<dataset>" / "uni_v2" / "split0")   # sample_id, barcode, label, pred, prob_<class>
```

Each run gets its own `run_<time>/` folder with the same files as an expression run. Differences in content:

- `results.json`, `results_kfold.json`: accuracy, balanced accuracy, macro/weighted F1, macro AUROC, per-class
  metrics and confusion matrix instead of per-gene correlations
- `enc_results.json`, `dataset_results.*`: encoders ranked by macro F1; the CSV has one row per metric
- `inference_dump.pkl`: `preds_all` holds class probabilities, `targets_all` the true class (0/1 per class),
  and `classes` names the columns

Plot a run into its `plots/` folder, as `generate_all_plots` does for expression runs:

```python
from gutdecoder.vis.classification import generate_classification_plots

generate_classification_plots(run_dir)   # encoder=... to show another model than the best macro F1
```

It writes the counterparts of the expression plots with F1 instead of Pearson (`model_comparison`,
`class_barplot`, `per_sample`, `per_sample_by_<metadata>`, `f1_vs_<metadata>`, `pred/<sample>.pdf`) and
`confusion_matrix`, `precision_recall`, `per_sample_class_f1`, `per_sample_outcome`, `class_separation` and
`spatial_overview`, plus `plots.pdf` with all of them. See `vis/classification.py` for what each one shows.

### Limit neuron calls on neuron-free tissue

`bench/hierarchical.py` classifies neuron niche / glia niche / other from embeddings that `bench/classification.py`
has saved. Cut-offs are chosen on training samples only, without using which ROIs contain neurons. Variants (one or two
stages, several patch sizes, smoothing, group filter) are compared on the same held-out patients, with false calls on
neuron-free ROIs. `bench/niche_neighbourhood.py` counts cells per radius and describes ganglia, to choose distances:

```bash
python -m gutdecoder.bench.niche_neighbourhood --config <config.yaml>
python -m gutdecoder.bench.hierarchical --config <config.yaml>   # -> <run>/<dataset>/comparison.csv
python -m gutdecoder.bench.niche_eval <run>/<dataset>/<encoder> --target "Neural niche (neuron-containing)"
```

The last command reports any classification run per ROI, with false calls on neuron-free ROIs.

#### Slides with H&E only

`bench/he_niche.py` trains the same models on a grid of points instead of cells (`grid`, `embed`, `compare`, `fit`), with an
optional 112 um scan that limits the detailed patches to tiles that may hold ENS. `inference/he_slides.py` applies them to
slides without transcriptomics (`check`, `predict`, `summary`). `plot` shows them next to the Xenium
section of the same block. Training and new patients are reported apart, and slide labels are only used by `check` and `summary`. Scans of one block from
different labs (`slides.sources`) are separate slides. Config:
`/project/gutdecoder/kxu/hest/code/10_classification/02_config/ENS_he_only.yaml`.

The optional step `nuclei` segments the slides with CellViT through HEST (`pip install cellvit-light`, weights in
`slides.nuclei.weights`). It does not change the calls: `summary` adds the number, size and CellViT class of the nuclei in each
called group (`ganglia_nuclei.csv`) and repeats its table with group sizes in nuclei (`metrics_nuclei.csv`). CellViT has no
class for neurons or glia. For any single slide:

```bash
python -m gutdecoder.wrappers.cellvit_wrapper slide.ndpi nuclei.parquet --weights CellViT-SAM-H-x40.pth --work-dir tmp/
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

### Evaluate on paired H&E and Xenium data

When held-out samples have both patches and measured expression, `evaluate` embeds the
patches with the encoder the models were trained on and predicts with every split model. It then
scores the predictions against the measured expression, normalised the way the training config
normalised its targets. The input folder uses the benchmark dataset layout:
`patches/<id>.h5` (with `barcode`) and `adata/<id>.h5ad` (obs names = patch barcodes). Both
`reader/xenium_cells.py` and `utils/prepare_eval_data.py` write this layout.

```bash
python -m gutdecoder.inference.inference evaluate eval/data/XeniumPR6_cell run_<id>/XeniumPR1_cell/uni_v2 eval_out/ \
  --embed-dir eval/ST_data_emb/XeniumPR6_cell/uni_v2
```

```python
from gutdecoder.inference.inference import evaluate

evaluate("eval/data/XeniumPR6_cell", "run_<id>/XeniumPR1_cell/uni_v2", "eval_out/")
```

The encoder defaults to the model folder's name and its weights to the training config's
`weights_root`. Embeddings are cached in `--embed-dir` (default `<out_dir>/embeddings`) and reused
unless `--overwrite` is given. `--sample-ids` limits the samples. `--log-normalize` /
`--library-size-normalize` override the target normalisation. Outputs:

| File | Contents |
|---|---|
| `results.json` | Ensemble (mean of split models) on all cells pooled; same schema as a benchmark split's `results.json` (per-gene Pearson/Spearman, means, L2 and R² quartiles) |
| `results_kfold.json` | Each split model scored on the same data and merged as in the benchmark (`pearson_mean`/`pearson_std` across models, per-gene mean/std). Undefined correlations (constant genes) are skipped and counted in `n_undefined`; `pearson_std_splits` and `pearson_std_genes` are the SDs over models and over genes |
| `summary.json` | Pooled ensemble metrics, counts and settings |
| `per_sample_results.csv`, `per_sample/<id>.json` | Ensemble metrics per sample |
| `per_gene_results.csv` | Per-gene Pearson/Spearman pooled, per split model and per sample |
| `adata/<id>.h5ad` | `X` = predictions, `layers['observed']`, `layers['pred_sd']`, input `obs` and `obsm['spatial']` |
| `inference_dump.pkl` | `preds_all`, `targets_all`, sample IDs and barcodes, as in the benchmark |

Benchmark runs store the true values once per dataset, in `<run>/<dataset>/_targets/`, instead of in
every encoder's `inference_dump.pkl`. Read dumps with
`gutdecoder.utils.inference_dump.load_inference_dump(path)`, which returns `targets_all` for old and new
dumps alike. Convert old runs with `python -m gutdecoder.utils.inference_dump <run_dir> --apply`.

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
dropped.

Rows with a labelled h5ad in the `h5ad` column (for example Baysor segmentations, or the niche
files with `cell_centroid_x/y` and `niches`) also get a second, independent cell-type folder.
Its observations are the labelled cells themselves, with patches centred on their own micron
centroids (aligned to the H&E with the sample's experiment pixel size and alignment matrix).
Xenium cells are never matched to labelled cells; expression stays on Xenium's segmentation and
transcript assignment.

```
xenium_data/XeniumPR1_celltype/slide1/ROI1/
  aligned_adata.h5ad        labelled cells, no genes; obs['cell_type'] + other annotation columns
  patches/ROI1.h5           crops centred on the labelled cells; barcode == aligned_adata.obs_names
  metrics.json              as above, plus cell_type_counts and label_annotation_col
  spatial_plots/cell_type.png
```

`--annotation-col` (default `CellAnnotation.Level0`) becomes `obs['cell_type']`; when it is
missing, `predicted.id`, `cell_type` or `niches` is used, in that order. The other
`CellAnnotation*` / `Annotation_Level*` / `predicted.id` / `cell_type` / `niche` columns are
kept. Unlabelled cells are dropped unless `--keep-unlabelled`. `--label-suffix` (default
`_celltype`) names the folder and `--outputs expression` / `--outputs cell_type` builds only one
of the two.

```bash
python -m gutdecoder.reader.xenium_cells XeniumPR1S1ROI1 XeniumPR1S1ROI2 --target-patch-size 32
# resample to a fixed resolution, as HEST does: 64 px at 0.5 µm/px = 32 µm crops
python -m gutdecoder.reader.xenium_cells XeniumPR1S1ROI1 --target-patch-size 64 --target-pixel-size 0.5
```

```python
from gutdecoder.reader.xenium_cells import process_xenium_directory
from gutdecoder.utils.prepare_eval_data import create_benchmark_data_multislide
from gutdecoder.utils.cell_centered import create_cell_label_dataset

process_xenium_directory(sample_ids=["XeniumPR1S1ROI1", "XeniumPR1S1ROI2"], target_patch_size=32)
# expression benchmark (Xenium cells)
create_benchmark_data_multislide("eval/data/XeniumPR1_cell", K=4, prefix="XeniumPR",
                                 base_root="xenium_data/XeniumPR1_cell", slide_subdirs=["slide1"])
# cell-type dataset (labelled cells); no gene selection, patient-held-out splits
create_cell_label_dataset("eval/data/XeniumPR1_celltype", "xenium_data/XeniumPR1_celltype",
                          prefix="XeniumPR", slide_subdirs=["slide1"])
```

### Storing patch coordinates instead of images

`patch_hest_samples` stores coordinates only by default (`coords_only=False` stores images). The
cell-centred commands store every image (`img`) unless given `coords_only=True` (`--coords-only`).
Coords-only files keep only coordinates, barcodes and the slide path,
like TRIDENT, and patches are cropped from the slide while they are embedded. The crops come from the
same code, so pixels are identical; this is checked on a sample of patches when the file is
written. Benchmark, classification and `evaluate` accept both kinds of file.

```python
patch_hest_samples(root)                                               # HEST pseudo-spot patches
process_xenium_directory(sample_ids=["XeniumPR1S1ROI1"], coords_only=True)  # Xenium cells
```

```bash
python -m gutdecoder.reader.xenium_cells XeniumPR1S1ROI1 --coords-only
python -m gutdecoder.bench.cell_centered prepare raw_zarr/ eval/broad_cells/ --coords-only

# existing patch files: compare every patch with the slide, then drop the images
python -m gutdecoder.reader.patch_storage xenium_data/XeniumPR1/slide1/*/patches/*.h5 --output-dir coords_only/
python -m gutdecoder.reader.patch_storage xenium_data/XeniumPR1/slide1/*/patches/*.h5 --in-place
```

- Keep the slide (and, for HEST patches, the sample folder) where it is: its absolute path is stored
  in the file's `image_path` attribute. A missing slide, or one whose file size changed, raises an error.
- `patch_hest_samples` still needs temporary space for one sample's images, because HEST writes them
  before they are dropped.
- Embedding reads the slide, so it can be slower; raise `num_workers` if needed.
- HEST's own `H5PatchDataset` needs `img` and cannot read coords-only files.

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

### Cell-type classification from cell-centred patches

Each cell-centred patch of a cell-type dataset (`create_cell_label_dataset`, built from the
`*_celltype` folders) is one classification example. A patch's label is `obs[label_col]`
(default `cell_type`) of `adata/<sample>.h5ad` for the same barcode, so labels and patches both
come from the labelled segmentation. Embeddings are cached in the dataset folder,
as `<dataset>/<encoder>/<sample>.h5`. Name each dataset folder after its patch configuration (e.g.
`XeniumPR11_cell_centered_112_um_25_mpp`): embeddings made from other patches are refused, and
incomplete ones from an interrupted run are made again.

```bash
python -m gutdecoder.bench.cell_centered classify eval/data/XeniumPR11_celltype results/cell_types/ \
  --encoder uni_v2 --weights-root eval/fm_v1 --label-col cell_type --method logistic
```

```python
from gutdecoder.bench.cell_classification import classify_cell_types

classify_cell_types("eval/data/XeniumPR11_celltype", "results/cell_types", encoder="uni_v2",
                    label_col="niches_ENS_split", max_train_per_class=20000)
```

- `--method` is `logistic` (the default; standardised embeddings with class-balanced weights),
  `knn` or `mlp`. `--dimreduce PCA` adds PCA before the classifier.
- Unlabelled cells are skipped. Classes with fewer than `--min-cells-per-class` training cells
  are dropped from that split, and test cells of classes the model has not seen are counted
  but not scored.
- Each `split<i>/` holds `model.pkl` (pipeline and class order), `predictions.csv` (barcode,
  true label, prediction and per-class probabilities) and `results.json` (accuracy, balanced
  accuracy, macro/weighted F1, macro one-vs-rest AUROC, per-class metrics and the confusion
  matrix). `results_kfold.json` gives the mean and std over splits, per-class F1 and the summed
  confusion matrix.
