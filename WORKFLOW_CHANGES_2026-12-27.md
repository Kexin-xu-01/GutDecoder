# Workflow changes, 27 Dec 2026

Paths are relative to `/project/gutdecoder/kxu`. Scripts are in `hest/code`.

## What changed

| Commit | Change |
|---|---|
| gutdecoder `6997c84` | Cell-type classification from cell-centred patches (`cell_centered classify`) |
| gutdecoder `b6b9941` | Xenium cells and labelled (Baysor/niche) cells are now two separate sample folders: `*_cell` and `*_celltype` |
| gutdecoder `f6255e2` | Patch files can store coordinates only (`coords_only`); pixels are read from the slide |
| gutdecoder `7cbf928` | True values are saved once per dataset in `_targets/`, not in every `inference_dump.pkl`; `load_xenium_dataset` skips HEST's whole-slide cells; QC tables can reuse finished rows (`reuse_existing=True`) |
| hest `9f12a8e` | PR12/PR13 configs, and a script to evaluate trained models on new runs |
| hest `c16b7d0` | Script and configs for cell-centred patches |
| hest, **not committed** | `03_read_xenium.py` no longer writes `aligned_cells.h5ad`; `01_copy_aligned_tif.sh` links instead of copying |

Data clean-up (not in git; each change is listed in `dedup_log_2026-12-27_*.tsv`):

- `xenium/he/xenium/tif/*.tif` are links to `hest/xenium_data/.../aligned_fullres_HE.tif`.
- Most `hest/eval/data/*/patches/*.h5` are links to `hest/xenium_data/.../patches/`.
- 235 unlabelled `aligned_cells.h5ad` files were deleted. Labelled ones were kept.

## Workflow now

**1. Read a Xenium run:** `01_read_data/03_read_xenium.sh`, as before. No `aligned_cells.h5ad` is written.

**2. Link the H&E images:** `bash 06_process_he/01_prep_he/01_copy_aligned_tif.sh`

**3. Segment and patch:** `02_prepare_data/01_segment_tissue.sh`, then `02_patch_tissue.sh`.
New patches store coordinates only, to save space. For images, set `coords_only: false` under `patching:`.

**4. Prepare benchmark data:** `02_prepare_data/03_prepare_eval_data_single_run.sh`.
Set this in the YAML, otherwise the patches are copied again (`XeniumPR13.yaml` still has `false`):

```yaml
symlink: true
```

**5. Benchmark:** same command as before. Results now look like this:

```
run_<id>/<dataset>/_targets/targets_<hash>.npy             true values, shared by all encoders
run_<id>/<dataset>/<encoder>/split0/inference_dump.pkl     predictions, sample IDs, barcodes
```

**6. Plot or analyse:** `visualise_pred` works with old and new runs. In your own code, replace `pickle.load`:

```python
from gutdecoder.utils.inference_dump import load_inference_dump
d = load_inference_dump(path)      # d["preds_all"], d["targets_all"]
```

**7. Evaluate on a new run:** set the config in `07_run_inference/04_evaluate.sh`, then submit it.

### Cell-centred workflow (new)

1. Create samples with `01_read_data/11_read_xenium_cell_centered/`, or:
   ```bash
   python -m gutdecoder.reader.xenium_cells XeniumPR1S1ROI1 --target-patch-size 32 --coords-only
   ```
   Add `--outputs expression` or `--outputs cell_type` to build only one of the two folders.
2. Build the dataset from `*_cell` with `create_benchmark_data_multislide`, or from `*_celltype` with
   `create_cell_label_dataset` (`dataset_type: cell_type` in the step 4 YAML).
3. Run the benchmark for expression, or classify cell types:
   ```bash
   python -m gutdecoder.bench.cell_centered classify <dataset_dir> <results_dir> --encoder uni_v2 --weights-root <fm_v1>
   ```

The PR11 configs have a temporary `overwrite: true`. Set it back to `false` once those samples are rebuilt.

## Convert old files (optional)

```bash
# Old benchmark runs: started on 27 Dec; safe to rerun, finished dumps are skipped
python -m gutdecoder.utils.inference_dump hest/eval/ST_pred_results/run_* --apply --workers 3

# Old patch files: checks every patch against the slide, then drops the images
python -m gutdecoder.reader.patch_storage hest/xenium_data/<run>/slide1/*/patches/*.h5 --in-place
```

## Rules

- **Do not move or delete `hest/xenium_data` samples.** Links and coords-only patches read from them.
- **Copy `_targets/` together with the encoder folders** when you move results.
- **Restart notebooks** after updating. Old code fails on new dumps with `KeyError: 'targets_all'`.
- **Do not use `he_x`/`he_y` from HEST's own cell table** (`load_cells=True`); they are not aligned to the H&E.
- HEST's own `H5PatchDataset` cannot read coords-only patches; use the GutDecoder benchmark.
