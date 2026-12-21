import os
import json
import gc
import joblib
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import math

import scanpy as sc

from hest.bench.utils.file_utils import read_assets_from_h5
from gutdecoder.bench.fusion import fuse_embeddings, read_slide_embedding
from gutdecoder.config import RESULTS_ROOT as _DEFAULT_RESULTS_ROOT
from loguru import logger


def load_models_from_directories(base_path):
    """
    Load all trained regression models (one model for each cross-validation split)
    Load 'model.pkl' from each directory within the base_path.

    :param base_path: The parent directory containing split subdirectories.
    :return: A dictionary where keys are directory names and values are the loaded models.
    """

    models = {}
    for name in os.listdir(base_path):
        dir_path = os.path.join(base_path, name)
        if os.path.isdir(dir_path):
            model_path = os.path.join(dir_path, 'model.pkl')
            if os.path.exists(model_path):
                models[name] = joblib.load(model_path)
                logger.info(f"Loaded model from {model_path}")
            else:
                logger.warning(f"'model.pkl' not found in {dir_path}")

    return models


def load_gene_list(dir_models_and_results):
    """
    Load the gene list from a specified JSON file for a given dataset.

    Args:
        dataset_name (str): Dataset name (folder under eval_data_dir).
        gene_list_name (str): Name of the JSON file inside the dataset folder (e.g. "full_panel_genes.json").
        eval_data_dir (str or Path): Root directory containing dataset folders.

    Returns:
        gene_list: list of genes.
    """
    gene_json_path = Path(os.path.join(dir_models_and_results, "split0/summary.json"))
    logger.info(f"Loading gene list from {gene_json_path}")

    if not gene_json_path.exists():
        raise FileNotFoundError(f"summary.json not found at {gene_json_path}")
    
    with open(gene_json_path, "r") as f:
        data = json.load(f)   

    gene_names = [entry["name"] for entry in data["pearson_corrs"]]

    logger.info(f"Loaded {len(gene_names)} genes")
    return gene_names

def predict_and_aggregate_models(X_test, results_dir):
    """
    Load models from the given directory, make predictions on the test set (X_test),
    aggregate the predictions by averaging, and set negative predictions to 0.

    Args:
    - X_test (np.array): The test data to make predictions on.
    - results_dir (str): Directory containing the saved models.

    Returns:
    - np.array: The aggregated predictions.
    """

    models = load_models_from_directories(results_dir)
    return predict_with_models(X_test, models)


def predict_with_models(X_test, models):
    """Predict using already-loaded models, preserving their order and arithmetic."""
    predictions = []
    model_names = []

    for split_name in models.keys():
        model_names.append(split_name)
        if "pca_pipeline" in models[split_name]:
            logger.info('Applying scaling + PCA')
            X_test_transformed = models[split_name]['pca_pipeline'].transform(X_test)
        else:
            X_test_transformed = X_test

        preds = models[split_name]['regression_model'].predict(X_test_transformed)
        predictions.append(preds)

    # Stack the predictions 
    predictions = np.stack(predictions)
    logger.info(f"Predictions shape: {predictions.shape}")

    # Aggregate predictions by calculating the mean across all models
    average_predictions = np.mean(predictions, axis=0)

    sd_predictions = np.std(predictions, axis=0)

    return average_predictions, sd_predictions, predictions, model_names


def _load_training_config(dir_models_and_results, slide_emb_dir):
    """Read split0/config.json and check slide_emb_dir matches how the models were trained."""
    config_path = os.path.join(dir_models_and_results, "split0", "config.json")
    with open(config_path, "r") as f:
        args_dict = json.load(f)
    # Runs from before slide fusion existed have no slide_emb_root in their config.
    trained_with_fusion = args_dict.get("slide_emb_root") is not None
    if trained_with_fusion and slide_emb_dir is None:
        raise ValueError(
            f"Models in {dir_models_and_results} were trained with slide fusion "
            f"({args_dict['fusion']}), so slide_emb_dir is required."
        )
    if not trained_with_fusion and slide_emb_dir is not None:
        raise ValueError(
            f"Models in {dir_models_and_results} were trained on tile embeddings only, "
            f"but slide_emb_dir was given."
        )
    return config_path, args_dict, trained_with_fusion


def infer(
    test_embed_dir: str,
    model_directory_path: str,
    out_dir: str,
    results_root: str = _DEFAULT_RESULTS_ROOT,
    slide_emb_dir: str = None,
):
    """
    Find all sample_name.h5 files under `test_embed_dir`, run inference for each sample,
    and save predictions as .h5ad files under out_dir/adata/.
    Returns a list of saved file paths.

    Args:
        test_embed_dir: directory containing <sample_name>.h5 embedding files.
        model_directory_path: path relative to results_root containing trained models.
        out_dir: directory where output .h5ad files are written.
        results_root: root directory where training results are stored.
        slide_emb_dir: directory containing <sample_name>.h5 slide embeddings. Required
            when the models were trained with slide fusion, and must be None otherwise.
    """

    os.makedirs(out_dir, exist_ok=True)

    if os.path.isdir(test_embed_dir):
        sample_paths = sorted(glob.glob(os.path.join(test_embed_dir, "*.h5")))
    else:
        raise ValueError(f"test_embed_dir must be a directory. Got: {test_embed_dir!r}")

    if not sample_paths:
        raise FileNotFoundError(f"No .h5 files found in {test_embed_dir!r}")

    dir_models_and_results = os.path.join(results_root, model_directory_path)

    logger.info(f"Using models from {dir_models_and_results}")

    # Load training configuration parameters once
    config_path, args_dict, trained_with_fusion = _load_training_config(dir_models_and_results, slide_emb_dir)

    models = load_models_from_directories(dir_models_and_results)
    gene_names = load_gene_list(dir_models_and_results)
    saved_paths = []

    for sample_path in sample_paths:
        # Extract sample name (without extension) from the file path
        name_data = os.path.splitext(os.path.basename(sample_path))[0]
        logger.info(f"Running inference for {name_data}")
        logger.debug(f"Sample path: {sample_path}")

        logger.debug(f"Fetching embedding for {name_data}")
        assets, _ = read_assets_from_h5(sample_path)

        # Extract embeddings features for prediction
        X_test = assets['features']
        if trained_with_fusion:
            slide_emb = read_slide_embedding(os.path.join(slide_emb_dir, f"{name_data}.h5"))
            X_test = fuse_embeddings(X_test, slide_emb, args_dict["fusion"])
        logger.debug(f"Embedding shape: {X_test.shape}")

        logger.debug(f"Running regression predictions for {name_data}")
        # Make predictions and aggregate results across cross-validation regression models
        average_predictions, sd_predictions, per_model_predictions, model_names = predict_with_models(X_test, models)

        coords = assets["coords"]  # numpy array shape (N,2)
        logger.debug(f"Coords shape: {coords.shape}")
        assert len(coords) == average_predictions.shape[0], "coords and predictions must have same number of rows"

        # Build prediction DataFrame 
        prediction = pd.DataFrame(
            np.round(average_predictions, 5),
            columns=gene_names
        )

        meta = pd.DataFrame({
            "x": coords[:, 0].astype(int),  # or .astype(float) if subpixel
            "y": coords[:, 1].astype(int)
        })

        meta["barcode"] = meta.apply(lambda r: f"{int(r['x'])}x{int(r['y'])}", axis=1)

        # Normalise coordinates
        patch_pixel = 224

        y_max = meta['y'].max()
        y_min = meta['y'].min()
        x_max = meta['x'].max()
        x_min = meta['x'].min()

        n = ((x_max - x_min) / patch_pixel)
        n = math.ceil(n)

        adata = sc.AnnData(prediction)
        adata.var_names = adata.var_names.astype(str)
        logger.debug(f"First var_names: {list(adata.var_names[:6])}")
        adata.obsm['spatial'] = meta[["x","y"]].values
        adata.obs['in_tissue'] = True
        adata.obs['pxl_col_in_fullres'] = meta['x'].values
        adata.obs['pxl_row_in_fullres'] = meta['y'].values
        adata.obs['array_col'] = np.arange(len(adata.obs)) % n
        adata.obs['array_row'] = np.arange(len(adata.obs)) // n
        adata.obs.index = [str(row).zfill(3) + 'x' + str(col).zfill(3) for row, col in  zip(adata.obs['array_row'], adata.obs['array_col'])]

        # Add SD into layers
        # layers must be same shape as adata.X: (n_obs, n_vars)
        adata.layers['pred_sd'] = sd_predictions

        # Negative predictions are kept: clipping them, or sc.pp.filter_cells(min_counts=1),
        # would drop many spots.
        # filter out spots where all genes are predicted zero
        nonzero_mask = (np.abs(adata.X).sum(axis=1) > 0)
        adata = adata[nonzero_mask].copy()

        pred_sd = np.asarray(adata.layers["pred_sd"])

        adata.var["mean_expression"] = prediction.mean(axis=0)

        # Mean SD per gene (across spots)
        adata.var["mean_pred_sd_per_gene"] = pred_sd.mean(axis=0)

        # Mean SD per spot (across genes)
        adata.obs["mean_pred_sd_per_spot"] = pred_sd.mean(axis=1)

        out_filename = f"{name_data}.h5ad"
        out_path = os.path.join(out_dir, 'adata')
        os.makedirs(out_path, exist_ok=True)
        out_file = os.path.join(out_path, out_filename)
        adata.write(out_file)

        logger.info(f"Prediction adata saved: {out_path}")

        del average_predictions, X_test, assets, prediction, sd_predictions, per_model_predictions, model_names
        gc.collect()

        saved_paths.append(out_path)

    from gutdecoder.utils.provenance import write_manifest
    write_manifest(Path(out_dir) / "inference_manifest.json",
                   {"model_directory": dir_models_and_results, "training_config": args_dict,
                    "model_names": list(models)},
                   [config_path, *sample_paths, *Path(dir_models_and_results).glob("*/model.pkl")])
    logger.info(f"Finished processing {len(sample_paths)} sample(s)")
    return saved_paths

# Evaluation on paired H&E + spatial transcriptomics data
#
# `evaluate` is for held-out samples that have both patches and measured expression, for
# example a new Xenium run prepared with reader/xenium_cells.py or utils/prepare_eval_data.py.
# It embeds the patches with the encoder the models were trained on, predicts with every
# split model, and scores the predictions against the measured expression with the same
# normalisation and metrics as the benchmark.


def _decode_barcodes(raw):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.asarray(raw).ravel()]


def _discover_paired_samples(data_dir, sample_ids=None):
    """Return [(sample_id, patches_path, expr_path)] for samples with patches/<id>.h5 and adata/<id>.h5ad."""
    data_dir = Path(data_dir)
    patches = {p.stem: p for p in sorted((data_dir / "patches").glob("*.h5"))}
    exprs = {p.stem: p for p in sorted((data_dir / "adata").glob("*.h5ad"))}
    if sample_ids is None:
        sample_ids = sorted(patches.keys() & exprs.keys())
        unpaired = sorted(patches.keys() ^ exprs.keys())
        if unpaired:
            logger.warning(f"Skipping samples without both patches/<id>.h5 and adata/<id>.h5ad: {unpaired}")
    else:
        sample_ids = list(sample_ids)
        missing = [s for s in sample_ids if s not in patches or s not in exprs]
        if missing:
            raise FileNotFoundError(
                f"Samples without both patches/<id>.h5 and adata/<id>.h5ad in {data_dir}: {missing}"
            )
    if not sample_ids:
        raise FileNotFoundError(f"No paired samples found under {data_dir}/patches and {data_dir}/adata")
    return [(s, patches[s], exprs[s]) for s in sample_ids]


def _read_sample_embeddings(embed_path, patch_path):
    """Embeddings, barcodes and coords of one sample, in patch order."""
    assets, _ = read_assets_from_h5(str(embed_path))
    key = next((k for k in ("embeddings", "features") if k in assets), None)
    if key is None:
        raise KeyError(f"No 'embeddings' or 'features' in {embed_path}. Keys: {list(assets)}")
    X = np.asarray(assets[key], dtype=np.float32)

    raw_barcodes = assets.get("barcodes", assets.get("barcode"))
    if raw_barcodes is None:
        # Embeddings written without barcodes (e.g. by TRIDENT) follow the patch file's order.
        import h5py
        with h5py.File(patch_path, "r") as f:
            bc_key = next((k for k in ("barcode", "barcodes") if k in f), None)
            if bc_key is None:
                raise KeyError(f"Neither {embed_path} nor {patch_path} stores patch barcodes")
            raw_barcodes = f[bc_key][:]
    barcodes = _decode_barcodes(raw_barcodes)
    if len(barcodes) != len(X):
        raise ValueError(f"{embed_path}: {len(X)} embeddings but {len(barcodes)} barcodes")
    coords = assets.get("coords")
    return X, barcodes, None if coords is None else np.asarray(coords)


def _load_observed(expr_path, barcodes, genes, normalize, library_size_normalize):
    """Measured expression for `barcodes` x `genes`, normalised as gutdecoder.bench.st_dataset.load_adata does."""
    from gutdecoder.bench.st_dataset import library_size_norm_adata, log_adata

    adata = sc.read_h5ad(expr_path)
    adata.obs_names = adata.obs_names.astype(str)
    missing_barcodes = pd.Index(barcodes).difference(adata.obs_names)
    if len(missing_barcodes):
        raise KeyError(
            f"{len(missing_barcodes)} patch barcodes are not observations of {expr_path}, "
            f"e.g. {list(missing_barcodes[:5])}"
        )
    missing_genes = [g for g in genes if g not in adata.var_names]
    if missing_genes:
        raise KeyError(
            f"{len(missing_genes)} of the models' {len(genes)} genes are not in {expr_path}: {missing_genes[:20]}"
        )
    adata = adata[barcodes]
    obs = adata.obs.copy()
    spatial = np.asarray(adata.obsm["spatial"]) if "spatial" in adata.obsm else None
    # Same order as training: subset cells, subset genes, library-size normalise, log1p.
    adata = adata[:, genes]
    if library_size_normalize:
        adata = library_size_norm_adata(adata)
    if normalize:
        adata = log_adata(adata)
    return adata.to_df().values.astype(np.float64), obs, spatial


def _embed_samples(samples, embed_dir, encoder_name, weights_root, custom_encoder,
                   batch_size, num_workers, device, overwrite):
    """Embed patches with the benchmark's own extraction code, skipping cached samples."""
    todo = [(sid, p) for sid, p, _ in samples
            if overwrite or not (Path(embed_dir) / f"{sid}.h5").is_file()]
    skipped = len(samples) - len(todo)
    if skipped:
        logger.info(f"Reusing {skipped} cached embedding file(s) in {embed_dir}")
    if not todo:
        return

    import torch
    from types import SimpleNamespace
    from gutdecoder.bench.benchmark import _extract_sample_embeddings, get_bench_weights
    from gutdecoder.bench.cpath_model_zoo.inference_models import inf_encoder_factory

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if custom_encoder is not None:
        encoder = custom_encoder
    else:
        if weights_root is None:
            raise ValueError("weights_root is required to load the encoder (not found in the training config)")
        encoder = inf_encoder_factory(encoder_name)(get_bench_weights(weights_root, encoder_name))
    encoder.eval()
    encoder.to(device)
    args = SimpleNamespace(batch_size=batch_size, num_workers=num_workers)
    os.makedirs(embed_dir, exist_ok=True)
    for sid, patch_path in todo:
        logger.info(f"Embedding {sid} with {encoder_name}")
        embed_path = os.path.join(embed_dir, f"{sid}.h5")
        _extract_sample_embeddings(str(patch_path), embed_path, encoder, args, device)


def _metrics_table(results, label):
    """One row per gene from a trainer._compute_metrics result."""
    return pd.DataFrame({
        "gene": [d["name"] for d in results["pearson_corrs"]],
        f"pearson_{label}": [d["pearson_corr"] for d in results["pearson_corrs"]],
        f"spearman_{label}": [d["spearman_corr"] for d in results["spearman_corrs"]],
    }).set_index("gene")


def evaluate(
    data_dir: str,
    model_directory_path: str,
    out_dir: str,
    results_root: str = _DEFAULT_RESULTS_ROOT,
    sample_ids=None,
    encoder: str = None,
    weights_root: str = None,
    embed_dir: str = None,
    slide_emb_dir: str = None,
    custom_encoder=None,
    normalize: bool = None,
    library_size_normalize: bool = None,
    batch_size: int = None,
    num_workers: int = None,
    device: str = None,
    overwrite: bool = False,
):
    """Predict expression for paired H&E/ST samples whose patches already exist, and score it.

    Args:
        data_dir: folder holding ``patches/<sample_id>.h5`` (HEST patch file with ``barcode``)
            and ``adata/<sample_id>.h5ad`` (measured counts; obs names = patch barcodes). This is
            the layout of a benchmark dataset and of ``reader/xenium_cells.py`` outputs.
        model_directory_path: trained ``<run>/<dataset>/<encoder>`` folder with ``split*/model.pkl``,
            relative to ``results_root`` or absolute.
        out_dir: where predictions and metrics are written.
        sample_ids: samples to evaluate; default every paired sample in ``data_dir``.
        encoder: encoder name; default the model folder's name (``custom_encoder`` if one is given).
        weights_root: encoder weights root; default the training config's ``weights_root``.
        embed_dir: embedding cache; default ``<out_dir>/embeddings``. Existing ``<sample_id>.h5``
            files are reused unless ``overwrite``. Files holding ``features`` (TRIDENT) are accepted.
        slide_emb_dir: slide embeddings; required exactly when the models used slide fusion.
        custom_encoder: an initialised inference encoder, as for the benchmark.
        normalize, library_size_normalize: override the training config's target normalisation.
            Leave unset to score against expression processed as during training.

    Writes to ``out_dir``:
        results.json            ensemble (mean of split models) metrics over all cells pooled,
                                same schema as a benchmark split's results.json
        results_kfold.json      each split model scored on the pooled data, merged as in the
                                benchmark (pearson_mean/std across models, per-gene mean/std)
        summary.json            pooled ensemble metrics plus counts and settings
        per_sample_results.csv  ensemble pearson/spearman mean and std per sample
        per_gene_results.csv    per-gene pearson/spearman, pooled and per sample
        per_sample/<id>.json    ensemble metrics for one sample
        adata/<id>.h5ad         X = ensemble predictions, layers['observed'] = measured expression
                                (normalised as the targets), layers['pred_sd'] = SD across models,
                                obs copied from the input adata
        inference_dump.pkl      preds_all, targets_all, test_sample_ids, test_sample_barcodes
        evaluation_manifest.json

    Returns the pooled ensemble results dict.
    """
    from gutdecoder.bench.benchmark import merge_fold_results
    from gutdecoder.bench.trainer import _compute_metrics
    from hest.bench.utils.file_utils import save_pkl
    from operator import itemgetter

    dir_models_and_results = os.path.join(results_root, model_directory_path)
    logger.info(f"Evaluating models from {dir_models_and_results} on {data_dir}")
    config_path, args_dict, trained_with_fusion = _load_training_config(dir_models_and_results, slide_emb_dir)

    if normalize is None:
        normalize = args_dict.get("normalize", True)
    if library_size_normalize is None:
        library_size_normalize = args_dict.get("library_size_normalize", True)
    if custom_encoder is not None:
        encoder_name = encoder or "custom_encoder"
    else:
        encoder_name = encoder or os.path.basename(os.path.normpath(dir_models_and_results))
    weights_root = weights_root or args_dict.get("weights_root")
    batch_size = batch_size or args_dict.get("batch_size", 128)
    num_workers = args_dict.get("num_workers", 1) if num_workers is None else num_workers
    embed_dir = embed_dir or os.path.join(out_dir, "embeddings")
    logger.info(f"Encoder: {encoder_name}; targets: library_size_normalize={library_size_normalize}, "
                f"log1p={normalize}")

    models = load_models_from_directories(dir_models_and_results)
    if not models:
        raise FileNotFoundError(f"No split*/model.pkl found in {dir_models_and_results}")
    genes = load_gene_list(dir_models_and_results)

    samples = _discover_paired_samples(data_dir, sample_ids)
    logger.info(f"Evaluating {len(samples)} sample(s): {[s for s, _, _ in samples]}")
    _embed_samples(samples, embed_dir, encoder_name, weights_root, custom_encoder,
                   batch_size, num_workers, device, overwrite)

    os.makedirs(os.path.join(out_dir, "adata"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "per_sample"), exist_ok=True)

    all_preds, all_obs, all_model_preds = [], [], []
    sample_rows, gene_tables, all_barcodes, inputs = [], [], [], [config_path]
    for sid, patch_path, expr_path in samples:
        embed_path = os.path.join(embed_dir, f"{sid}.h5")
        X, barcodes, coords = _read_sample_embeddings(embed_path, patch_path)
        if trained_with_fusion:
            X = fuse_embeddings(X, read_slide_embedding(os.path.join(slide_emb_dir, f"{sid}.h5")),
                                args_dict["fusion"])
        y, obs, spatial = _load_observed(expr_path, barcodes, genes, normalize, library_size_normalize)

        mean_pred, sd_pred, per_model, model_names = predict_with_models(X, models)
        results, _ = _compute_metrics(mean_pred, y, genes)
        results["n_obs"] = len(y)
        with open(os.path.join(out_dir, "per_sample", f"{sid}.json"), "w") as f:
            json.dump(results, f, sort_keys=True, indent=4)
        sample_rows.append({
            "sample_id": sid, "n_obs": len(y),
            **{k: results[k] for k in ("pearson_mean", "pearson_std", "spearman_mean", "spearman_std",
                                       "r2_score_q2", "l2_error_q2")},
        })
        gene_tables.append(_metrics_table(results, sid))
        logger.info(f"{sid}: {len(y)} obs, pearson_mean={results['pearson_mean']:.4f}")

        pred_adata = sc.AnnData(
            X=mean_pred.astype(np.float32),
            obs=obs,
            var=pd.DataFrame(index=pd.Index(genes, dtype=str)),
        )
        pred_adata.layers["observed"] = y.astype(np.float32)
        pred_adata.layers["pred_sd"] = sd_pred.astype(np.float32)
        if spatial is not None:
            pred_adata.obsm["spatial"] = spatial
        if coords is not None:
            pred_adata.obsm["patch_coords"] = coords
        pred_adata.uns["model_directory"] = dir_models_and_results
        pred_adata.uns["model_names"] = list(model_names)
        pred_adata.write(os.path.join(out_dir, "adata", f"{sid}.h5ad"))

        all_preds.append(mean_pred)
        all_obs.append(y)
        all_model_preds.append(per_model)
        all_barcodes.append(barcodes)
        inputs += [patch_path, expr_path, embed_path]
        del X, per_model
        gc.collect()

    preds_all = np.concatenate(all_preds)
    targets_all = np.concatenate(all_obs)
    model_preds_all = np.concatenate(all_model_preds, axis=1)  # (n_models, n_obs, n_genes)

    pooled, _ = _compute_metrics(preds_all, targets_all, genes)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(pooled, f, sort_keys=True, indent=4)

    per_model_results = [_compute_metrics(model_preds_all[i], targets_all, genes)[0]
                         for i in range(len(model_names))]
    kfold = merge_fold_results(per_model_results)
    kfold["model_names"] = list(model_names)
    kfold["pearson_corrs"] = sorted(kfold["pearson_corrs"], key=itemgetter("mean"), reverse=True)
    with open(os.path.join(out_dir, "results_kfold.json"), "w") as f:
        json.dump(kfold, f, sort_keys=True, indent=4)

    summary = {
        "n_samples": len(samples), "n_obs": int(len(targets_all)), "n_genes": len(genes),
        "sample_ids": [s for s, _, _ in samples], "encoder": encoder_name,
        "model_directory": dir_models_and_results, "model_names": list(model_names),
        "normalize": normalize, "library_size_normalize": library_size_normalize,
        "ensemble": pooled,
        "split_models_pearson_mean": kfold["pearson_mean"],
        "split_models_pearson_std": kfold["pearson_std"],
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, sort_keys=True, indent=4)

    pd.DataFrame(sample_rows).to_csv(os.path.join(out_dir, "per_sample_results.csv"), index=False)
    gene_df = _metrics_table(pooled, "pooled")
    gene_df["pearson_split_models_mean"] = pd.Series({d["name"]: d["mean"] for d in kfold["pearson_corrs"]})
    gene_df["pearson_split_models_std"] = pd.Series({d["name"]: d["std"] for d in kfold["pearson_corrs"]})
    gene_df = gene_df.join(gene_tables).sort_values("pearson_pooled", ascending=False)
    gene_df.to_csv(os.path.join(out_dir, "per_gene_results.csv"))

    save_pkl(os.path.join(out_dir, "inference_dump.pkl"), {
        "preds_all": preds_all, "targets_all": targets_all,
        "test_sample_ids": [s for s, _, _ in samples], "test_sample_barcodes": all_barcodes,
    })

    from gutdecoder.utils.provenance import write_manifest
    write_manifest(Path(out_dir) / "evaluation_manifest.json",
                   {"data_dir": str(data_dir), "embed_dir": str(embed_dir), "slide_emb_dir": slide_emb_dir,
                    "encoder": encoder_name, "training_config": args_dict,
                    "normalize": normalize, "library_size_normalize": library_size_normalize,
                    "model_names": list(models)},
                   [*inputs, *Path(dir_models_and_results).glob("*/model.pkl")])

    logger.info(f"Pooled ensemble pearson_mean={pooled['pearson_mean']:.4f} "
                f"(split models: {kfold['pearson_mean']:.4f} ± {kfold['pearson_std']:.4f}); "
                f"results in {out_dir}")
    return pooled


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Predict expression from embeddings, or evaluate on paired H&E/ST data")
    commands = parser.add_subparsers(dest="command", required=True)

    pred = commands.add_parser("predict", help="Predict from existing embeddings (no ground truth)")
    pred.add_argument("test_embed_dir")
    pred.add_argument("model_directory_path")
    pred.add_argument("out_dir")
    pred.add_argument("--results-root", default=_DEFAULT_RESULTS_ROOT)
    pred.add_argument("--slide-emb-dir")

    ev = commands.add_parser("evaluate", help="Embed ready-made patches, predict and score against measured expression")
    ev.add_argument("data_dir", help="folder with patches/<id>.h5 and adata/<id>.h5ad")
    ev.add_argument("model_directory_path", help="<run>/<dataset>/<encoder>, relative to --results-root or absolute")
    ev.add_argument("out_dir")
    ev.add_argument("--results-root", default=_DEFAULT_RESULTS_ROOT)
    ev.add_argument("--sample-ids", nargs="+")
    ev.add_argument("--encoder")
    ev.add_argument("--weights-root")
    ev.add_argument("--embed-dir")
    ev.add_argument("--slide-emb-dir")
    ev.add_argument("--log-normalize", dest="normalize", choices=["true", "false"])
    ev.add_argument("--library-size-normalize", choices=["true", "false"])
    ev.add_argument("--batch-size", type=int)
    ev.add_argument("--num-workers", type=int)
    ev.add_argument("--device")
    ev.add_argument("--overwrite", action="store_true")

    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "predict":
        return infer(args["test_embed_dir"], args["model_directory_path"], args["out_dir"],
                     results_root=args["results_root"], slide_emb_dir=args["slide_emb_dir"])
    for key in ("normalize", "library_size_normalize"):
        if args[key] is not None:
            args[key] = args[key] == "true"
    return evaluate(**args)


if __name__ == "__main__":
    main()
