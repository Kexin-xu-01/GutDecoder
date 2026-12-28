"""Train the notebook's cell-level workflow using GutDecoder's benchmark engine."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace


def train_cell_centered(dataset_dir, results_dir, *, encoder="resnet50", weights_root="eval/fm_v1",
                        embed_dir=None, method="ridge", alpha=None, seed=1,
                        batch_size=256, num_workers=0, overwrite=False,
                        normalize=False, library_size_normalize=False, dimreduce=None,
                        latent_dim=256, device=None, custom_encoder=None, save_hurdle_parts=False):
    """Embed cells and evaluate all saved folds with the existing model bundles.

    Targets are unchanged by default because the challenge expression table
    is already normalized. Patch sizes are native pixels (32 in the notebook).
    Encoder transforms may resize crops for models that require larger inputs.
    Reuses local data and weights; does not download the HEST benchmark dataset.
    Pass an existing InferenceEncoder as ``custom_encoder`` for offline/custom
    features. Results use the standard split*/model.pkl and results_kfold.json
    layout and can be consumed by gutdecoder.inference.inference.infer.
    ``save_hurdle_parts`` also saves P(detected) and level for the hurdle methods.
    """
    dataset_dir = Path(dataset_dir).resolve()
    results_dir = Path(results_dir).resolve()
    split_dir = dataset_dir / "splits"
    train = sorted(split_dir.glob("train_*.csv"))
    test = sorted(split_dir.glob("test_*.csv"))
    expected = {str(i) for i in range(len(train))}
    if (len(train) < 2 or {p.stem[6:] for p in train} != expected
            or {p.stem[5:] for p in test} != expected):
        raise ValueError("Expected at least two paired, consecutively numbered train/test split CSVs")
    if not (dataset_dir / "var_genes.json").is_file():
        raise FileNotFoundError(dataset_dir / "var_genes.json")
    # Heavy model dependencies are imported only when training is requested.
    import torch
    from gutdecoder.bench.benchmark import BenchmarkConfig, predict_folds, set_seed

    args = SimpleNamespace(**asdict(BenchmarkConfig()))
    args.seed, args.method, args.alpha = seed, method, alpha
    args.batch_size, args.num_workers, args.overwrite = batch_size, num_workers, overwrite
    args.normalize, args.library_size_normalize = normalize, library_size_normalize
    args.dimreduce, args.latent_dim = dimreduce, latent_dim
    args.save_hurdle_parts = save_hurdle_parts
    args.gene_list = "var_genes.json"
    args.bench_data_root, args.results_dir = str(dataset_dir.parent), str(results_dir)
    args.weights_root = str(weights_root)
    args.embed_dataroot = str(Path(embed_dir).resolve() if embed_dir else dataset_dir / "ST_data_emb")
    model_name = "custom_encoder" if custom_encoder is not None else encoder
    set_seed(seed)
    return predict_folds(args, str(results_dir), model_name, dataset_dir.name,
                         torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")),
                         str(dataset_dir), None, "concat", custom_encoder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare Broad SpatialData Zarr samples")
    prepare.add_argument("data_dir")
    prepare.add_argument("output_dir")
    prepare.add_argument("--sample-ids", nargs="+")
    prepare.add_argument("--target-patch-size", type=int, default=32)
    prepare.add_argument("--size-subset", type=int)
    prepare.add_argument("--n-folds", type=int)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--overwrite", action="store_true")
    prepare.add_argument("--coords-only", action="store_true",
                         help="Store patch coordinates, not images; patches are read from the Zarr store when needed")
    train = commands.add_parser("train", help="Embed cells and train regressors")
    train.add_argument("dataset_dir")
    train.add_argument("results_dir")
    train.add_argument("--encoder", default="resnet50")
    train.add_argument("--weights-root", default="eval/fm_v1")
    train.add_argument("--embed-dir")
    train.add_argument("--method", default="ridge")
    train.add_argument("--alpha", type=float)
    train.add_argument("--save-hurdle-parts", action="store_true",
                       help="With a hurdle method, also save P(detected), level and their metrics per split")
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--device")
    train.add_argument("--seed", type=int, default=1)
    train.add_argument("--overwrite", action="store_true")
    classify = commands.add_parser("classify", help="Embed cells and classify cell types")
    classify.add_argument("dataset_dir")
    classify.add_argument("results_dir")
    classify.add_argument("--label-col", default="cell_type")
    classify.add_argument("--encoder", default="resnet50")
    classify.add_argument("--weights-root", default="eval/fm_v1")
    classify.add_argument("--embed-dir")
    classify.add_argument("--method", choices=["logistic", "knn", "mlp"], default="logistic")
    classify.add_argument("--no-class-weight", dest="class_weight", action="store_const", const=None,
                          default="balanced", help="Do not reweight classes by inverse frequency")
    classify.add_argument("--min-cells-per-class", type=int, default=10)
    classify.add_argument("--max-train-per-class", type=int)
    classify.add_argument("--dimreduce", choices=["PCA"])
    classify.add_argument("--latent-dim", type=int, default=256)
    classify.add_argument("--batch-size", type=int, default=256)
    classify.add_argument("--num-workers", type=int, default=0)
    classify.add_argument("--device")
    classify.add_argument("--seed", type=int, default=1)
    classify.add_argument("--overwrite", action="store_true")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "prepare":
        from gutdecoder.utils.cell_centered import prepare_cell_centered_dataset
        return prepare_cell_centered_dataset(**args)
    if command == "classify":
        from gutdecoder.bench.cell_classification import classify_cell_types
        return classify_cell_types(**args)
    return train_cell_centered(**args)


if __name__ == "__main__":
    main()
