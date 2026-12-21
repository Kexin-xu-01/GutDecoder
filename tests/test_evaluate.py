import json

import h5py
import joblib
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

from gutdecoder.inference.inference import evaluate, main

GENES = ["g1", "g2", "g3"]


def _write_models(results, n_features=4, n_splits=2, **config):
    rng = np.random.default_rng(0)
    for i in range(n_splits):
        split = results / f"split{i}"
        split.mkdir(parents=True)
        cfg = {"slide_emb_root": None, "fusion": None, "normalize": False,
               "library_size_normalize": False, "weights_root": None, **config}
        (split / "config.json").write_text(json.dumps(cfg))
        (split / "summary.json").write_text(json.dumps({"pearson_corrs": [{"name": g} for g in GENES]}))
        reg = Ridge().fit(rng.normal(size=(30, n_features)), rng.normal(size=(30, len(GENES))))
        joblib.dump({"regression_model": reg}, split / "model.pkl")


def _write_sample(data_dir, embed_dir, sid, n=12, seed=0):
    """patches/<sid>.h5 with barcodes, adata/<sid>.h5ad with counts (extra gene, shuffled cells),
    and a TRIDENT-style embedding file holding only `features` and `coords`."""
    rng = np.random.default_rng(seed)
    barcodes = [f"{sid}_cell{i}" for i in range(n)]
    (data_dir / "patches").mkdir(parents=True, exist_ok=True)
    (data_dir / "adata").mkdir(parents=True, exist_ok=True)
    embed_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(data_dir / "patches" / f"{sid}.h5", "w") as f:
        f["barcode"] = np.array(barcodes, dtype=object).reshape(-1, 1).astype("S")
        f["coords"] = np.arange(2 * n).reshape(n, 2)
    counts = rng.poisson(5, size=(n, len(GENES) + 1)).astype(np.float32)
    adata = sc.AnnData(counts, obs=pd.DataFrame({"cell_type": ["a", "b"] * (n // 2)}, index=barcodes),
                       var=pd.DataFrame(index=["extra", *GENES]))
    adata.obsm["spatial"] = rng.uniform(0, 100, size=(n, 2))
    order = rng.permutation(n)
    adata[order].copy().write(data_dir / "adata" / f"{sid}.h5ad")
    features = rng.normal(size=(n, 4)).astype(np.float32)
    with h5py.File(embed_dir / f"{sid}.h5", "w") as f:
        f["features"] = features
        f["coords"] = np.arange(2 * n).reshape(n, 2)
    return barcodes, counts[:, 1:], features


def test_evaluate_scores_ensemble_against_observed(tmp_path):
    models_dir = tmp_path / "results" / "run" / "ds" / "uni_v2"
    _write_models(models_dir)
    data, emb, out = tmp_path / "data", tmp_path / "emb", tmp_path / "out"
    bc1, y1, x1 = _write_sample(data, emb, "s1", seed=1)
    bc2, y2, x2 = _write_sample(data, emb, "s2", seed=2)

    pooled = evaluate(str(data), "run/ds/uni_v2", str(out), results_root=str(tmp_path / "results"),
                      embed_dir=str(emb))

    models = [joblib.load(models_dir / f"split{i}" / "model.pkl")["regression_model"] for i in range(2)]
    expected = np.mean([m.predict(np.vstack([x1, x2])) for m in models], axis=0)
    observed = np.vstack([y1, y2])
    for j, gene in enumerate(GENES):
        got = next(d["pearson_corr"] for d in pooled["pearson_corrs"] if d["name"] == gene)
        assert got == pytest.approx(pearsonr(observed[:, j], expected[:, j])[0])

    pred = sc.read_h5ad(out / "adata" / "s1.h5ad")
    assert pred.obs_names.tolist() == bc1
    assert pred.var_names.tolist() == GENES
    np.testing.assert_allclose(pred.layers["observed"], y1)
    np.testing.assert_allclose(pred.X, expected[:12], rtol=1e-5)
    assert pred.obs["cell_type"].tolist() == ["a", "b"] * 6
    assert pred.obsm["spatial"].shape == (12, 2)

    kfold = json.loads((out / "results_kfold.json").read_text())
    assert len(kfold["mean_per_split"]) == 2
    assert {d["name"] for d in kfold["pearson_corrs"]} == set(GENES)
    per_sample = pd.read_csv(out / "per_sample_results.csv")
    assert per_sample.sample_id.tolist() == ["s1", "s2"]
    assert per_sample.n_obs.tolist() == [12, 12]
    per_gene = pd.read_csv(out / "per_gene_results.csv", index_col=0)
    assert {"pearson_pooled", "pearson_s1", "pearson_s2", "pearson_split_models_mean"} <= set(per_gene.columns)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_obs"] == 24 and summary["encoder"] == "uni_v2"
    assert (out / "inference_dump.pkl").is_file()
    assert (out / "evaluation_manifest.json").is_file()


def test_evaluate_applies_training_normalisation(tmp_path):
    models_dir = tmp_path / "models" / "enc"
    _write_models(models_dir, normalize=True, library_size_normalize=True)
    data, emb = tmp_path / "data", tmp_path / "emb"
    _, y, _ = _write_sample(data, emb, "s1")

    evaluate(str(data), str(models_dir), str(tmp_path / "out"), embed_dir=str(emb))

    pred = sc.read_h5ad(tmp_path / "out" / "adata" / "s1.h5ad")
    expected = np.log1p(y / y.sum(axis=1, keepdims=True) * 1e6)
    np.testing.assert_allclose(pred.layers["observed"], expected, rtol=1e-5)


def test_evaluate_reports_missing_genes(tmp_path):
    models_dir = tmp_path / "models" / "enc"
    _write_models(models_dir)
    data, emb = tmp_path / "data", tmp_path / "emb"
    _write_sample(data, emb, "s1")
    adata = sc.read_h5ad(data / "adata" / "s1.h5ad")
    adata[:, ["extra", "g1"]].copy().write(data / "adata" / "s1.h5ad")

    with pytest.raises(KeyError, match="genes are not in"):
        evaluate(str(data), str(models_dir), str(tmp_path / "out"), embed_dir=str(emb))


def test_evaluate_requires_both_patches_and_expression(tmp_path):
    models_dir = tmp_path / "models" / "enc"
    _write_models(models_dir)
    data, emb = tmp_path / "data", tmp_path / "emb"
    _write_sample(data, emb, "s1")
    (data / "adata" / "s1.h5ad").unlink()

    with pytest.raises(FileNotFoundError):
        evaluate(str(data), str(models_dir), str(tmp_path / "out"), embed_dir=str(emb))
    with pytest.raises(FileNotFoundError, match="s1"):
        evaluate(str(data), str(models_dir), str(tmp_path / "out"), embed_dir=str(emb), sample_ids=["s1"])


def test_cli_evaluate_overrides_normalisation(tmp_path):
    models_dir = tmp_path / "models" / "enc"
    _write_models(models_dir, normalize=True, library_size_normalize=True)
    data, emb = tmp_path / "data", tmp_path / "emb"
    _, y, _ = _write_sample(data, emb, "s1")

    main(["evaluate", str(data), str(models_dir), str(tmp_path / "out"), "--embed-dir", str(emb),
          "--log-normalize", "false", "--library-size-normalize", "false"])

    pred = sc.read_h5ad(tmp_path / "out" / "adata" / "s1.h5ad")
    np.testing.assert_allclose(pred.layers["observed"], y)


def make_adata():
    import anndata as ad
    result = ad.AnnData(np.array([[1., 2.], [3., 4.], [5., 6.]]),
                        obs=pd.DataFrame({"cell_id": [7, 2, 4]}, index=["cell-z", "a", "long-β-cell"]),
                        var=pd.DataFrame({"gene_symbols": ["G1", "G2"]}, index=["id1", "id2"]))
    result.obsm["spatial"] = np.array([[3, 2], [0, 0], [4, 4]])
    return result


def test_train_then_evaluate_on_held_out_cells(tmp_path):
    """Embeds held-out patches with the training encoder, end to end on CPU."""
    import torch
    from gutdecoder.bench.cell_centered import train_cell_centered
    from gutdecoder.utils.cell_centered import create_cell_splits, prepare_cell_sample

    class TinyEncoder(torch.nn.Module):
        precision = torch.float32

        @staticmethod
        def eval_transforms(image):
            return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255

        def forward(self, images):
            return images.mean(dim=(2, 3))

    train_data, test_data = tmp_path / "train", tmp_path / "test"
    for i in range(2):
        image = np.arange(6 * 6 * 3, dtype=np.uint8).reshape(6, 6, 3) + i
        prepare_cell_sample(image, make_adata(), train_data, f"s{i}", target_patch_size=3)
    create_cell_splits(train_data)
    (train_data / "var_genes.json").write_text(json.dumps({"genes": ["id1", "id2"]}))
    models = tmp_path / "models"
    train_cell_centered(train_data, models, custom_encoder=TinyEncoder(), device="cpu", batch_size=2)

    image = np.arange(6 * 6 * 3, dtype=np.uint8).reshape(6, 6, 3) + 7
    prepare_cell_sample(image, make_adata(), test_data, "held_out", target_patch_size=3)
    out = tmp_path / "eval"
    evaluate(str(test_data), str(models), str(out), custom_encoder=TinyEncoder(), device="cpu", batch_size=2)

    assert (out / "embeddings" / "held_out.h5").is_file()
    pred = sc.read_h5ad(out / "adata" / "held_out.h5ad")
    assert pred.n_obs == make_adata().n_obs
    assert pred.var_names.tolist() == ["id1", "id2"]
    assert json.loads((out / "summary.json").read_text())["encoder"] == "custom_encoder"
