import json

import numpy as np
import pandas as pd
import pytest

from gutdecoder.bench.benchmark import merge_fold_results
from gutdecoder.utils.regenerate_result import regenerate_all_results

NAN = float("nan")
GENES = {"a": [.2, .4, .6], "b": [.1, NAN, .3], "c": [NAN, NAN, NAN]}  # Pearson of each split
PER_SPLIT = [.15, .4, .45]  # over the genes that are defined in the split


def _splits(genes, per_split):
    return [{"pearson_mean": m, "pearson_corrs": [{"name": g, "pearson_corr": v[i]} for g, v in genes.items()]}
            for i, m in enumerate(per_split)]


def test_merge_skips_and_counts_undefined_correlations():
    merged = merge_fold_results(_splits(GENES, PER_SPLIT))

    genes = {g["name"]: g for g in merged["pearson_corrs"]}
    assert genes["b"]["mean"] == pytest.approx(.2) and genes["b"]["std"] == pytest.approx(.1)
    assert np.isnan(genes["c"]["mean"])
    assert merged["pearson_mean"] == pytest.approx(np.mean(PER_SPLIT))
    assert merged["pearson_std"] == merged["pearson_std_splits"] == pytest.approx(np.std(PER_SPLIT))
    assert merged["pearson_std_genes"] == pytest.approx(np.std([.4, .2]))  # genes a and b
    assert merged["n_undefined_per_split"] == [1, 2, 1] and merged["n_undefined"] == 4
    # Never-defined genes sort last, and do not disturb the order of the others.
    assert [g["name"] for g in merged["pearson_corrs"]] == ["a", "b", "c"]
    json.dumps(merged)


def test_merge_without_undefined_values_is_unchanged():
    genes = {"a": [.2, .4], "b": [.6, .2]}
    merged = merge_fold_results(_splits(genes, [.4, .3]))

    assert merged["pearson_mean"] == np.mean([.4, .3]) and merged["pearson_std"] == np.std([.4, .3])
    assert {g["name"]: (g["pearson_corrs"], g["mean"], g["std"]) for g in merged["pearson_corrs"]} == {
        k: (v, np.mean(v), np.std(v)) for k, v in genes.items()}
    assert merged["n_undefined"] == 0


def test_regenerate_reports_the_same_sds_as_the_benchmark(tmp_path):
    # An older result: a single NaN gene made the mean of its split NaN.
    folder = tmp_path / "run" / "ds" / "enc"
    folder.mkdir(parents=True)
    kfold = {"pearson_corrs": [{"name": g, "pearson_corrs": v, "mean": NAN, "std": NAN} for g, v in GENES.items()],
             "mean_per_split": [NAN, NAN, NAN], "pearson_mean": NAN, "pearson_std": NAN}
    (folder / "results_kfold.json").write_text(json.dumps(kfold))

    for _ in range(2):  # running it again changes nothing
        regenerate_all_results(tmp_path / "run")
        result = json.loads((tmp_path / "run" / "ds" / "enc_results.json").read_text())["results"][0]
        assert result["pearson_mean"] == pytest.approx((.4 + .2) / 2)  # over genes
        assert result["pearson_std"] == result["pearson_std_splits"] == pytest.approx(np.std(PER_SPLIT))
        assert result["pearson_std_genes"] == pytest.approx(np.std([.4, .2]))
        table = pd.read_csv(tmp_path / "run" / "dataset_results.csv")
        assert table.columns.tolist() == ["dataset", "enc_mean", "enc_std", "enc_std_genes", "enc_std_splits"]
        assert table.iloc[0, 1:].tolist() == pytest.approx([.3, np.std(PER_SPLIT), np.std([.4, .2]), np.std(PER_SPLIT)])
        assert result["n_undefined"] == 4
