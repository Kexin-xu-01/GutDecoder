from argparse import Namespace
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from loguru import logger

from gutdecoder.bench.benchmark import BenchmarkConfig, _fit_split, _parse_args, _resolve_args, predict_single_split


@pytest.fixture
def warnings_log():
    messages = []
    handler = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler)


def test_fit_split_passes_alpha_to_ridge():
    rng = np.random.default_rng(0)
    X_train, X_test = rng.normal(size=(40, 8)), rng.normal(size=(10, 8))
    y_train, y_test = rng.normal(size=(40, 2)), rng.normal(size=(10, 2))
    args = SimpleNamespace(dimreduce=None, seed=0, method="ridge", alpha=7.0)

    _, _, bundle, _, _ = _fit_split(X_train, X_test, y_train, y_test, args, genes=["a", "b"])

    assert bundle["regression_model"].alpha == 7.0


def test_resolve_args_order():
    cli = Namespace(seed=1, method="ridge", alpha=None)
    args = _resolve_args(cli, {"method": "xgboost"})

    assert args.seed == 1
    assert args.method == "xgboost"
    assert args.alpha == BenchmarkConfig().alpha


def test_resolve_args_config_wins_and_warns(tmp_path, warnings_log):
    config = tmp_path / "config.yaml"
    config.write_text("seed: 5\nmethod: ridge\nnot_a_setting: 1\n")
    cli = Namespace(seed=5, method="xgboost", config=str(config))

    args = _resolve_args(cli, {})

    assert args.method == "ridge"
    assert len(warnings_log) == 2
    assert "method='xgboost' was passed via CLI" in warnings_log[0]
    assert "not_a_setting" in warnings_log[1]


def test_custom_encoder_does_not_turn_on_overwrite_for_later_runs(tmp_path):
    for name in ("train.csv", "test.csv"):
        (tmp_path / name).write_text("sample_id,patches_path,expr_path\n")
    args = Namespace(**asdict(BenchmarkConfig()))
    args.embed_dataroot = str(tmp_path / "embeddings")

    # No gene list exists, so the run stops right after the embedding step.
    with pytest.raises(FileNotFoundError):
        predict_single_split(
            str(tmp_path / "train.csv"), str(tmp_path / "test.csv"), args,
            str(tmp_path / "out"), "ds", "custom_encoder", device="cpu",
            bench_data_root=str(tmp_path), custom_encoder=None, extract_tiles=False,
        )

    assert args.overwrite is False


@pytest.mark.parametrize("argv, expected", [
    ([], None),
    (["--log_normalize", "true"], True),
    (["--log_normalize", "false"], False),
    # Old name and old spelling still work, and "False" now really means False.
    (["--normalize", "False"], False),
    (["--normalize", "True"], True),
])
def test_log_normalize_flag(argv, expected):
    assert _parse_args(argv).normalize is expected


@pytest.mark.parametrize("value, expected", [("true", True), ("false", False), ("0", False)])
def test_library_size_normalize_flag(value, expected):
    assert _parse_args(["--library_size_normalize", value]).library_size_normalize is expected


def test_normalize_flag_rejects_typos():
    with pytest.raises(SystemExit):
        _parse_args(["--log_normalize", "flase"])


@pytest.mark.parametrize("text, expected", [
    ("log_normalize: false\n", False),
    ("log_normalize: true\n", True),
    ("log_normalize: 'false'\n", False),
    ("normalize: false\n", False),  # old key still works
])
def test_config_file_accepts_log_normalize(tmp_path, text, expected):
    config = tmp_path / "config.yaml"
    config.write_text(text + "library_size_normalize: 'no'\n")

    args = _resolve_args(Namespace(config=str(config)), {})

    assert args.normalize is expected
    assert args.library_size_normalize is False


def test_config_file_rejects_conflicting_normalize_keys(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("log_normalize: true\nnormalize: false\n")

    with pytest.raises(ValueError, match="both log_normalize"):
        _resolve_args(Namespace(config=str(config)), {})


def test_encoders_of_a_dataset_share_true_values(tmp_path, monkeypatch):
    import pickle

    from gutdecoder.bench import benchmark as module
    from gutdecoder.utils.inference_dump import load_inference_dump

    splits = tmp_path / "data" / "ds" / "splits"
    splits.mkdir(parents=True)
    for name in ("train_0.csv", "test_0.csv", "train_1.csv", "test_1.csv"):
        (splits / name).write_text("sample_id,patches_path,expr_path\n")
    (splits.parent / "genes.json").write_text('{"genes": ["a", "b"]}')
    y_test = np.random.default_rng(1).normal(size=(10, 2))

    def split_assets(*args, **kwargs):
        rng = np.random.default_rng()  # embeddings differ between encoders, true values do not
        return ({"train": {"embeddings": rng.normal(size=(20, 4)), "adata": rng.normal(size=(20, 2))},
                 "test": {"embeddings": rng.normal(size=(10, 4)), "adata": y_test.copy()}},
                ["s1"], [[str(i) for i in range(10)]])

    monkeypatch.setattr(module, "_load_split_assets", split_assets)
    monkeypatch.setattr(module, "get_path", str)
    args = Namespace(**asdict(BenchmarkConfig()))
    args.bench_data_root, args.embed_dataroot = str(tmp_path / "data"), str(tmp_path / "embeddings")
    args.gene_list, args.dimreduce, args.method, args.alpha = "genes.json", None, "ridge", 1.0
    run = tmp_path / "run"

    module.benchmark_grid(args, "cpu", ["enc1", "enc2"], ["ds"], str(run), None, "concat")

    assert len(list((run / "ds" / "_targets").iterdir())) == 1
    predictions = []
    for encoder in ("enc1", "enc2"):
        path = run / "ds" / encoder / "split0" / "inference_dump.pkl"
        assert "targets_all" not in pickle.loads(path.read_bytes())
        dump = load_inference_dump(path)
        np.testing.assert_array_equal(dump["targets_all"], y_test)
        assert dump["test_sample_ids"] == ["s1"]
        predictions.append(dump["preds_all"])
    assert not np.array_equal(*predictions)


def _run_split(tmp_path, monkeypatch, method, save_parts):
    from gutdecoder.bench import benchmark as module

    for name in ("train.csv", "test.csv"):
        (tmp_path / name).write_text("sample_id,patches_path,expr_path\n")
    (tmp_path / "genes.json").write_text('{"genes": ["a", "b"]}')
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = np.where(X[:, :2] + rng.normal(size=(80, 2)) > 0, 3 + X[:, 2:], 0).clip(0)
    assets = {"train": {"embeddings": X[:60], "adata": y[:60]}, "test": {"embeddings": X[60:], "adata": y[60:]}}
    monkeypatch.setattr(module, "_load_split_assets",
                        lambda *a, **k: (assets, ["s1"], [[str(i) for i in range(20)]]))
    args = Namespace(**asdict(BenchmarkConfig()))
    args.embed_dataroot, args.gene_list = str(tmp_path / "embeddings"), "genes.json"
    args.dimreduce, args.method, args.save_hurdle_parts = None, method, save_parts
    out = tmp_path / method
    module.predict_single_split(
        str(tmp_path / "train.csv"), str(tmp_path / "test.csv"), args, str(out), "ds", "enc", device="cpu",
        bench_data_root=str(tmp_path), custom_encoder=None, extract_tiles=False)
    return out


@pytest.mark.parametrize("method", ["hurdle_ridge", "hurdle_mlp"])
def test_hurdle_outputs_match_other_methods_unless_parts_requested(tmp_path, monkeypatch, method):
    import json

    from gutdecoder.utils.inference_dump import load_inference_dump

    ridge = _run_split(tmp_path, monkeypatch, "ridge", False)
    files = {p.name for p in ridge.iterdir()}
    hurdle = _run_split(tmp_path, monkeypatch, method, True)
    assert {p.name for p in hurdle.iterdir()} == files | {"hurdle_parts.npz", "hurdle_metrics.json"}

    dump = load_inference_dump(hurdle / "inference_dump.pkl")
    with np.load(hurdle / "hurdle_parts.npz") as parts:
        np.testing.assert_allclose(parts["p_detect"] * parts["level"], dump["preds_all"], rtol=1e-4, atol=1e-5)
        assert parts["genes"].tolist() == ["a", "b"]
    assert [d["name"] for d in json.loads((hurdle / "hurdle_metrics.json").read_text())] == ["a", "b"]

    # The same folder without the setting: no extra files, not even old ones.
    hurdle = _run_split(tmp_path, monkeypatch, method, False)
    assert {p.name for p in hurdle.iterdir()} == files
    assert dump.keys() == load_inference_dump(ridge / "inference_dump.pkl").keys()
    for name in ("results.json", "summary.json"):
        assert json.loads((hurdle / name).read_text()).keys() == json.loads((ridge / name).read_text()).keys()


def test_save_hurdle_parts_warns_for_other_methods(tmp_path, monkeypatch, warnings_log):
    out = _run_split(tmp_path, monkeypatch, "ridge", True)
    assert not (out / "hurdle_parts.npz").exists()
    assert any("save_hurdle_parts has no effect" in m for m in warnings_log)


def test_save_hurdle_parts_setting(tmp_path):
    assert BenchmarkConfig().save_hurdle_parts is False
    assert _parse_args(["--save_hurdle_parts", "true"]).save_hurdle_parts is True
    config = tmp_path / "config.yaml"
    config.write_text("save_hurdle_parts: 'true'\n")
    assert _resolve_args(Namespace(config=str(config)), {}).save_hurdle_parts is True
