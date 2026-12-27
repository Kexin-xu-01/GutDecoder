import json
import os
import pickle

import numpy as np
import pytest

from gutdecoder.utils.inference_dump import (TARGETS_DIRNAME, load_inference_dump, main, migrate_dump,
                                             save_inference_dump)


def _dump(seed=0, targets_seed=100, n=6):
    return {"preds_all": np.random.default_rng(seed).normal(size=(n, 3)),
            "targets_all": np.random.default_rng(targets_seed).normal(size=(n, 3)),
            "test_sample_ids": ["s1", "s2"], "test_sample_barcodes": [["a", "b"], np.array(["c"] * (n - 2))],
            "slide_emb_root": None}


def _old_run(root, encoders=("enc1", "enc2")):
    dumps = {}
    for i, encoder in enumerate(encoders):
        path = root / "run" / "ds" / encoder / "split0" / "inference_dump.pkl"
        path.parent.mkdir(parents=True)
        dumps[path] = _dump(seed=i)
        path.write_bytes(pickle.dumps(dumps[path]))
        os.utime(path, (1e9, 1e9))
    return dumps


def test_encoders_share_targets(tmp_path):
    targets_dir = tmp_path / "ds" / TARGETS_DIRNAME
    for i, encoder in enumerate(("enc1", "enc2")):
        original = _dump(seed=i)
        path = tmp_path / "ds" / encoder / "split0" / "inference_dump.pkl"
        save_inference_dump(path, original, targets_dir)
        assert "targets_all" in original  # the caller's dict is left alone
        assert "targets_all" not in pickle.loads(path.read_bytes())
        loaded = load_inference_dump(path)
        np.testing.assert_array_equal(loaded["targets_all"], original["targets_all"])
        np.testing.assert_array_equal(loaded["preds_all"], original["preds_all"])
    assert len(list(targets_dir.iterdir())) == 1

    save_inference_dump(tmp_path / "ds" / "enc1" / "split1" / "inference_dump.pkl", _dump(targets_seed=7), targets_dir)
    assert len(list(targets_dir.iterdir())) == 2


def test_dump_without_targets_dir_is_self_contained(tmp_path):
    save_inference_dump(tmp_path / "d.pkl", _dump())
    assert "targets_all" in pickle.loads((tmp_path / "d.pkl").read_bytes())
    assert "targets_all" in load_inference_dump(tmp_path / "d.pkl")


def test_moved_run_loads_and_missing_targets_are_reported(tmp_path):
    path = tmp_path / "run" / "ds" / "enc" / "split0" / "inference_dump.pkl"
    save_inference_dump(path, _dump(), tmp_path / "run" / "ds" / TARGETS_DIRNAME)
    (tmp_path / "run").rename(tmp_path / "moved")
    path = tmp_path / "moved" / "ds" / "enc" / "split0" / "inference_dump.pkl"
    assert load_inference_dump(path)["targets_all"].shape == (6, 3)
    next((tmp_path / "moved" / "ds" / TARGETS_DIRNAME).iterdir()).unlink()
    with pytest.raises(FileNotFoundError, match="True values"):
        load_inference_dump(path)
    assert "preds_all" in load_inference_dump(path, with_targets=False)


def test_damaged_shared_file_is_rewritten(tmp_path):
    save_inference_dump(tmp_path / "a" / "d.pkl", _dump(), tmp_path / "t")
    shared = next((tmp_path / "t").iterdir())
    shared.write_bytes(shared.read_bytes()[:-8])
    save_inference_dump(tmp_path / "b" / "d.pkl", _dump(), tmp_path / "t")
    np.testing.assert_array_equal(load_inference_dump(tmp_path / "a" / "d.pkl")["targets_all"], _dump()["targets_all"])


def test_migration_is_lossless_and_repeatable(tmp_path):
    old = _old_run(tmp_path)
    run = tmp_path / "run"
    assert main([str(run)]) == 0  # dry run
    assert all("targets_all" in pickle.loads(p.read_bytes()) for p in old)
    assert main([str(run), "--apply"]) == 0
    for path, original in old.items():
        assert "targets_all" not in pickle.loads(path.read_bytes())
        assert path.stat().st_mtime == 1e9
        loaded = load_inference_dump(path)
        for key in ("preds_all", "targets_all"):
            np.testing.assert_array_equal(loaded[key], original[key])
        assert loaded["test_sample_ids"] == original["test_sample_ids"]
        assert migrate_dump(path)[0] == "already shared"
    assert len(list((run / "ds" / TARGETS_DIRNAME).iterdir())) == 1
    assert not list(run.rglob("*.migrating"))


def test_migration_skips_recent_dumps(tmp_path):
    path = next(iter(_old_run(tmp_path)))
    os.utime(path)
    assert migrate_dump(path)[0] == "skipped: recent"
    assert "targets_all" in pickle.loads(path.read_bytes())


def test_plotting_reads_old_and_new_dumps(tmp_path):
    from gutdecoder.vis.visualise_pred import format_inference_with_genes, load_best_model_inference

    old = _old_run(tmp_path)
    run = tmp_path / "run"
    (run / "dataset_results.json").write_text(json.dumps({"results": [{"dataset_name": "ds", "results": [
        {"encoder_name": "enc1", "pearson_mean": 0.1, "pearson_std": 0}, {"encoder_name": "enc2", "pearson_mean": 0.5, "pearson_std": 0}]}]}))
    before = format_inference_with_genes(load_best_model_inference("run", tmp_path)[2], ["g1", "g2", "g3"])
    main([str(run), "--apply"])
    after = format_inference_with_genes(load_best_model_inference("run", tmp_path)[2], ["g1", "g2", "g3"])
    for key in ("preds", "targets"):
        assert before["split0"][key].equals(after["split0"][key])
    expected = list(old.values())[1]["targets_all"]
    np.testing.assert_array_equal(after["split0"]["targets"].to_numpy(), expected)
