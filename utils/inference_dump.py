"""Save and load inference dumps, storing the true values once per dataset of a run.

Every encoder of a benchmark run is tested on the same observations, so `targets_all` used to be
repeated in every encoder's `inference_dump.pkl`. Dumps saved with a `targets_dir` keep it in a
shared file instead, named by its content:

    <run>/<dataset>/_targets/targets_<hash>.npy
    <run>/<dataset>/<encoder>/split<i>/inference_dump.pkl   preds_all, targets_file, sample ids, ...

`targets_file` is relative to the dump, so a run can be moved as a whole. Always read dumps with
`load_inference_dump`: it returns `targets_all` for both layouts.

Convert existing runs (a dry run unless --apply is given):

    python -m gutdecoder.utils.inference_dump <run_dir> [<run_dir> ...] --apply
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np

__all__ = ["TARGETS_DIRNAME", "save_inference_dump", "load_inference_dump", "migrate_dump"]

TARGETS_DIRNAME = "_targets"
DUMP_NAME = "inference_dump.pkl"


def _atomic_write(path: Path, write) -> None:
    """Call write(file) on a temporary file in the same folder, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp files are private; match a normal open()
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _content_hash(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    digest = hashlib.blake2b(f"{array.dtype.str}{array.shape}".encode(), digest_size=12)
    if array.size:
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _save_targets(targets: np.ndarray, targets_dir: Path) -> Path:
    """Write targets to targets_dir unless an identical array is there already."""
    targets = np.ascontiguousarray(targets)
    path = targets_dir / f"targets_{_content_hash(targets)}.npy"
    if path.is_file():
        try:
            if _content_hash(np.load(path, mmap_mode="r")) == path.stem.split("_", 1)[1]:
                return path
        except (OSError, ValueError):
            pass  # unreadable: write it again
    _atomic_write(path, lambda f: np.save(f, targets, allow_pickle=False))
    return path


def save_inference_dump(path, dump: dict, targets_dir=None) -> None:
    """Pickle `dump`; with `targets_dir`, move its `targets_all` to a shared file there."""
    path = Path(path)
    dump = dict(dump)
    if targets_dir is not None and "targets_all" in dump:
        targets = np.asarray(dump.pop("targets_all"))
        if targets.dtype.hasobject:
            raise TypeError("targets_all must be a numeric array")
        shared = _save_targets(targets, Path(targets_dir))
        dump["targets_file"] = os.path.relpath(shared.resolve(), path.parent.resolve())
    _atomic_write(path, lambda f: pickle.dump(dump, f))


def load_inference_dump(path, with_targets: bool = True) -> dict:
    """Load a dump with `targets_all`, whether it is stored in the dump or in a shared file."""
    path = Path(path)
    with open(path, "rb") as f:
        dump = pickle.load(f)
    if with_targets and "targets_all" not in dump and "targets_file" in dump:
        shared = path.resolve().parent / dump["targets_file"]
        if not shared.is_file():
            raise FileNotFoundError(
                f"True values of {path} not found at {shared}. They are shared by all encoders of the "
                f"dataset: copy or move the '{TARGETS_DIRNAME}' folder together with the encoder folders.")
        dump["targets_all"] = np.load(shared, allow_pickle=False)
        if len(dump["targets_all"]) != len(dump["preds_all"]):
            raise ValueError(f"{shared} does not match the predictions in {path}")
    return dump


def _same(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        return a.tolist() == b.tolist() if a.dtype.hasobject else _content_hash(a) == _content_hash(b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _signature(path: Path):
    s = path.stat()
    return s.st_ino, s.st_size, s.st_mtime_ns


def migrate_dump(path, targets_dir=None, min_age_hours: float = 24) -> tuple[str, int]:
    """Move one dump's targets to the shared folder. Returns (status, bytes removed from the dump).

    The new dump is read back and compared with the original before it replaces it. Dumps changed in
    the last `min_age_hours` are skipped, as their run may still be going.
    """
    path = Path(path)
    if path.is_symlink():
        return "skipped: symlink", 0
    before = _signature(path)
    if time.time() - before[2] / 1e9 < min_age_hours * 3600:
        return "skipped: recent", 0
    dump = load_inference_dump(path, with_targets=False)
    if "targets_all" not in dump:
        return "already shared" if "targets_file" in dump else "skipped: no targets", 0
    if type(dump["targets_all"]) is not np.ndarray or dump["targets_all"].dtype.hasobject:
        return "skipped: targets are not a numeric array", 0

    targets_dir = Path(targets_dir) if targets_dir else path.parents[2] / TARGETS_DIRNAME
    staged = path.with_name(f".{path.name}.migrating")
    try:
        save_inference_dump(staged, dump, targets_dir)
        restored = load_inference_dump(staged)
        restored.pop("targets_file")
        if not _same(dump, {k: restored[k] for k in dump if k in restored}):
            return "FAILED: new dump differs from the original", 0
        if _signature(path) != before:
            return "skipped: changed meanwhile", 0
        stat = path.stat()
        os.chmod(staged, stat.st_mode & 0o777)
        os.utime(staged, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        saved = before[1] - staged.stat().st_size
        os.replace(staged, path)
        return "converted", saved
    finally:
        if staged.exists():
            staged.unlink()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Store the true values of benchmark dumps once per dataset")
    parser.add_argument("runs", nargs="+", type=Path, help="Run folders: <run>/<dataset>/<encoder>/split<i>/")
    parser.add_argument("--apply", action="store_true", help="Convert the dumps; default is to list them")
    parser.add_argument("--min-age-hours", type=float, default=24, help="Skip dumps changed more recently")
    parser.add_argument("--workers", type=int, default=1, help="Each needs about twice the dump's size in memory")
    parser.add_argument("--log", type=Path, help="Append one line per dump to this file")
    args = parser.parse_args(argv)

    dumps = sorted(p for run in args.runs for p in run.glob(f"*/*/split*/{DUMP_NAME}"))
    print(f"{len(dumps)} dumps, {sum(p.stat().st_size for p in dumps) / 2**30:.1f} GiB", flush=True)
    if not args.apply:
        print("Dry run: add --apply to convert them")
        return 0

    from concurrent.futures import ProcessPoolExecutor, as_completed
    counts, saved = {}, 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(migrate_dump, p, None, args.min_age_hours): p for p in dumps}
        for future in as_completed(futures):
            try:
                status, n = future.result()
            except Exception as error:
                status, n = f"FAILED: {error!r}", 0
            counts[status] = counts.get(status, 0) + 1
            saved += n
            if args.log:
                with open(args.log, "a") as f:
                    f.write(f"{time.strftime('%F %T')}\t{status}\t{n}\t{futures[future]}\n")
    shared = sum(p.stat().st_size for run in args.runs for p in run.glob(f"*/{TARGETS_DIRNAME}/*.npy"))
    print(f"{counts}; {saved / 2**30:.1f} GiB removed from dumps, shared targets take {shared / 2**30:.1f} GiB")
    return int(any(s.startswith("FAILED") for s in counts))


if __name__ == "__main__":
    raise SystemExit(main())
