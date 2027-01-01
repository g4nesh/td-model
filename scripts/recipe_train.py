"""Run complete Transformer recipes on a single visible GPU per process.

CUDA_VISIBLE_DEVICES=0 python -m scripts.recipe_train plan.json receipts --worker 0 --workers 2 --preflight
Repeat without --preflight to train rows 0, 2, ... . Run the other shard on GPU 1.
The caller keeps fresh test jobs separate and seals all decisions before their launch.
The split boundaries are byte offsets. No test window enters a search fit.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

from scripts import overnight_fit as engine
from tdmodel.horizon_metrics import check, number, read

FOLD = 65536
GRID = (0, 1, 2, 3, 4, 8, 12, 16, 20)  # twentieths of the full update budget
REQUIRED = {"id", "corpus", "seed", "lr", "wd", "optimizer", "schedule", "train_bytes",
            "steps", "width", "layers", "batch", "test"}
SOURCES = (*engine.train.SOURCES, "scripts/overnight_fit.py", "scripts/recipe_train.py",
           "scripts/scale_kernel.py", "scripts/retrieval_fast.py")


def recipe(row):
    """Normalize API fields without changing the recorded input row."""
    check(isinstance(row, dict) and REQUIRED <= row.keys(), "Incomplete recipe")
    check(isinstance(row["id"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,126}", row["id"]),
          "Unsafe id")
    check(isinstance(row["corpus"], str) and row["corpus"], "Missing corpus path")
    check(type(row["test"]) is bool, "test must be boolean")
    check(row["schedule"] in ("flat", "cosine"), "Unknown schedule")
    check(row["optimizer"] in ("Adam", "AdamW"), "Unknown optimizer")
    check(type(row["batch"]) is int and row["batch"] in (8, 16, 32), "Bad batch")
    check(type(row["train_bytes"]) is int and engine.CONTEXT < row["train_bytes"] <= 1048576,
          "Invalid training span")
    check(number(row["lr"]) and number(row["wd"]), "Invalid lr or wd")
    cfg = dict(run_id=row["id"], architecture=row.get("architecture", "gelu"),
               depth=row["layers"], optimizer=row["optimizer"].lower(),
               **{k: row[k] for k in ("seed", "width", "batch", "lr", "wd", "schedule",
                                       "steps", "train_bytes")})
    _validate(cfg)
    return cfg


def shard(rows, worker, workers):
    check(type(workers) is int and type(worker) is int and 0 <= worker < workers, "Invalid shard")
    check(isinstance(rows, list) and rows, "Empty plan")
    ids = [recipe(r)["run_id"] for r in rows]
    check(len(set(ids)) == len(ids), "Duplicate id")
    check(len({r["test"] for r in rows}) == 1, "Separate search and fresh test plans")
    return rows[worker::workers]


# The overnight driver has a single process per device. Its graph captures only
# the backward pass. As in scale_kernel, bind the new experiment's update policy
# outside the graph for both preflight and full runs, leaving other studies intact.
_original_validate = engine._validate
_cosine = engine._lr


def _validate(cfg):
    # The original cohort used 16 and 32. The graph is batch-shaped at capture.
    check(type(cfg["batch"]) is int and cfg["batch"] in (8, 16, 32), "Invalid batch")
    return _original_validate(dict(cfg, batch=16) if cfg["batch"] == 8 else cfg)


def _lr(cfg, step):
    if cfg["schedule"] == "flat":
        return cfg["lr"] * min(1., step / (cfg["steps"] // 20))
    return _cosine(cfg, step)


@contextmanager
def binding():
    check(engine._lr is _cosine, "Nested kernel binding")
    with patch.multiple(engine, _lr=_lr, _validate=_validate):
        yield


def load_data(row):
    """Optimization uses the leading bytes. Validation and test use the final two folds."""
    with Path(row["corpus"]).open("rb") as src:
        size = src.seek(0, os.SEEK_END)
        check(size >= row["train_bytes"] + 2*FOLD, "Split overlap")
        src.seek(0)
        train = src.read(row["train_bytes"])
        src.seek(size-2*FOLD)
        validation = src.read(FOLD)
        test = src.read(FOLD) if row["test"] else None
    data = dict(train=train, validation=validation)
    check(len(train) == row["train_bytes"] and len(validation) == FOLD
          and (test is None or len(test) == FOLD), "Truncated corpus")
    hashes = {k: hashlib.sha256(x).hexdigest() for k, x in dict(**data, test=test).items()
              if x is not None}
    check(len(set(hashes.values())) == len(hashes), "Repeated split")
    return data, test, hashes


def fit(row, device="cuda"):
    cfg = recipe(row)
    data, test, hashes = load_data(row)
    with binding():
        runtime = engine.kernel._runtime(device)
        if device.startswith("cuda"):
            engine._torch().cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        job = engine.Live(cfg, data, device)
        try:
            result = job.advance(100)
            elapsed = time.perf_counter() - begin
            # The historical kernel also takes intervening 5% probes. Keep their
            # measurements and cost available for audit, separate from model inputs.
            check(result["data_sha256"] == {k: hashes[k] for k in data}, "Corpus digest drift")
            curves = {k: [result[k][i] for i in GRID] for k in ("grid", "train", "validation", "seconds")}
            score = None
            test_s = 0.
            if test is not None:
                start_test = time.perf_counter()
                score = job.test(test)
                test_s = time.perf_counter()-start_test
            return dict(row=row, status="completed", **curves, parameters=job.count, test=score,
                        test_seconds=test_s, train_seconds=elapsed, prefix_seconds=curves["seconds"][4],
                        targets=result["targets"], eval_targets=result["eval_targets"],
                        test_targets=0 if test is None else ((len(test)-1)//engine.CONTEXT)*engine.CONTEXT,
                        state_sha256=result["state_sha256"], data_sha256=hashes, runtime=runtime,
                        setup_s=result["setup_s"], update_s=result["train_s"], telemetry=result["telemetry"],
                        peak_allocated_bytes=engine._torch().cuda.max_memory_allocated()
                            if device.startswith("cuda") else None,
                        probes={k: result[k] for k in ("grid", "train", "validation", "seconds")})
        finally:
            job.close()


def verify(obj, row, hashes, source):
    check(obj["row"] == row and obj["status"] == "completed" and obj["source_sha256"] == source
          and obj["data_sha256"] == hashes, "Stale receipt")
    check(obj["targets"] == row["steps"]*row["batch"]*engine.CONTEXT
          and obj["parameters"] == _validate(recipe(row))
          and obj["grid"] == [row["steps"]*i//20 for i in GRID], "Recipe accounting drift")
    for key in ("train", "validation", "seconds"):
        check(len(obj[key]) == len(GRID) and all(number(v) and v > 0 for v in obj[key])
              and obj[key] == [obj["probes"][key][i] for i in GRID], "Corrupt curve")
    check(obj["prefix_seconds"] == obj["seconds"][4] < obj["train_seconds"] < math.inf
          and all(a < b for a, b in zip(obj["seconds"], obj["seconds"][1:])), "Timing drift")
    check(number(obj["test"]) and obj["test"] > 0 if row["test"] else obj["test"] is None,
          "Test split mismatch")


def write(path, obj):
    tmp = path.with_suffix(f".{time.time_ns()}.partial")
    with tmp.open("x") as out:
        json.dump(obj, out, allow_nan=False, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def run(rows, out, *, worker=0, workers=1, device="cuda", preflight=False):
    jobs = shard(rows, worker, workers)
    if not jobs:
        return
    out = Path(out)
    audit = out/".audit"
    audit.mkdir(parents=True, exist_ok=True)
    source = {name: engine.file_sha(Path(__file__).resolve().parents[1]/name) for name in SOURCES}
    if preflight:
        cfg = recipe(jobs[0])
        with binding():
            result = engine.preflight(cfg, device)
        receipt = dict(result, config=cfg, source_sha256=source)
        write(audit/f"preflight-{worker}-{time.time_ns()}.json", receipt)
        print(json.dumps(receipt, allow_nan=False), flush=True)
        return
    for row in jobs:
        rid = row["id"]
        path = out/f"{rid}.json"
        with (audit/f"{rid}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _, _, hashes = load_data(row)
            if path.exists():
                verify(read(path), row, hashes, source)
                continue
            start = time.time_ns()
            marker = audit/f"{rid}.{start}.started.json"
            write(marker, dict(row=row, start_ns=start, source_sha256=source, worker=worker))
            try:
                obj = dict(fit(row, device), source_sha256=source, start_ns=start,
                           end_ns=time.time_ns(), worker=worker)
                verify(obj, row, hashes, source)
                write(path, obj)
            except BaseException as exc:
                write(audit/f"{rid}.{start}.failed.json", dict(status="failed", error=type(exc).__name__,
                      start_ns=start, end_ns=time.time_ns(), row=row))
                raise
            print(f"{rid} completed in {obj['train_seconds']+obj['test_seconds']:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    run(read(args.plan), args.out, worker=args.worker, workers=args.workers,
        preflight=args.preflight, device=args.device)


if __name__ == "__main__":
    main()
