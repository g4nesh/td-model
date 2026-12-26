"""Read-only provenance and collection audit; no checkpoint loading or prediction replay.

Usage: python scripts/verify_architecture_study.py runs/architecture-study-2026-12-26
Saved restoration receipts are checked here; CUDA correctness is not rerun.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
SPECS = {"transformer_small": (64, 2), "gru_large": (270, 4),
         "transformer_large": (192, 4), "gru_small": (87, 2)}
COLLECT = {"architecture_collect", "architecture_models", "trajectory_collect", "branching"}
TEXT = {"train": ("57f3eb280cfe78d8cebe3aa76d7416607845416e22464dd9709ccb487f8d7b92", 10927796),
        "validation": ("fbf387067edf87fc0f11e8cc1708be8ff6c944f6eeb98c1e34140c8a95629a00", 1145547)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read(path):
    def bad(value):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=bad)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def timestamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.utcoffset() is not None, "Timestamp lacks timezone")
    return result


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def exact(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected)
                and all(exact(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(map(lambda v: exact(*v), zip(actual, expected)))
    return type(actual) is type(expected) and actual == expected


def plans():
    result = {}
    for stage, rates in (("plan", (.00042, .00068, .00135, .0021)),
                         ("calibration", (.0003, .0009, .0027)), ("profile", (.001,))):
        rows = []
        for i, lr in enumerate(rates):
            for cell, (width, layers) in SPECS.items():
                arch = cell.split("_")[0]
                params = width*(578+layers*(12*width+13)) if arch == "transformer" else width*(512+layers*(6*width+6))
                for schedule in (("cosine",) if stage == "profile" else ("flat", "cosine")):
                    for rep in range(2 if stage == "plan" else 1):
                        recipe = {"plan": "r", "calibration": "d", "profile": "p"}[stage]+str(i)
                        rows.append(dict(run_id=f"{recipe}-{cell}-{schedule}-{rep}", recipe=recipe, cell=cell,
                            schedule=schedule, steps=200 if stage == "profile" else 800, params=params,
                            lr=lr, seed={"plan": 94000, "calibration": 95000, "profile": 96000}[stage]+2*i+rep,
                            wd=.075, width=width, layers=layers, architecture=arch))
        result[stage] = rows
    return result


class Audit:
    def __init__(self):
        self.hashes, self.sources, self.checkpoints = {}, set(), set()

    def bound(self, path, expected=None, size=None):
        path = Path(path).resolve()
        if path not in self.hashes:
            self.hashes[path] = digest(path)
        if expected is not None:
            require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected)
                    and self.hashes[path] == expected, f"SHA256 mismatch: {path}")
        if size is not None:
            require(path.stat().st_size == size, f"Size mismatch: {path}")
        if path.suffix == ".pt":
            self.checkpoints.add(path)
        return self.hashes[path]

    def source(self, bindings, collection=False):
        require(isinstance(bindings, dict) and bindings, "Missing source hashes")
        if collection:
            require(set(bindings) == COLLECT, "Collection source bindings changed")
        for name, value in bindings.items():
            path = Path(name)
            require(not path.is_absolute() and ".." not in path.parts, "Unsafe source path")
            if len(path.parts) == 1:
                path = Path("tdmodel")/(name if name.endswith(".py") else name+".py")
            require(path.suffix == ".py", "Non-Python source binding")
            self.bound(REPO/path, value)
            self.sources.add(str(path))

    def data(self, data):
        require(set(data) == set(TEXT), "Data includes unexpected split")
        for split, (expected, size) in TEXT.items():
            require(data[split]["sha256"] == expected and data[split]["bytes"] == size, "Pinned text differs")
            candidates = [REPO/"data/gpu-poc-text-20261120"/(split+".txt"),
                          REPO/"data/gpu-poc-text"/(split+".txt"), Path(data[split]["path"])]
            path = next((p for p in candidates if p.is_file()), None)
            require(path is not None, f"Missing pinned {split} bytes")
            self.bound(path, expected, size)


def check_config(row):
    c, h = row["config"], row["steps"]
    require(type(c["seed"]) is int and c["seed"] == row["seed"] and c["device"] == "cuda"
            and c["precision"] == "float32" and c["threads"] == 2, "Runtime configuration differs")
    require(c["model"] == dict(width=row["width"], layers=row["layers"], heads=4, context_length=64, dropout=.1), "Model differs")
    require(c["optimizer"] == dict(learning_rate=row["lr"], weight_decay=row["wd"], betas=[.9, .95], clip_norm=1.), "Optimizer differs")
    require(c["training"] == dict(steps=h, batch_size=8, eval_every=h, eval_batches=4,
            warmup_steps=h//20, final_lr_ratio=1. if row["schedule"] == "flat" else .1), "Schedule differs")
    require(c["metadata"] == dict(schedule=row["schedule"], architecture=row["architecture"]), "Architecture metadata differs")
    require(c["data"]["kind"] == "text" and c["data"]["name"] == "wikitext-2-raw-v1", "Text dataset differs")


def check_prefix(row):
    h = row["steps"]
    require(row["prefix_steps"] == [0, h//100, h//40, h//20], "Post-cutoff or wrong prefix grid")
    require(isinstance(row["prefix"], list) and len(row["prefix"]) == 4
            and all(number(v) and v >= 0 for v in row["prefix"]), "Invalid prefix losses")


def check_future(row):
    require(row["future_steps"] == [row["steps"]*i//100 for i in range(10, 101, 5)], "Wrong query grid")
    require(isinstance(row["future"], list) and len(row["future"]) == 19
            and all(number(v) and v >= 0 for v in row["future"]), "Invalid future losses")


def restoration(audit, root):
    result = []
    original = root.parent/"architecture-transfer-2026-12-26"/"logs"
    for kind, directory, stem in (("transformer", original, "restore"), ("gru", root/"logs", "gru")):
        for worker in (0, 1):
            path = directory/f"{stem}{worker}.json"
            receipt = read(path)
            require(all(receipt[k] is True for k in ("unchanged_resume_equal", "sibling_order_independent", "checkpoint_unmodified")),
                    f"Restoration failed: {path}")
            require(receipt["absolute_tolerance"] == 0 and receipt["device"].startswith("cuda"), "Restoration scope changed")
            cfg = receipt["fixture_config"]
            require(cfg["precision"] == "float32" and cfg["verification_atol"] == 0 and cfg["model"]["dropout"] > 0,
                    "Restoration fixture lacks stochastic exact test")
            if kind == "gru":
                require(receipt["architecture"] == "gru" and cfg["metadata"]["architecture"] == "gru", "Wrong GRU fixture")
            else:
                require(receipt["precision"] == "float32", "Wrong transformer precision")
            result.append({"kind": kind, "worker": worker, "file": str(path), "sha256": audit.bound(path),
                           "device": receipt["device"], "model": cfg["model"]})
    return result


def verify(root):
    started = time.monotonic()
    root = Path(root).resolve()
    audit, expected = Audit(), plans()
    for stage, rows in expected.items():
        require(exact(read(root/(stage+".json")), rows), f"Changed {stage} grid")
    target_ids = {r["run_id"] for r in expected["plan"]}
    target_seeds = {r["seed"] for r in expected["plan"]}
    target_rates = {r["lr"] for r in expected["plan"]}
    require(target_seeds.isdisjoint({r["seed"] for s in ("profile", "calibration") for r in expected[s]}), "Stage seeds overlap")
    manifest = read(root/"forecasts/manifest.json")
    lock = read(root/"forecasts/lock.json")
    locked = timestamp(lock["locked_utc"])
    created = timestamp(manifest["created_utc"])
    require(created < locked, "Forecast was not completed before its lock")
    lock_sha = audit.bound(root/"forecasts/lock.json")
    for name in ("manifest.json", "parameters.json", "predictions.jsonl"):
        audit.bound(root/"forecasts"/name, lock[name])
    audit.bound(root/"plan.json", manifest["plan_sha256"])
    audit.source(manifest["source_sha256"])
    require(set(manifest["prefix_sha256"]) == target_ids, "Incomplete prefix binding map")
    require(set(manifest["calibration_sha256"]) == {r["run_id"] for r in expected["calibration"]}, "Incomplete calibration bindings")
    require(isinstance(manifest["methods"], list) and len(manifest["methods"]) == len(set(manifest["methods"]))
            and set(manifest["roles"]) == set(manifest["methods"]), "Method roles are incomplete")

    stages, stage_reports, required_pts, beginnings = {}, {}, set(), []
    for stage, plan_name in (("profile", "profile"), ("calibration", "calibration"), ("prefix", "plan"), ("outcomes", "plan")):
        folder, bindings = root/stage, expected[plan_name]
        ids = {r["run_id"] for r in bindings}
        failures = list(folder.glob("*.failed.json"))
        require(not failures, f"Failed {stage} attempts need explicit review: {[p.name for p in failures]}")
        actual = {p.stem for p in folder.glob("*.json") if not p.name.endswith(".attempt.json")}
        attempted = {p.name.removesuffix(".attempt.json") for p in folder.glob("*.attempt.json")}
        require(actual == attempted == ids, f"Incomplete or unexpected {stage} attempts/results")
        rows, workers, cells, starts, ends = {}, defaultdict(float), defaultdict(float), [], []
        assignments = sorted(bindings, key=lambda r: (r["recipe"], r["schedule"], r["seed"], list(SPECS).index(r["cell"])))
        positions = {r["run_id"]: i for i, r in enumerate(assignments)}
        plan_sha = audit.bound(root/(plan_name+".json"))
        for binding in bindings:
            rid = binding["run_id"]
            row, attempt = read(folder/(rid+".json")), read(folder/(rid+".attempt.json"))
            require(all(k in row and exact(row[k], v) for k, v in binding.items()), f"Row/plan mismatch: {rid}")
            require(all(k in row and exact(row[k], v) for k, v in attempt.items()), f"Attempt/result mismatch: {stage}/{rid}")
            require(set(attempt) == set(binding) | {"worker", "workers", "started_utc", "stage", "config", "data", "source_sha256", "forecast_lock", "plan_sha256"}, "Unexpected attempt schema")
            require(row["status"] == "completed" and row["stage"] == stage and row["plan_sha256"] == plan_sha, "Stage/status/plan differs")
            require(type(row["workers"]) is int and row["workers"] == 4 and type(row["worker"]) is int
                    and row["worker"] == (positions[rid]+positions[rid]//4)%4, "Worker allocation differs")
            check_config(row); check_prefix(row)
            audit.data(row["data"]); audit.source(row["source_sha256"], collection=True)
            begin, end = timestamp(row["started_utc"]), timestamp(row["completed_utc"])
            require(begin < end and number(row["elapsed_s"]) and row["elapsed_s"] > 0, "Invalid duration")
            # Wall clock may have small scheduling/clock differences; monotonic
            # accounting and UTC ordering are reported separately, not equated.
            if stage == "outcomes":
                require(locked < begin and row["forecast_lock"] == lock_sha, "Outcome predates or references another lock")
                beginnings.append(begin)
                visible = stages["prefix"][rid]
                require(all(exact(row[k], visible[k]) for k in ("prefix", "prefix_steps", "cutoff_sha256", "source_sha256", "config", "data")), "Continuation changed visible state")
                checkpoint_dir = root/"prefix"
            else:
                require(end < created and row["forecast_lock"] is None, "Pre-forecast stage ended after forecasts or has lock")
                checkpoint_dir = folder
            for suffix, key in (("cutoff", "cutoff_sha256"),) + (() if stage == "prefix" else (("final", "final_sha256"),)):
                path = checkpoint_dir/(rid+f".{suffix}.pt")
                audit.bound(path, row[key]); required_pts.add(path.resolve())
            if stage == "prefix":
                require(not {"future", "future_steps", "final_sha256"}.intersection(row), "Visible prefix includes future")
                audit.bound(folder/(rid+".json"), manifest["prefix_sha256"][rid])
            else:
                check_future(row)
                require(row["verified_replay"] is (stage == "profile"), "Exact profile replay receipt differs")
            if stage == "calibration":
                audit.bound(folder/(rid+".json"), manifest["calibration_sha256"][rid])
                require(row["seed"] not in target_seeds and row["lr"] not in target_rates, "Donor overlaps target seed/rate")
            audit.bound(folder/(rid+".attempt.json")); audit.bound(folder/(rid+".json"))
            workers[str(row["worker"])] += row["elapsed_s"]
            cells[row["cell"]] += row["elapsed_s"]
            starts.append(begin); ends.append(end); rows[rid] = row
        stages[stage] = rows
        stage_reports[stage] = {"rows": len(rows), "attempts": len(attempted), "started_utc": min(starts).isoformat(),
            "completed_utc": max(ends).isoformat(), "wall_span_s": (max(ends)-min(starts)).total_seconds(),
            "worker_elapsed_s": dict(workers), "cell_elapsed_s": dict(cells), "elapsed_sum_s": sum(workers.values())}

    require({p.resolve() for p in root.rglob("*.pt")} == required_pts, "Unbound or missing study checkpoints")
    warmup = {}
    for stage in ("calibration", "prefix"):
        groups = defaultdict(list)
        for row in stages[stage].values():
            groups[row["recipe"], row["cell"], row["seed"]].append(row)
        for rows in groups.values():
            require(len(rows) == 2 and {r["schedule"] for r in rows} == {"flat", "cosine"}, "Incomplete matched schedules")
            require(exact(rows[0]["prefix"], rows[1]["prefix"]), "Matched schedule warmup losses differ")
        warmup[stage] = len(groups)

    history = root.parent/"horizon-pilot-2026-12-26"
    old_plan = [r for r in read(history/"plan.json") if r["steps"] == 800 and r["schedule"] in ("flat", "cosine")]
    require(len(old_plan) == 40 and set(manifest["historical_sha256"]) == {r["run_id"] for r in old_plan}, "Wrong historical support")
    for binding in old_plan:
        rid = binding["run_id"]
        path = history/"outcomes"/(rid+".json")
        audit.bound(path, manifest["historical_sha256"][rid])
        row = read(path)
        require(row["status"] == "completed" and all(exact(row[k], v) for k, v in binding.items()), "Historical outcome/plan mismatch")
        require(rid not in target_ids and row["seed"] not in target_seeds and row["lr"] not in target_rates, "Historical support overlaps target")
        require(timestamp(row["completed_utc"]) < created, "Historical outcome was not previously available")
        check_prefix(row); check_future(row); audit.data(row["data"])

    fixtures = restoration(audit, root)
    elapsed = sum(s["elapsed_sum_s"] for s in stage_reports.values())
    return {"status": "passed", "root": str(root), "targets": 64, "independent_target_recipes": 4,
        "calibration_runs": 24, "historical_runs": 40, "profiles": 4, "attempts": 156,
        "checkpoints_hashed": len(required_pts), "hashed_files": len(audit.hashes),
        "hashed_bytes": sum(p.stat().st_size for p in audit.hashes), "sources": sorted(audit.sources),
        "fixed_prefix_fraction": .05, "query_count": 19, "warmup_equal_groups": warmup,
        "locked_utc": lock["locked_utc"], "minimum_lock_to_outcome_s": min((t-locked).total_seconds() for t in beginnings),
        "stages": stage_reports, "worker_elapsed_sum_s": elapsed, "worker_elapsed_sum_hours": elapsed/3600,
        "restoration_receipts": fixtures, "audit_seconds": time.monotonic()-started,
        "limitations": ["Hashes and recorded timestamps check saved consistency; they do not independently attest remote clocks or hardware.",
                        "Restoration/profile equality is checked from receipts; no checkpoint deserialization or CUDA rerun.",
                        "Forecast numerical reconstruction, fitted-model internals and scored tables are checked separately.",
                        "Historical JSON/data bindings are checked here; historical checkpoints are outside this audit.",
                        "Worker elapsed includes logging, checkpoint I/O and profile replay; four workers are not four physical GPUs."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(verify(args.root), sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
