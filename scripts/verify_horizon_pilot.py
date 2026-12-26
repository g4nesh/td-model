"""Read-only audit of the locked horizon pilot and its archived historical inputs.

No checkpoint is deserialized and no predictor is fitted. Hashes certify saved
bytes; restoration checks are verified receipts, not CUDA tests rerun here.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
from tdmodel import horizon_metrics as metrics

OLD_FIELDS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed"}
FIELDS = OLD_FIELDS | {"cohort"}
TEXT = {"train": ("57f3eb280cfe78d8cebe3aa76d7416607845416e22464dd9709ccb487f8d7b92", 10927796),
        "validation": ("fbf387067edf87fc0f11e8cc1708be8ff6c944f6eeb98c1e34140c8a95629a00", 1145547)}
TOLERANCE = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.utcoffset() is not None, "Timestamp lacks timezone")
    return parsed


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def expected_plans():
    rates = (.0003, .0005, .0008, .0012, .0018, .0027)
    plans = {"plan": [], "calibration": [], "profile": []}
    for i, (lo, hi) in enumerate(zip(rates, rates[1:])):
        for j, wd in enumerate((.05, .2)):
            recipe = f"new{2*i+j:02d}"
            for steps, schedule in ((400, "cosine"), (800, "flat"), (800, "cosine"), (800, "linear")):
                for rep in (0, 1):
                    cohort = f"{steps}-{schedule}"
                    plans["plan"].append(dict(run_id=f"{recipe}-{cohort}-{rep}", cohort=cohort,
                        recipe=recipe, lr=math.sqrt(lo*hi), wd=wd, steps=steps, schedule=schedule,
                        seed=828000+i*100+j*10+2*(steps == 800)+rep))
    for i, rate in enumerate(rates):
        for schedule in ("flat", "cosine"):
            plans["calibration"].append(dict(run_id=f"extra{i}-{schedule}", cohort="calibration",
                recipe=f"extra{i}", lr=rate, wd=.1, steps=600, schedule=schedule, seed=829000+i))
    for schedule in ("cosine", "linear"):
        plans["profile"].append(dict(run_id=f"check-{schedule}", cohort="profile", recipe="check",
            lr=.0011, wd=.06, steps=200, schedule=schedule, seed=830001))
    return plans


class Audit:
    def __init__(self):
        self.hashes = {}
        self.pt = set()
        self.sources = set()
        self.max_metric_error = 0.
        self.metric_numbers = 0

    def bound(self, path, expected, size=None):
        path = Path(path).resolve()
        require(isinstance(expected, str) and len(expected) == 64, f"Invalid digest: {path}")
        if path not in self.hashes:
            self.hashes[path] = digest(path)
        require(self.hashes[path] == expected, f"SHA256 mismatch: {path}")
        if size is not None:
            require(path.stat().st_size == size, f"Size mismatch: {path}")
        if path.suffix == ".pt":
            self.pt.add(path)

    def source(self, bindings):
        for name, expected in bindings.items():
            require(Path(name).name == name and name.endswith(".py"), "Unsafe source name")
            path = REPO/"tdmodel"/name
            self.bound(path, expected)
            self.sources.add(name)

    def same(self, a, b, where="metrics"):
        if type(a) in (int, float) and type(b) in (int, float):
            require(math.isfinite(a) and math.isfinite(b), f"Nonfinite {where}")
            difference = abs(a-b)
            self.max_metric_error = max(self.max_metric_error, difference)
            self.metric_numbers += 1
            require(difference <= TOLERANCE, f"Numeric mismatch at {where}: {a} vs {b}")
        elif isinstance(a, dict) and isinstance(b, dict):
            require(set(a) == set(b), f"Field mismatch at {where}")
            for key in a:
                self.same(a[key], b[key], where+"/"+key)
        elif isinstance(a, list) and isinstance(b, list):
            require(len(a) == len(b), f"Length mismatch at {where}")
            for i, (x, y) in enumerate(zip(a, b)):
                self.same(x, y, where+f"/{i}")
        else:
            require(type(a) is type(b) and a == b, f"Value mismatch at {where}")


def check_data(audit, data):
    require(set(data) == set(TEXT), "Unexpected data split, including possible test access")
    for split, (expected, size) in TEXT.items():
        entry = data[split]
        require(entry["sha256"] == expected and entry["bytes"] == size, "Pinned data metadata mismatch")
        candidates = [REPO/"data/gpu-poc-text-20261120"/(split+".txt"),
                      REPO/"data/gpu-poc-text"/(split+".txt"), Path(entry["path"])]
        path = next((p for p in candidates if p.is_file()), None)
        require(path is not None, f"Pinned {split} bytes are not available")
        audit.bound(path, expected, size)


def check_visible(row):
    h = row["steps"]
    require(row["prefix_steps"] == [0, h//100, h//40, h//20], "Post-cutoff or misaligned prefix")
    require(len(row["prefix"]) == 4 and all(metrics.number(v) and v >= 0 for v in row["prefix"]), "Invalid prefix losses")
    require(isinstance(row["state"], dict) and len(row["state"]) == 60 and
            all(metrics.number(v) for v in row["state"].values()), "Invalid state summaries")


def check_config(row):
    c, h = row["config"], row["steps"]
    require(c["seed"] == row["seed"] and c["precision"] == "float32" and c["device"].startswith("cuda"), "Runtime mismatch")
    require(c["model"] == dict(context_length=64, dropout=.1, heads=4, layers=2, width=64), "Model mismatch")
    require(c["optimizer"] == dict(betas=[.9,.95], clip_norm=1., learning_rate=row["lr"], weight_decay=row["wd"]), "Optimizer mismatch")
    require(c["training"] == dict(batch_size=8, eval_batches=4, eval_every=h,
            final_lr_ratio=1. if row["schedule"] == "flat" else .1, steps=h, warmup_steps=h//20), "Schedule mismatch")
    require(c["metadata"]["schedule"] == row["schedule"], "Schedule name mismatch")


def check_restoration(root):
    for worker in (0, 1):
        row = metrics.read(root/"logs"/f"restore{worker}.json")
        require(all(row[k] is True for k in ("unchanged_resume_equal", "sibling_order_independent", "checkpoint_unmodified")),
                "Restoration or sibling-isolation receipt failed")
        require(row["absolute_tolerance"] == 0 and row["precision"] == "float32" and row["device"].startswith("cuda"),
                "Restoration receipt scope changed")


def verify(root, historical):
    root, historical = Path(root).resolve(), Path(historical).resolve()
    audit = Audit()
    plans = expected_plans()
    for name, expected in plans.items():
        require(metrics.read(root/(name+".json")) == expected, f"Changed {name} grid")
    lock_path = root/"forecasts/lock.json"
    lock, manifest = metrics.read(lock_path), metrics.read(root/"forecasts/manifest.json")
    locked = timestamp(lock["locked_utc"])
    for name in ("manifest.json", "parameters.json", "predictions.jsonl"):
        audit.bound(root/"forecasts"/name, lock[name])
    audit.bound(root/"plan.json", manifest["plan_sha256"])
    audit.source(manifest["source_sha256"])
    require(timestamp(manifest["created_utc"]) < locked, "Manifest was not completed before lock")

    # The historical snapshot binds raw records, normalized inputs, code logs,
    # checkpoints and fitted predictor artifacts without deserializing them.
    pointer = metrics.read(REPO/"catalog/artifact_snapshots/trajectory-gpu-2026-12-26.json")
    index_path = REPO/"catalog/artifact_snapshots"/pointer["files_manifest"]
    audit.bound(index_path, pointer["files_manifest_sha256"])
    index = metrics.read(index_path)
    archived = 0
    prefix = "runs/trajectory-gpu-2026-12-26/"
    for entry in index["files"]:
        if entry["path"].startswith(prefix):
            relative = Path(entry["path"][len(prefix):])
            require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe snapshot entry")
            audit.bound(historical/relative, entry["sha256"], entry["bytes"])
            archived += 1
    historical_code = {}
    for line in (historical/"logs/code.sha256").read_text().splitlines():
        if line.strip():
            expected, name = line.split(maxsplit=1)
            historical_code[name.strip().lstrip("*")] = expected
    helper = "tdmodel/trajectory_gaps.py"
    require(helper in historical_code, "Archived code log omits the transitive transform helper")
    audit.bound(REPO/helper, historical_code[helper])
    old_plan = metrics.read(historical/"plan.json")
    require(len(old_plan) == 192 and len({r["run_id"] for r in old_plan}) == 192, "Incomplete history plan")
    require(set(manifest["historical_sha256"]) == {r["run_id"] for r in old_plan}, "Historical input binding mismatch")
    old = []
    historical_checkpoints = 0
    for stage, bindings in (("panel", old_plan), ("profile", metrics.read(historical/"profile.json"))):
        for binding in bindings:
            rid = binding["run_id"]
            row = metrics.read(historical/stage/(rid+".json"))
            require(row["status"] == "completed" and all(row[k] == v for k, v in binding.items()), "Incomplete historical row")
            check_visible(row)
            check_data(audit, row["data"])
            audit.source(row["source_sha256"])
            require(row["verification"]["cutoff_feature_logging_state_unchanged"] is True, "Historical logging changed state")
            if stage == "profile":
                require(all(row["verification"][k] is True for k in ("saved_checkpoint_final_state_exact",
                        "saved_checkpoint_suffix_exact", "logging_vs_uninstrumented_final_core_exact")), "Historical profile verification failed")
            for cp in row["checkpoints"].values():
                audit.bound(historical/stage/cp["file"], cp["sha256"])
                historical_checkpoints += 1
            if stage == "panel":
                path = historical/"inputs"/(rid+".json")
                audit.bound(path, manifest["historical_sha256"][rid])
                normalized = metrics.read(path)
                require(normalized == {k: row[k] for k in OLD_FIELDS | {"prefix", "future", "state"}}, "Normalized history differs from source")
                old.append(normalized)
    old.sort(key=lambda r: r["run_id"])
    check_restoration(historical)
    check_restoration(root)

    stage_rows, elapsed, spans = {}, {}, {}
    lock_sha = digest(lock_path)
    expected_pts = set()
    for stage, plan_name in (("profile", "profile"), ("calibration", "calibration"), ("prefix", "plan"), ("outcomes", "plan")):
        rows, totals, times = {}, defaultdict(float), []
        require(not list((root/stage).glob("*.failed.json")), f"Failed {stage} attempts cannot disappear")
        expected_ids = {r["run_id"] for r in plans[plan_name]}
        actual_attempts = {p.name.removesuffix(".attempt.json") for p in (root/stage).glob("*.attempt.json")}
        actual_results = {p.stem for p in (root/stage).glob("*.json") if not p.name.endswith((".attempt.json", ".failed.json"))}
        require(actual_attempts == actual_results == expected_ids, f"Incomplete or unexpected {stage} attempts/results")
        plan_sha = digest(root/(plan_name+".json"))
        for position, binding in enumerate(plans[plan_name]):
            rid = binding["run_id"]
            attempt = metrics.read(root/stage/(rid+".attempt.json"))
            row = metrics.read(root/stage/(rid+".json"))
            require(all(row[k] == v for k, v in attempt.items()), "Attempt/result receipt differs")
            require(all(row[k] == v for k, v in binding.items()) and row["status"] == "completed", "Run binding or status mismatch")
            require(row["stage"] == stage and row["shard"] == position % 2 and row["plan_sha256"] == plan_sha, "Wrong stage/shard/plan")
            start, end = timestamp(row["started_utc"]), timestamp(row["completed_utc"])
            require(start <= end and metrics.number(row["elapsed_s"]) and row["elapsed_s"] >= 0, "Invalid elapsed time")
            if stage == "outcomes":
                require(start > locked and row["forecast_lock"] == lock_sha, "Outcome attempt predates or lacks forecast lock")
            else:
                require(end < timestamp(manifest["created_utc"]) and row["forecast_lock"] is None, "Forecast inputs were not finished before issuance")
            check_visible(row)
            check_config(row)
            check_data(audit, row["data"])
            audit.source(row["source_sha256"])
            folder = root/"prefix" if stage == "outcomes" else root/stage
            checkpoint = folder/(rid+".cutoff.pt")
            audit.bound(checkpoint, row["cutoff_sha256"])
            expected_pts.add(checkpoint.resolve())
            if stage != "prefix":
                require(row["future_steps"] == [row["steps"]*i//100 for i in range(10, 101, 5)], "Wrong forecast horizon support")
                metrics.vector(row["future"], "future")
                require(all(v >= 0 for v in row["future"]), "Negative measured NLL")
                terminal = folder/(rid+".final.pt")
                audit.bound(terminal, row["final_sha256"])
                expected_pts.add(terminal.resolve())
                require(row["verified_uninterrupted"] is (stage == "profile"), "Unexpected uninterrupted-check status")
            else:
                require(not {"future", "future_steps", "final_sha256"}.intersection(row), "Target prefix exposes future")
            if stage == "outcomes":
                prior = stage_rows["prefix"][rid]
                require(all(row[k] == prior[k] for k in (*FIELDS, "prefix", "prefix_steps", "state", "state_seconds", "cutoff_sha256")), "Continuation prefix changed")
            rows[rid] = row
            totals[str(row["shard"])] += row["elapsed_s"]
            times.append((start, end))
        stage_rows[stage], elapsed[stage] = rows, dict(totals)
        spans[stage] = {"first_start": min(t[0] for t in times).isoformat(), "last_end": max(t[1] for t in times).isoformat(),
                        "worker_elapsed_total": sum(totals.values()), "runs": len(rows)}
    require({p.resolve() for p in root.rglob("*.pt")} == expected_pts, "Unbound or missing new checkpoint")
    require(all(p.resolve() in audit.pt for p in historical.rglob("*.pt")), "Unbound historical .pt artifact")
    for name, stage in (("prefix_sha256", "prefix"), ("calibration_sha256", "calibration")):
        require(set(manifest[name]) == set(stage_rows[stage]), "Incomplete forecast input hash map")
        for rid, expected in manifest[name].items():
            audit.bound(root/stage/(rid+".json"), expected)

    warmup_checks = {}
    for stage, budget, multiplicity in (("prefix", 800, 3), ("calibration", 600, 2), ("profile", 200, 2)):
        groups = defaultdict(list)
        for row in stage_rows[stage].values():
            if row["steps"] == budget:
                groups[(row["recipe"], row["seed"])].append(row)
        for rows in groups.values():
            require(len(rows) == multiplicity, "Missing paired schedule")
            require(all((r["prefix"], r["state"]) == (rows[0]["prefix"], rows[0]["state"]) for r in rows), "Warmup identity failed")
        warmup_checks[stage] = len(groups)

    extra = [{k: stage_rows["calibration"][r["run_id"]][k] for k in OLD_FIELDS | {"prefix", "future", "state"}}
             for r in plans["calibration"]]
    targets = list(stage_rows["prefix"].values())
    target_ids, support_ids = {r["run_id"] for r in targets}, {r["run_id"] for r in old+extra}
    require(not target_ids & support_ids and not {r["lr"] for r in targets} & {r["lr"] for r in old+extra}, "Target ID/LR leaked into historical support")
    parameters = metrics.read(root/"forecasts/parameters.json")
    for key, history in (("laws", old), ("laws600", old+extra), ("surfaces", old), ("surfaces600", old+extra)):
        section = parameters[key]
        names = section["training_run_ids"] if key.startswith("laws") else section["historical_run_ids"]
        require(len(names) == len(history) and set(names) == {r["run_id"] for r in history}, "Incorrect fitted donor IDs")
        if key.startswith("surfaces"):
            content_sha = hashlib.sha256(json.dumps(history, sort_keys=True, allow_nan=False).encode()).hexdigest()
            require(content_sha == section["historical_sha256"], "Surface donor content binding changed")
        else:
            require(set(section["target_calibration"]) == target_ids, "Incomplete prefix-calibration bindings")

    saved = metrics.read(root/"metrics.json")
    recomputed = metrics.evaluate(root)
    audit.same(saved, recomputed)
    # Independent score calculation from locked forecasts, separate from the
    # evaluator rerun above. No model methods or solvers are invoked.
    pred = {}
    for line in (root/"forecasts/predictions.jsonl").read_text().splitlines():
        row = metrics.loads(line)
        key = row["method"], row["run_id"]
        require(key not in pred, "Duplicate prediction")
        pred[key] = np.asarray(row["prediction"])
    for method in manifest["methods"]:
        for cohort in (None, *sorted({r["cohort"] for r in plans["plan"]})):
            group = sorted((r for r in plans["plan"] if cohort is None or r["cohort"] == cohort), key=lambda r:r["run_id"])
            delta = np.array([pred[method,r["run_id"]]-stage_rows["outcomes"][r["run_id"]]["future"] for r in group])
            table = saved["methods"][method]["overall"] if cohort is None else saved["methods"][method]["by_cohort"][cohort]
            for name, columns in (("trajectory", range(19)), ("first_point", [0]), ("from_25pct", range(3,19)),
                                  ("last_half", range(8,19)), ("endpoint", [18])):
                audit.same(table[name+"_mae"], float(np.mean(np.abs(delta[:,list(columns)]))), method+"/"+name)
            audit.same(table["per_query_mae"], np.mean(abs(delta),axis=0).tolist())
            audit.same(table["per_query_bias"], np.mean(delta,axis=0).tolist())
            for t in (.01,.02,.05):
                accepted = (delta >= math.log1p(-t)) & (delta <= math.log1p(t))
                audit.same(table["relative_perplexity_hits"][str(t)], {
                    "endpoint_count": int(accepted[:,-1].sum()), "endpoint_fraction": float(accepted[:,-1].mean()),
                    "all_count": int(accepted.all(axis=1).sum()), "all_fraction": float(accepted.all(axis=1).mean())})
    return {"status": "passed", "locked_utc": lock["locked_utc"], "forecast_methods": len(manifest["methods"]),
            "prediction_rows": len(pred), "input_counts": {"historical": len(old), "calibration": len(extra), "targets": len(targets)},
            "historical_snapshot_files_verified": archived, "hashed_files": len(audit.hashes),
            "all_pt_files_hashed_without_loading": len(audit.pt), "new_full_state_checkpoints": len(expected_pts),
            "historical_full_state_checkpoints": historical_checkpoints,
            "source_bindings_verified": sorted(audit.sources), "warmup_identity_groups": warmup_checks,
            "transitive_helper_archived_hash_matches": {helper: historical_code[helper]},
            "restoration_receipts": 4, "new_uninterrupted_profile_checks": 2,
            "all_continuation_attempts_strictly_after_lock": True, "target_id_or_lr_in_donors": False,
            "stage_spans": spans, "worker_elapsed_seconds": elapsed,
            "minimum_lock_to_continuation_seconds": min((timestamp(r["started_utc"])-locked).total_seconds() for r in stage_rows["outcomes"].values()),
            "scored_numbers_compared": audit.metric_numbers, "max_scored_numeric_error": audit.max_metric_error,
            "metric_tolerance": TOLERANCE, "optimizer_steps": {"targets": sum(r["steps"] for r in plans["plan"]),
                "calibration": sum(r["steps"] for r in plans["calibration"]), "profile_with_uninterrupted_checks": 2*sum(r["steps"] for r in plans["profile"])},
            "measurements": {m: {k: saved["methods"][m]["overall"][k] for k in
                ("trajectory_mae", "first_point_mae", "from_25pct_mae", "last_half_mae", "endpoint_mae")} for m in manifest["methods"]},
            "limitations": ["Timestamp ordering and restoration are audited saved receipts, not independently witnessed hardware behavior.",
                "No checkpoints were deserialized, no CUDA operation or model refit was performed.",
                "Forecast manifest binds direct horizon sources, but omits the transitive trajectory_gaps.transform source hash; historical archived code records can support continuity, not retroactively extend the lock.",
                "Full scoring tables were rerun; MAE, bias and literal perplexity hit tables also have a separate arithmetic reconstruction."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("historical", type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify(args.root, args.historical)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
