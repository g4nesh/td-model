"""Read-only verification of the second prospective long-horizon panel.

Usage: .venv/bin/python scripts/verify_long_transfer.py RUN_ROOT/extension
Hashes checkpoints without loading them; replays the saved numerical predictor
and its saved adaptations, with no training or global parameter refitting.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
from tdmodel import horizon_metrics as metrics
from tdmodel import long_transfer as transfer
from tdmodel.forecast_run import INPUT
from scripts.verify_horizon_pilot import (Audit, check_config, check_data, check_visible,
                                         digest, require, timestamp)

ABS_TOL, REL_TOL = 1e-10, 1e-12
COLLECT_SOURCES = {"branching", "trajectory_collect", "horizon_collect", "long_transfer"}
ALL_SOURCES = COLLECT_SOURCES | {"trajectory_gaps", "horizon_anchor", "horizon_state", "horizon_laws",
                               "horizon_metrics", "forecast_run", "seed_transfer"}


class Comparison:
    def __init__(self):
        self.numbers, self.max_absolute_error = 0, 0.

    def same(self, saved, actual, location):
        if type(saved) in (int, float) and type(actual) in (int, float):
            require(math.isfinite(saved) and math.isfinite(actual), f"Nonfinite {location}")
            error = abs(saved-actual)
            self.numbers += 1
            self.max_absolute_error = max(self.max_absolute_error, error)
            require(math.isclose(saved, actual, abs_tol=ABS_TOL, rel_tol=REL_TOL),
                    f"Numeric mismatch at {location}: {saved} vs {actual}")
        elif isinstance(saved, dict) and isinstance(actual, dict):
            require(set(saved) == set(actual), f"Field mismatch at {location}")
            for key in saved:
                self.same(saved[key], actual[key], location+"/"+str(key))
        elif isinstance(saved, list) and isinstance(actual, list):
            require(len(saved) == len(actual), f"Length mismatch at {location}")
            for i, (left, right) in enumerate(zip(saved, actual)):
                self.same(left, right, location+f"/{i}")
        else:
            require(type(saved) is type(actual) and saved == actual, f"Value mismatch at {location}")


def check_sources(audit, bindings, expected_names):
    require(isinstance(bindings, dict) and set(bindings) == expected_names, "Incomplete source binding")
    require(all(re.fullmatch(r"[a-z_]+", name) for name in bindings), "Unsafe source filename")
    audit.source({name+".py": value for name, value in bindings.items()})


def check_lock(audit, root, expected=None):
    path = root/"forecasts/lock.json"
    if expected:
        audit.bound(path, expected)
    lock = metrics.read(path)
    require(set(lock) == {"manifest.json", "parameters.json", "predictions.jsonl", "locked_utc"},
            "Unexpected forecast lock fields")
    for filename in ("manifest.json", "parameters.json", "predictions.jsonl"):
        audit.bound(root/"forecasts"/filename, lock[filename])
    return lock, digest(path), timestamp(lock["locked_utc"])


def attempts(root, stage, expected):
    folder = root/stage
    require(folder.is_dir(), f"Missing complete {stage} collection")
    failed = list(folder.glob("*.failed.json"))
    require(not failed, f"Failed {stage} attempts require review: {[p.name for p in failed]}")
    started = {p.name.removesuffix(".attempt.json") for p in folder.glob("*.attempt.json")}
    completed = {p.stem for p in folder.glob("*.json") if not p.name.endswith((".attempt.json", ".failed.json"))}
    require(started == completed == expected, f"Incomplete or unexpected {stage} attempts/results")


def check_adaptations(fitted, donors, comparison):
    """Check provenance and descriptive transforms, never solve for weights."""
    from tdmodel import seed_transfer
    ids = sorted(r["run_id"] for r in donors)
    require(fitted["schema_version"] == 1 and fitted["source_steps"] == 800
            and fitted["training_run_ids"] == ids, "Seed-correction donor IDs differ")
    selected = [{k:r[k] for k in (*sorted(seed_transfer.VISIBLE), "run_id", "recipe", "seed", "future")}
                for r in sorted(donors, key=lambda r:r["run_id"])]
    content_sha = hashlib.sha256(json.dumps(selected, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(fitted["training_content_sha256"] == content_sha, "Seed-correction donor content differs")
    state_keys = sorted(donors[0]["state"])
    require(fitted["state_keys"] == state_keys and all(sorted(r["state"]) == state_keys for r in donors),
            "Donor state schema differs")
    fields = {"loss": [k for k in state_keys if k.startswith("loss_") and k != "loss_mean"],
              "update": [k for k in state_keys if k.startswith(("grad_", "adam_"))]}
    require(fitted["fields"] == fields and fitted["excluded_state"] == ["loss_mean"], "Unexpected state blocks")
    for key, value in {"ridge_per_pair": seed_transfer.RIDGE, "damping": seed_transfer.DAMPING,
                       "departure_cap_rms": seed_transfer.DEPARTURE_CAP,
                       "correction_cap_gap_rms": seed_transfer.GAP_CAP, "intercept": False}.items():
        require(type(fitted["settings"][key]) is type(value) and fitted["settings"][key] == value,
                "Changed seed-correction hyperparameter")
    require(set(fitted["schedules"]) == {"flat", "cosine"}, "Unexpected adaptation schedules")
    groups = defaultdict(list)
    for r in donors:
        groups[r["recipe"], r["schedule"]].append(r)
    for schedule, section in fitted["schedules"].items():
        pairs, references, differences, targets = [], [], [], []
        for recipe in sorted({r["recipe"] for r in donors}):
            pair = sorted(groups[recipe, schedule], key=lambda r:r["seed"])
            require(len(pair) == 2 and pair[0]["seed"] != pair[1]["seed"], "Invalid donor pair")
            lo, hi = pair
            blocks = [{"prefix": np.array(r["prefix"]), **{k:np.array([r["state"][f] for f in names])
                      for k, names in fields.items()}} for r in pair]
            pairs.append([lo["run_id"], hi["run_id"]])
            references.append({"lr": lo["lr"], "wd": lo["wd"],
                               "blocks": {k:((blocks[0][k]+blocks[1][k])/2).tolist() for k in blocks[0]}})
            differences.append({k:blocks[1][k]-blocks[0][k] for k in blocks[0]})
            targets.append(np.array(hi["future"])-np.array(lo["future"]))
        require(section["pairs"] == pairs, "Adaptation pair lineage differs")
        comparison.same(section["references"], references, "donor reference contexts")
        comparison.same(section["gap_rms"], np.sqrt(np.mean(np.array(targets)**2, axis=0)).tolist(), "donor gap RMS")
        require(set(section["models"]) == set(seed_transfer.ARMS), "Unexpected adaptation arms")
        for method, names in seed_transfer.ARMS.items():
            model = section["models"][method]
            require(set(model["transforms"]) == set(names), "Unexpected adaptation transform blocks")
            width = 0
            for name in names:
                x = np.array([row[name] for row in differences])
                rms = np.sqrt(np.mean(x*x, axis=0))
                rms[rms == 0] = 1.
                width += x.shape[1]
                comparison.same(model["transforms"][name], {"width": x.shape[1], "rms": rms.tolist()}, "donor RMS transform")
            weights = np.array(model["weights"], dtype=float)
            require(weights.shape == (width, 19) and np.isfinite(weights).all(), "Invalid saved adaptation coefficients")


def verify(root):
    began = time.perf_counter()
    root = Path(root).resolve()
    parent = root.parent
    plan = metrics.read(root/"plan.json")
    require(plan == transfer.plan(), "Extension plan differs from the prospective grid")
    metrics.validate_plan(plan)
    ids = {r["run_id"] for r in plan}
    require(len(plan) == 40, "Expected forty extension runs")
    # Fail on incomplete collection before checkpoint hashing or prediction replay.
    for stage in ("prefix", "outcomes"):
        attempts(root, stage, ids)
    require((root/"metrics.json").is_file(), "Stored extension metrics are not yet available")
    audit = Audit()
    parent_lock, parent_sha, parent_locked = check_lock(audit, parent, transfer.PARENT_LOCK)
    lock, lock_sha, locked = check_lock(audit, root)
    require(parent_locked < locked, "Extension lock precedes its parent")
    manifest = metrics.read(root/"forecasts/manifest.json")
    require(manifest["model_sha256"] == transfer.MODEL and manifest["parent_lock"] == parent_sha,
            "Wrong parent model or lock binding")
    audit.bound(parent/"predictor.json", transfer.MODEL)
    model = metrics.read(parent/"predictor.json")
    require(model["schema"] == 1 and model["source_parameters_sha256"] == parent_lock["parameters.json"],
            "Predictor is not bound to original fitted parameters")
    check_sources(audit, manifest["source_sha256"], ALL_SOURCES)
    audit.bound(root/"plan.json", manifest["plan_sha256"])
    require(manifest["primary"] == ["blend", "anchor"] and manifest["secondary"] == ["blend", "anchor_600"],
            "Changed predeclared comparisons")
    methods = manifest["methods"]
    require(isinstance(methods, list) and len(methods) == 34 and methods == sorted(set(methods)),
            "Expected 34 unique sorted forecast methods")
    require(set(manifest["prefix_sha256"]) == ids, "Incomplete prefix hash map")
    require(metrics.number(manifest["wall_seconds"]) and manifest["wall_seconds"] >= 0, "Invalid issuance compute")

    # Adaptation donors are the first panel's 800-step flat/cosine outcomes.
    parent_manifest = metrics.read(parent/"forecasts/manifest.json")
    audit.bound(parent/"plan.json", parent_manifest["plan_sha256"])
    parent_plan = metrics.read(parent/"plan.json")
    require(parent_plan == transfer.pilot.plans()["plan"], "Wrong original panel grid")
    donor_plan = [r for r in parent_plan if r["steps"] == 800 and r["schedule"] in ("flat", "cosine")]
    donor_ids = {r["run_id"] for r in donor_plan}
    require(len(donor_plan) == 40 and set(manifest["donor_sha256"]) == donor_ids, "Wrong adaptation donor set")
    audit.bound(parent/"metrics.json", manifest["parent_metrics_sha256"])
    parent_metrics = metrics.read(parent/"metrics.json")
    donors = []
    for binding in donor_plan:
        rid = binding["run_id"]
        expected = manifest["donor_sha256"][rid]
        require(parent_metrics["provenance"]["outcome_sha256_by_run"][rid] == expected, "Donor/parent-score hash mismatch")
        path = parent/"outcomes"/(rid+".json")
        audit.bound(path, expected)
        row = metrics.read(path)
        require(row["status"] == "completed" and all(type(row[k]) is type(v) and row[k] == v
                for k, v in binding.items()), "Invalid donor outcome")
        require(row["forecast_lock"] == parent_sha and parent_locked < timestamp(row["started_utc"])
                <= timestamp(row["completed_utc"]) < locked, "Invalid donor receipt time ordering")
        check_data(audit, row["data"])
        donors.append(row)
    prior_ids = {r["run_id"] for r in parent_plan} | set(parent_manifest["historical_sha256"]) | set(parent_manifest["calibration_sha256"])
    prior_seed_rows = parent_plan + transfer.pilot.plans()["calibration"] + transfer.pilot.plans()["profile"]
    require(not ids & prior_ids and not {r["seed"] for r in plan} & {r["seed"] for r in prior_seed_rows},
            "Target/prior run or seed overlap")
    known_rates = {r["lr"] for r in parent_plan} | set(transfer.pilot.RATES)
    require(all(not math.isclose(r["lr"], rate, rel_tol=1e-12, abs_tol=0.) for r in plan for rate in known_rates),
            "Target LR matches an earlier support or donor LR")
    parameters = metrics.read(root/"forecasts/parameters.json")
    require(set(parameters) == {"bias", "pairs"}, "Unexpected adaptation parameter blocks")
    expected_bias = {s: {m: parent_metrics["methods"][m]["by_cohort"]["800-"+s]["per_query_bias"]
                         for m in ("blend", "anchor_600")} for s in ("flat", "cosine")}
    require(parameters["bias"] == expected_bias, "Saved bias differs from the bound parent metrics")
    adaptation_comparison = Comparison()
    check_adaptations(parameters["pairs"], donors, adaptation_comparison)
    parent_predictions = {}
    for line in (parent/"forecasts/predictions.jsonl").read_text().splitlines():
        if line.strip():
            record = metrics.loads(line)
            if record["run_id"] in donor_ids and record["method"] in ("blend", "anchor_600"):
                key = record["run_id"], record["method"]
                require(key not in parent_predictions, "Duplicate adaptation donor prediction")
                parent_predictions[key] = metrics.vector(record["prediction"], "donor prediction")
    require(len(parent_predictions) == 80, "Missing adaptation donor predictions")
    for schedule in ("flat", "cosine"):
        group = sorted((r for r in donors if r["schedule"] == schedule), key=lambda r:r["run_id"])
        for method in ("blend", "anchor_600"):
            bias = np.mean([parent_predictions[r["run_id"], method]-np.array(r["future"]) for r in group], axis=0)
            adaptation_comparison.same(parameters["bias"][schedule][method], bias.tolist(), "donor bias")

    collected, spans, workers, expected_pts = {}, {}, {}, set()
    receipt_hashes = {}
    for stage in ("prefix", "outcomes"):
        rows, totals, intervals, last_end = {}, defaultdict(float), [], {}
        for position, binding in enumerate(plan):
            rid = binding["run_id"]
            attempt_path, result_path = (root/stage/(rid+suffix) for suffix in (".attempt.json", ".json"))
            attempt, row = metrics.read(attempt_path), metrics.read(result_path)
            receipt_hashes[f"{stage}/{rid}.attempt.json"] = digest(attempt_path)
            receipt_hashes[f"{stage}/{rid}.json"] = digest(result_path)
            require(set(attempt) == metrics.FIELDS | {"stage", "shard", "started_utc", "data", "config",
                    "plan_sha256", "forecast_lock", "source_sha256"}, "Unexpected attempt receipt fields")
            require(all(k in row and type(row[k]) is type(v) and row[k] == v for k, v in attempt.items()),
                    "Attempt/result receipt differs")
            require(all(type(row[k]) is type(v) and row[k] == v for k, v in binding.items())
                    and row["status"] == "completed", "Run binding or completion status mismatch")
            require(row["stage"] == stage and type(row["shard"]) is int and row["shard"] == position % 2
                    and row["plan_sha256"] == manifest["plan_sha256"], "Wrong stage, shard or plan")
            start, end = timestamp(row["started_utc"]), timestamp(row["completed_utc"])
            require(start <= end and metrics.number(row["elapsed_s"]) and row["elapsed_s"] >= 0,
                    "Invalid receipt duration")
            require(row["shard"] not in last_end or last_end[row["shard"]] <= start,
                    "Overlapping or out-of-order receipts on one worker")
            last_end[row["shard"]] = end
            require(metrics.number(row["state_seconds"]) and row["state_seconds"] >= 0, "Invalid cutoff logging duration")
            check_visible(row)
            check_config(row)
            check_data(audit, row["data"])
            check_sources(audit, row["source_sha256"], COLLECT_SOURCES)
            require(all(row["source_sha256"][k] == manifest["source_sha256"][k] for k in COLLECT_SOURCES),
                    "Collection and issuance code differ")
            cutoff = root/"prefix"/(rid+".cutoff.pt")
            audit.bound(cutoff, row["cutoff_sha256"])
            expected_pts.add(cutoff.resolve())
            if stage == "prefix":
                require(end < locked and row["forecast_lock"] is None, "Prefix was not complete before the lock")
                require(not {"future", "future_steps", "final_sha256"}.intersection(row), "Prefix exposes future outcomes")
                audit.bound(result_path, manifest["prefix_sha256"][rid])
            else:
                require(start > locked and row["forecast_lock"] == lock_sha, "Continuation predates or lacks its lock")
                prior = collected["prefix"][rid]
                require(all(row[k] == prior[k] for k in (*metrics.FIELDS, "prefix", "prefix_steps", "state",
                                                        "state_seconds", "cutoff_sha256", "config", "data")),
                        "Continuation changed its saved prefix, configuration or data")
                require(timestamp(prior["completed_utc"]) < start, "Continuation precedes its prefix")
                require(row["future_steps"] == [1200*i//100 for i in range(10, 101, 5)], "Wrong future query support")
                require((metrics.vector(row["future"], "future") >= 0).all(), "Invalid observed NLL")
                require(row["verified_uninterrupted"] is False, "Unexpected uninterrupted verification claim")
                final = root/"prefix"/(rid+".final.pt")
                audit.bound(final, row["final_sha256"])
                expected_pts.add(final.resolve())
            rows[rid] = row
            totals[str(row["shard"])] += row["elapsed_s"]
            intervals.append((start, end))
        collected[stage], workers[stage] = rows, dict(totals)
        spans[stage] = {"first_start": min(t[0] for t in intervals).isoformat(),
                        "last_end": max(t[1] for t in intervals).isoformat(),
                        "worker_elapsed_total": sum(totals.values()), "runs": len(rows)}
    require({p.resolve() for p in root.rglob("*.pt")} == expected_pts, "Unbound or missing extension checkpoint")
    warmups = defaultdict(list)
    for row in collected["prefix"].values():
        warmups[row["recipe"], row["seed"]].append(row)
    require(len(warmups) == 20, "Unexpected warmup pair count")
    for rows in warmups.values():
        require(len(rows) == 2 and {r["schedule"] for r in rows} == {"flat", "cosine"}, "Missing paired schedule")
        require((rows[0]["prefix"], rows[0]["state"], rows[0]["prefix_steps"]) ==
                (rows[1]["prefix"], rows[1]["state"], rows[1]["prefix_steps"]), "Warmups differ across schedules")

    saved = metrics.read(root/"metrics.json")
    recomputed = metrics.evaluate(root)
    metric_comparison = Comparison()
    metric_comparison.same(saved, recomputed, "metrics")
    supplied = {}
    for line in (root/"forecasts/predictions.jsonl").read_text().splitlines():
        if line.strip():
            row = metrics.loads(line)
            key = row["run_id"], row["method"]
            require(key not in supplied, "Duplicate prediction")
            supplied[key] = row["prediction"]
    require(set(supplied) == {(rid, method) for rid in ids for method in methods}, "Incomplete prediction coverage")
    prediction_comparison = Comparison()
    immutable_model, immutable_parameters = copy.deepcopy(model), copy.deepcopy(parameters)
    replay_start = time.perf_counter()
    for binding in plan:
        rid = binding["run_id"]
        # No outcome, target identity or other target example is passed to extend.
        visible = {k: copy.deepcopy(collected["prefix"][rid][k]) for k in INPUT | {"state"}}
        original_visible = copy.deepcopy(visible)
        curves = transfer.extend(model, visible, parameters)
        require(sorted(curves) == methods, "Replayed method coverage differs")
        for method in methods:
            metrics.vector(curves[method], "replayed prediction")
            prediction_comparison.same(supplied[rid, method], curves[method], f"prediction/{rid}/{method}")
        require(visible == original_visible, "Predictor mutated visible input")
    require(model == immutable_model and parameters == immutable_parameters, "Predictor mutated saved coefficients")
    replay_seconds = time.perf_counter()-replay_start
    return {"status": "passed", "runs": len(plan), "recipes": len({r["recipe"] for r in plan}),
            "methods": len(methods), "prediction_rows": len(supplied), "warmup_identity_groups": len(warmups),
            "model_sha256": transfer.MODEL, "parent_lock_sha256": parent_sha, "extension_lock_sha256": lock_sha,
            "locked_utc": lock["locked_utc"], "source_bindings_verified": sorted(audit.sources),
            "donor_runs": len(donors), "split_checks": {
                "target_ids_disjoint_from_parent_history_and_calibration": True,
                "target_seeds_disjoint_from_parent_panel_calibration_profiles": True,
                "target_lrs_distinct_from_parent_panel_and_historical_grid": True},
            "hashed_files": len(audit.hashes), "checkpoint_files_hashed_without_loading": len(expected_pts),
            "receipt_files_hashed": len(receipt_hashes),
            "receipt_hash_index_sha256": hashlib.sha256(json.dumps(receipt_hashes, sort_keys=True).encode()).hexdigest(),
            "worker_elapsed_seconds": workers, "stage_spans": spans,
            "total_collection_worker_seconds": sum(sum(x.values()) for x in workers.values()),
            "forecast_issuance_wall_seconds": manifest["wall_seconds"],
            "optimizer_steps": {"prefix": 40*60, "suffix": 40*1140, "total": 40*1200},
            "minimum_lock_to_continuation_seconds": min((timestamp(r["started_utc"])-locked).total_seconds()
                                                        for r in collected["outcomes"].values()),
            "adaptation_descriptive_numbers_compared": adaptation_comparison.numbers,
            "max_adaptation_descriptive_error": adaptation_comparison.max_absolute_error,
            "prediction_numbers_compared": prediction_comparison.numbers,
            "max_prediction_absolute_error": prediction_comparison.max_absolute_error,
            "metric_numbers_compared": metric_comparison.numbers,
            "max_metric_absolute_error": metric_comparison.max_absolute_error,
            "numeric_tolerance": {"absolute": ABS_TOL, "relative": REL_TOL},
            "prediction_replay_seconds": replay_seconds, "audit_seconds": time.perf_counter()-began,
            "verifier_sha256": digest(__file__),
            "verifier_helper_sha256": digest(REPO/"scripts/verify_horizon_pilot.py"),
            "limitations": ["Saved receipt ordering is audited; hardware behavior is not independently witnessed.",
                "No checkpoint is loaded and no training or global parameter fitting is performed. The saved predictor's prescribed prefix calibration is replayed.",
                "Adaptation coefficients are hash-bound and reused, not refitted. This verifies replay, not an independent reconstruction of the adaptation fit.",
                "Original predictor and parent forecast artifacts are hash-checked; the entire earlier training corpus is not reaudited here."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify(args.root)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RuntimeError, ImportError, IndexError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, allow_nan=False))
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
