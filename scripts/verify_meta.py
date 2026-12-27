"""Verify frozen GRU meta forecasts and save a new audit.json, without GPU work.

Usage: python -m scripts.verify_meta ROOT DEST
The plan and lock must match the preserved reports/<ROOT.name> copies. A file
comparison does not itself establish Git commit status or independently attest
remote timestamps. No checkpoints are deserialized.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.verify_architecture_study import Audit, TEXT, digest, exact, number, pairs, read, require, timestamp
from scripts.verify_transition import Comparison, check_config, check_state, visible, preflight, plan as old_plan

RATES = (.000347, .000411, .000503, .000601, .000719, .000861,
         .001031, .001233, .001477, .001769, .002119, .002537)
SCREEN = (0, 3, 4, 7, 8, 11)
CONFIRM = (1, 2, 5, 6, 9, 10)
OLD_NAME = "transition-gru-2026-12-26"


def targets():
    return [dict(run_id=f"t{j}-{schedule}-{rep}", seed=128000+10*j+rep,
                 lr=lr, schedule=schedule, width=270, layers=4, architecture="gru",
                 wd=.075, cell="gru_large", steps=800)
            for j, lr in enumerate(RATES) for schedule in ("flat", "cosine") for rep in range(4)]


def prior_paths(runs):
    paths = [Path(runs)/name/file for name in ("architecture-study-2026-12-26", "architecture-transfer-2026-12-26")
             for file in ("plan.json", "profile.json", "calibration.json")]
    return paths + [Path(runs)/OLD_NAME/file for file in ("plan.json", "profile0.json", "profile1.json")]


def check_freshness(paths, new_rows):
    """Read prior GRU plans/configurations, never their trajectory outcomes."""
    prior, bindings = [], {}

    def visit(value):
        if isinstance(value, list):
            for row in value:
                visit(row)
        elif isinstance(value, dict):
            if "lr" in value and "seed" in value and (value.get("architecture") == "gru"
                    or str(value.get("cell", "")).startswith("gru")):
                require(number(value["lr"]) and type(value["seed"]) is int, "Invalid prior GRU binding")
                prior.append((value["lr"], value["seed"]))
            for key in ("development", "targets"):
                if key in value:
                    visit(value[key])
            if "config" in value:
                c = value["config"]
                if c.get("metadata", {}).get("architecture") == "gru":
                    prior.append((c["optimizer"]["learning_rate"], c["seed"]))

    for path in paths:
        path = Path(path)
        visit(read(path)); bindings[str(path)] = digest(path)
    require(prior, "No prior GRU plans were checked")
    rates, seeds = {r["lr"] for r in new_rows}, {r["seed"] for r in new_rows}
    old_rates, old_seeds = {r[0] for r in prior}, {r[1] for r in prior}
    require(rates.isdisjoint(old_rates), f"New learning rate collides with prior GRUs: {sorted(rates & old_rates)}")
    require(seeds.isdisjoint(old_seeds), f"New seed collides with prior GRUs: {sorted(seeds & old_seeds)}")
    return {"prior_plan_profile_rows": len(prior), "prior_unique_lrs": sorted(old_rates),
            "prior_unique_seed_count": len(old_seeds), "new_lrs": len(rates), "new_seeds": len(seeds),
            "rate_collisions": [], "seed_collisions": [], "source_sha256": bindings,
            "identity": "Study-qualified run IDs; bare t-prefixed IDs can repeat across studies."}


def check_sources(audit, bindings, repo):
    require(isinstance(bindings, dict) and bindings, "Missing source bindings")
    for name, expected in bindings.items():
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts and len(path.parts) >= 2
                and path.suffix in (".py", ".sh"), "Sources must use safe repo-relative code paths")
        audit.bound(repo/path, expected); audit.sources.add(name)


def check_data(audit, data, repo):
    require(isinstance(data, dict) and set(data) == set(TEXT), "Unexpected data partitions")
    for split, (sha, size) in TEXT.items():
        entry = data[split]
        require(entry["sha256"] == sha and type(entry["bytes"]) is int and entry["bytes"] == size, "Pinned data differs")
        paths = [repo/"data/gpu-poc-text-20261120"/(split+".txt"),
                 repo/"data/gpu-poc-text"/(split+".txt"), Path(entry["path"])]
        path = next((p for p in paths if p.is_file()), None)
        require(path is not None, f"Missing pinned {split} data")
        audit.bound(path, sha, size)


def check_telemetry(row):
    require(len(row["telemetry"]) == 20, "Telemetry must cover 40:800:40")
    require(isinstance(row["state"], list) and len(row["state"]) == 4, "State must cover 40:160:40")
    for state in row["state"]:
        check_state(state)
    for i, entry in enumerate(row["telemetry"], 1):
        require(set(entry) == {"step", "train_loss", "gradient_norm", "weight_norm", "learning_rate"}
                and entry["step"] == 40*i and all(number(v) and v >= 0 for v in entry.values()), "Invalid telemetry")
        factor = 1. if row["schedule"] == "flat" else .1+.9*(1+math.cos(math.pi*(i*40-40)/760))/2
        require(abs(entry["learning_rate"]-row["lr"]*factor) <= 1e-15, "Wrong learning-rate trace")
        if i <= 4:
            require(entry["gradient_norm"] == row["state"][i-1]["grad_preclip_global_norm"], "State/gradient telemetry differs")


def verify_models(audit, root, repo, api, model, seal, methods):
    """Bind published weights exactly; refit only the added development methods."""
    old = root.parent/OLD_NAME
    published = repo/"reports"/OLD_NAME
    require(set(model) == {"centered", "historical", "extra"}, "Unexpected predictor bundle")
    require(exact(seal["published"], api.PINNED), "Published provenance differs from frozen pins")
    for name, sha in api.PINNED.items():
        require(Path(name).name == name, "Unsafe published binding")
        audit.bound(published/name, sha)
    for name, sha in api.FUNCTIONS.items():
        audit.bound(repo/name, sha)
    prior_lock = read(published/"lock.json")
    audit.bound(old/"model.json", prior_lock["model"])
    require(seal["historical_sha256"] == prior_lock["model"], "Historical model binding differs")
    require(exact(model["centered"], read(published/"centered.json")["predictor"]), "Frozen published predictor was refitted or changed")
    require(exact(model["historical"], read(old/"model.json")), "Original model changed")
    require(model["centered"]["development_sha256"] == model["historical"]["development_sha256"], "Different historical donors")
    expected = old_plan("development")
    require(set(seal["development"]) == {r["run_id"] for r in expected}
            and exact(seal["development"], prior_lock["development"]), "Training rows differ from original development")
    for binding in expected:
        path = old/"development"/(binding["run_id"]+".json")
        audit.bound(path, seal["development"][binding["run_id"]])
        row = read(path)
        require(row["status"] == "completed" and all(exact(row[k], v) for k, v in binding.items()), "Invalid original donor")
        require(timestamp(row["completed_utc"]) < timestamp(seal["locked_utc"]), "Donor completed after freeze")
    extra, hashes = api.fit_extra(old)
    require(exact(hashes, seal["development"]), "Extra-method refit used different rows")
    comparison = Comparison()
    comparison.same(model["extra"], extra, "extra-method development refit")
    require(set(model["extra"]["training_ids"]) == set(seal["development"])
            and len(model["extra"]["training_ids"]) == 40, "Extra methods include unsupported training IDs")
    require(model["extra"]["development_sha256"] == model["historical"]["development_sha256"], "Extra methods use another development corpus")
    golden = {}
    for line in (published/"centered-predictions.jsonl").read_text().splitlines():
        item = json.loads(line, object_pairs_hook=pairs)
        if item["block"] == "loss" and item["cutoff"] == 160:
            require(item["run_id"] not in golden, "Duplicate frozen regression fixture")
            golden[item["run_id"]] = item["prediction"]
    require(set(golden) == {r["run_id"] for r in old_plan("targets")}, "Incomplete published regression fixtures")
    replay = Comparison()
    for rid, prediction in golden.items():
        path = old/"locks"/(rid+"-160.json")
        x = read(path)["visible"]
        forecasts = api.predict(model, x)
        require(sorted(forecasts) == methods, "Method inventory differs on historical fixtures")
        replay.same(prediction, forecasts["frozen_20"], "published primary replay/"+rid)
        audit.bound(path)
    require(replay.maximum <= 1e-12 and seal["replay"]["count"] == 48
            and number(seal["replay"]["max_abs_error"]) and seal["replay"]["max_abs_error"] <= 1e-12,
            "Frozen primary differs from previously published forecasts")
    return {"development_runs": 40, "refit_numeric_values": comparison.count,
            "maximum_extra_refit_error": comparison.maximum, "published_replay_runs": len(golden),
            "maximum_published_replay_error": replay.maximum,
            "primary_reestimated": False, "historical_reestimated": False}


def verify(root, *, repo=None, api=None):
    started = time.monotonic()
    repo = REPO if repo is None else Path(repo).resolve()
    root = Path(root).resolve()
    if api is None:
        from tdmodel import meta_freeze as api
    audit = Audit()
    expected = targets()
    freshness = check_freshness(prior_paths(root.parent), expected)
    for name, sha in freshness["source_sha256"].items():
        audit.bound(name, sha)
    saved, seal = read(root/"plan.json"), read(root/"lock.json")
    preserved = repo/"reports"/root.name
    audit.bound(root/"plan.json", audit.bound(preserved/"plan.json"))
    audit.bound(root/"lock.json", audit.bound(preserved/"lock.json"))
    essential = {"created", "sources", "cutoffs", "methods", "query_steps", "targets", "screen_lrs", "confirm_lrs"}
    require(essential <= set(saved), "Incomplete plan schema")
    require(exact(saved["targets"], expected) and exact(api.targets(), expected), "Changed target grid")
    require(exact(saved["screen_lrs"], [RATES[i] for i in SCREEN])
            and exact(saved["confirm_lrs"], [RATES[i] for i in CONFIRM]), "Screen/confirmation split changed")
    require(exact(saved["cutoffs"], [160]) and exact(saved["query_steps"], list(range(200, 801, 40))), "Wrong fixed observation/query grid")
    methods = saved["methods"]
    require(isinstance(methods, list) and methods and all(isinstance(m, str) and m for m in methods)
            and methods == sorted(set(methods)) and {"recipe_mean", "frozen_20", "last_alignment"} <= set(methods), "Invalid method set")
    require(exact(saved["sources"], api.sources()), "Collected code differs from current bound predictor/collector")
    check_sources(audit, saved["sources"], repo)
    plan_sha, model_lock = audit.bound(root/"plan.json"), audit.bound(root/"lock.json")
    require({"model", "plan", "development", "historical_sha256", "published", "replay", "locked_utc"} <= set(seal), "Incomplete predictor lock")
    audit.bound(root/"plan.json", seal["plan"]); audit.bound(root/"model.json", seal["model"])
    created, locked = timestamp(saved["created"]), timestamp(seal["locked_utc"])
    require(created < locked, "Model lock predates plan")
    model = read(root/"model.json")
    fitting = verify_models(audit, root, repo, api, model, seal, methods)
    profiles = preflight(audit, root)

    ids = {r["run_id"] for r in expected}
    require(not list((root/"attempts").glob("*.failed.json")), "Failed attempts need explicit review")
    require({p.stem for p in (root/"targets").glob("*.json")} == ids, "Incomplete or extra target results")
    require({p.stem for p in (root/"attempts").glob("*.json")} == ids, "Incomplete or extra attempts")
    comparisons = Comparison()
    rows, forecasts, checkpoints, locks = {}, {}, set(), set()
    workers, schedule_time, starts, ends, gaps = defaultdict(float), defaultdict(float), [], [], []
    for index, binding in enumerate(expected):
        rid = binding["run_id"]
        path, attempt_path = root/"targets"/(rid+".json"), root/"attempts"/(rid+".json")
        row, attempt = read(path), read(attempt_path)
        require(set(attempt) == set(binding) | {"started_utc", "worker", "config", "data", "plan_sha256", "model_lock"}, "Attempt schema changed")
        require(all(k in row and exact(row[k], v) for k, v in binding.items())
                and all(k in row and exact(row[k], v) for k, v in attempt.items()), "Attempt/plan/result mismatch")
        require(row["status"] == "completed" and type(row["worker"]) is int and row["worker"] == index%4
                and row["plan_sha256"] == plan_sha and row["model_lock"] == model_lock, "Status/worker/frozen binding differs")
        check_config(row); check_telemetry(row); check_data(audit, row["data"], repo)
        require(isinstance(row["loss"], list) and len(row["loss"]) == 21
                and all(number(v) and v >= 0 for v in row["loss"]), "Invalid 0:800:40 validation curve")
        begin, end = timestamp(row["started_utc"]), timestamp(row["completed_utc"])
        require(locked < begin < end and number(row["elapsed_s"]) and row["elapsed_s"] > 0, "Target timing violates frozen model")
        require(set(row["checkpoints"]) == {"160", "800"} and set(row["locks"]) == {"160"}, "Wrong checkpoint/seal inventory")
        for step, sha in row["checkpoints"].items():
            cp = root/"checkpoints"/f"{rid}-{step}.pt"
            audit.bound(cp, sha); checkpoints.add(cp.resolve())
        issued_path = root/"locks"/f"{rid}-160.json"
        locks.add(issued_path.resolve())
        resume = row["locks"]["160"]
        require(set(resume) == {"sha256", "resume_utc"}, "Unexpected continuation receipt")
        audit.bound(issued_path, resume["sha256"])
        issued = read(issued_path)
        require(set(issued) == {"run_id", "cutoff", "visible", "forecasts", "model_lock", "checkpoint", "issued_utc"}, "Unexpected forecast seal")
        require(issued["run_id"] == rid and type(issued["cutoff"]) is int and issued["cutoff"] == 160
                and issued["checkpoint"] == row["checkpoints"]["160"] and issued["model_lock"] == model_lock, "Forecast lock/checkpoint differs")
        require(exact(issued["visible"], visible(row, 160)), "Visible prefix differs or contains future fields")
        issued_time, resume_time = timestamp(issued["issued_utc"]), timestamp(resume["resume_utc"])
        require(begin < issued_time < resume_time < end, "Forecast not sealed before continuation")
        prediction = api.predict(model, issued["visible"])
        require(sorted(prediction) == methods and sorted(issued["forecasts"]) == methods, "Method set differs")
        comparisons.same(issued["forecasts"], prediction, f"forecast/{rid}")
        for method, values in issued["forecasts"].items():
            require(isinstance(values, list) and len(values) == 16
                    and all(number(v) and v >= 0 for v in values), "Invalid forecast vector")
            forecasts[rid, method] = values
        audit.bound(path); audit.bound(attempt_path)
        rows[rid] = row; workers[str(row["worker"])] += row["elapsed_s"]
        schedule_time[row["schedule"]] += row["elapsed_s"]
        starts.append(begin); ends.append(end); gaps.append((resume_time-issued_time).total_seconds())
    require({p.resolve() for p in (root/"locks").glob("*.json")} == locks, "Unbound forecast seal")
    require({p.resolve() for p in root.rglob("*.pt")} == checkpoints | {root/f"profile{i}.pt" for i in (0, 1)}, "Unbound or missing checkpoint")
    warmups = defaultdict(list)
    for row in rows.values():
        warmups[row["lr"], row["seed"]].append(row)
    for matched in warmups.values():
        require(len(matched) == 2 and {r["schedule"] for r in matched} == {"flat", "cosine"}, "Incomplete schedule pair")
        require(exact(matched[0]["loss"][:2], matched[1]["loss"][:2])
                and exact(matched[0]["state"][:1], matched[1]["state"][:1]), "Matched 40-step warmup differs")
    combined = set()
    for line in (root/"predictions.jsonl").read_text().splitlines():
        require(line.strip(), "Blank prediction row")
        record = json.loads(line, object_pairs_hook=pairs)
        require(isinstance(record, dict) and set(record) == {"run_id", "method", "cutoff", "prediction"}
                and type(record["cutoff"]) is int and record["cutoff"] == 160, "Invalid combined forecast schema")
        key = record["run_id"], record["method"]
        require(key in forecasts and key not in combined and exact(record["prediction"], forecasts[key]), "Changed/duplicate/unknown combined forecast")
        combined.add(key)
    require(combined == set(forecasts), "Incomplete combined predictions")
    audit.bound(root/"predictions.jsonl")
    return {"status": "passed", "root": str(root), "target_runs": 96, "target_lr_groups": 12,
            "screen_runs": 48, "confirm_runs": 48, "cutoff": 160, "queries": 16, "methods": methods,
            "attempts": 96, "bound_checkpoints": len(checkpoints), "cutoff_seals": len(locks),
            "forecast_vectors": len(forecasts), "forecast_scalar_values": comparisons.count,
            "maximum_prediction_error": comparisons.maximum, "prediction_absolute_tolerance": 1e-8,
            "preserved_plan_sha256": plan_sha, "preserved_lock_sha256": model_lock,
            "preserved_bindings": str(preserved), "locked_utc": seal["locked_utc"], "freshness": freshness,
            "fitting": fitting, "warmup_equal_groups": len(warmups), "preflight": profiles,
            "collection_started_utc": min(starts).isoformat(), "collection_completed_utc": max(ends).isoformat(),
            "wall_span_s": (max(ends)-min(starts)).total_seconds(), "minimum_issue_to_resume_s": min(gaps),
            "worker_elapsed_s": dict(workers), "schedule_elapsed_s": dict(schedule_time),
            "worker_elapsed_sum_s": sum(workers.values()), "preflight_elapsed_s": sum(p["elapsed_s"] for p in profiles),
            "hashed_files": len(audit.hashes), "hashed_bytes": sum(p.stat().st_size for p in audit.hashes),
            "sources": sorted(audit.sources), "audit_seconds": time.monotonic()-started,
            "limitations": ["Preserved report copies are compared byte-for-byte; this audit does not run Git or establish commit dates.",
                "Saved timestamps establish recorded ordering, not independently attested remote execution.",
                "Checkpoints are hashed without loading tensors; CUDA replay is verified from prior preflight receipts, not rerun.",
                "Preflight checkpoint hashes are inventory only because those receipts omit previously saved checkpoint digests.",
                "The published primary and original model are compared exactly, never refitted; added methods are refitted on the original 40 development runs only.",
                "Predictor replay uses the bound implementation; this is not an independently implemented estimator.",
                "Four workers share devices; elapsed worker time includes checkpoint I/O and is not exclusive GPU compute."]}


def write_audit(root, dest, **kwargs):
    dest = Path(dest)
    path = dest/"audit.json"
    require(not path.exists(), "Audit output already exists; choose a fresh destination")
    result = verify(root, **kwargs)
    dest.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return {"status": "passed", "target_runs": 96, "output": str(path), "sha256": digest(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(write_audit(args.root, args.dest), sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AssertionError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
