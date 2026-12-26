"""Read-only audit of transition forecasts; no checkpoint loading or GPU work."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
from tdmodel import transition_fit as fitting
from tdmodel.transition_state import ADAM_FEATURES, GRAD_FEATURES
from scripts.verify_architecture_study import Audit, digest, exact, number, read, require, timestamp

TOLERANCE = 1e-8
RATES = {"development": (.00031, .00055, .00092, .00158, .00265),
         "targets": (.00038, .00049, .00073, .00112, .00142, .00202)}
SOURCES = {"transition_collect", "transition_fit", "transition_state", "architecture_collect",
           "architecture_models", "trajectory_collect", "horizon_collect", "horizon_metrics", "branching"}
STATE = set(GRAD_FEATURES+ADAM_FEATURES)


class Comparison:
    def __init__(self):
        self.count, self.maximum = 0, 0.

    def same(self, saved, actual, where="value"):
        if number(saved) and number(actual):
            error = abs(float(saved)-float(actual))
            require(error <= TOLERANCE, f"Numerical mismatch at {where}: absolute error {error}")
            self.maximum = max(self.maximum, error)
            self.count += 1
        elif isinstance(saved, dict) and isinstance(actual, dict):
            require(set(saved) == set(actual), f"Field mismatch: {where}")
            for key in saved:
                self.same(saved[key], actual[key], where+"/"+str(key))
        elif isinstance(saved, list) and isinstance(actual, list):
            require(len(saved) == len(actual), f"Length mismatch: {where}")
            for i, (a, b) in enumerate(zip(saved, actual)):
                self.same(a, b, where+f"/{i}")
        else:
            require(exact(saved, actual), f"Value mismatch: {where}")


def model_row(record):
    return {key: record[key] for key in fitting.COMPLETE}


def visible(record, cutoff):
    require(cutoff in fitting.CUTOFFS, "Unexpected observation cutoff")
    n = cutoff//40
    return {key: record[key][:n+1] if key == "loss" else record[key][:n] if key == "state" else record[key]
            for key in fitting.VISIBLE}


def plan(stage):
    base = 98000 if stage == "development" else 99000
    return [dict(run_id=f"{stage[0]}{j}-{schedule}-{rep}", seed=base+10*j+rep,
                 lr=lr, schedule=schedule, width=270, layers=4, architecture="gru", wd=.075,
                 cell="gru_large", steps=800)
            for j, lr in enumerate(RATES[stage]) for schedule in ("flat", "cosine") for rep in range(4)]


def check_config(row):
    c = row["config"]
    require(c["seed"] == row["seed"] and type(c["seed"]) is int and c["device"] == "cuda"
            and c["precision"] == "float32" and c["threads"] == 2, "Runtime configuration differs")
    require(c["model"] == dict(width=270, layers=4, heads=4, context_length=64, dropout=.1), "Large GRU differs")
    require(c["optimizer"] == dict(learning_rate=row["lr"], weight_decay=.075, betas=[.9, .95], clip_norm=1.), "Optimizer differs")
    require(c["training"] == dict(steps=800, batch_size=8, eval_every=800, eval_batches=4,
            warmup_steps=40, final_lr_ratio=1. if row["schedule"] == "flat" else .1), "Schedule differs")
    require(c["metadata"] == dict(schedule=row["schedule"], architecture="gru"), "Architecture metadata differs")
    require(c["data"]["kind"] == "text" and c["data"]["name"] == "wikitext-2-raw-v1", "Wrong dataset")


def check_state(item):
    require(isinstance(item, dict) and set(item) == STATE and all(number(v) for v in item.values()), "State feature schema differs")
    require(all(item[k] >= 0 for k in STATE if not k.endswith("cosine")), "Negative state magnitude")
    require(all(-1 <= item[k] <= 1 for k in STATE if k.endswith("cosine")), "Cosine outside [-1,1]")
    require(item["grad_recurrent_energy_fraction"] <= 1+1e-12, "Invalid recurrent gradient fraction")


def preflight(audit, root):
    results = []
    for worker in (0, 1):
        receipt = read(root/f"restore{worker}.json")
        require(all(receipt[k] is True for k in ("unchanged_resume_equal", "sibling_order_independent", "checkpoint_unmodified")),
                "Preflight restoration or sibling isolation failed")
        cfg = receipt["fixture_config"]
        require(receipt["architecture"] == "gru" and receipt["absolute_tolerance"] == 0
                and receipt["device"].startswith("cuda") and cfg["precision"] == "float32"
                and cfg["model"]["dropout"] > 0, "Preflight restoration scope changed")
        profile = read(root/f"profile{worker}.json")
        require(profile["checks"] == "passed" and number(profile["elapsed"]) and profile["elapsed"] > 0, "Profile/replay failed")
        check_config(dict(config=profile["config"], seed=97000+worker, lr=.001, schedule="cosine"))
        check_state(profile["gradient"])
        require([point["step"] for point in profile["curve"]] == [0, 40, 200]
                and all(number(point["value"]) and point["value"] >= 0 for point in profile["curve"]), "Wrong profile curve")
        environment = read(root/f"env{worker}.json")
        require(set(environment) == {"python", "torch", "cuda", "gpu", "numpy"}
                and all(isinstance(v, str) and v for v in environment.values()), "Incomplete CUDA environment")
        paths = {name: audit.bound(root/f"{name}{worker}.json") for name in ("restore", "profile", "env")}
        results.append({"worker": worker, "environment": environment, "elapsed_s": profile["elapsed"],
                        "receipt_sha256": paths, "checkpoint_sha256_computed_only": audit.bound(root/f"profile{worker}.pt"),
                        "checkpoint_prior_hash_binding": False})
    return results


def verify(root):
    started = time.monotonic()
    root = Path(root).resolve()
    audit, comparison = Audit(), Comparison()
    saved_plan = read(root/"plan.json")
    require(set(saved_plan) == {"created", "sources", "cutoffs", "methods", "query_steps", "development", "targets"}, "Plan schema differs")
    require(exact(saved_plan["cutoffs"], [40, 120, 160]) and exact(saved_plan["methods"], list(fitting.METHODS))
            and exact(saved_plan["query_steps"], list(range(200, 801, 40))), "Observation/method/query grid changed")
    expected = {stage: plan(stage) for stage in RATES}
    for stage, rows in expected.items():
        require(exact(saved_plan[stage], rows), f"Changed {stage} grid")
    require(set(saved_plan["sources"]) == SOURCES, "Incomplete code binding")
    audit.source(saved_plan["sources"])
    plan_sha = audit.bound(root/"plan.json")
    created = timestamp(saved_plan["created"])
    seal = read(root/"lock.json")
    require(set(seal) == {"model", "plan", "development", "locked_utc"}, "Model lock schema differs")
    audit.bound(root/"plan.json", seal["plan"]); audit.bound(root/"model.json", seal["model"])
    model_sha, locked = audit.bound(root/"lock.json"), timestamp(seal["locked_utc"])
    require(created < locked, "Model lock predates plan")
    ids = {stage: {r["run_id"] for r in rows} for stage, rows in expected.items()}
    seeds = {stage: {r["seed"] for r in rows} for stage, rows in expected.items()}
    require(ids["development"].isdisjoint(ids["targets"]) and seeds["development"].isdisjoint(seeds["targets"])
            and set(RATES["development"]).isdisjoint(RATES["targets"]), "Development and target support overlap")
    require(set(seal["development"]) == ids["development"], "Missing development hash binding")
    require(not list((root/"attempts").glob("*.failed.json")), "Failed attempts need explicit review")
    require({p.stem for p in (root/"attempts").glob("*.json")} == ids["development"] | ids["targets"], "Attempt inventory incomplete")
    stages, summaries, expected_checkpoints, warmups = {}, {}, set(), {}
    for stage, bindings in expected.items():
        require({p.stem for p in (root/stage).glob("*.json")} == ids[stage], f"Missing or unexpected {stage} records")
        rows, workers, starts, ends = {}, defaultdict(float), [], []
        for i, binding in enumerate(bindings):
            rid = binding["run_id"]
            row, attempt = read(root/stage/(rid+".json")), read(root/"attempts"/(rid+".json"))
            require(set(attempt) == set(binding) | {"started_utc", "worker", "config", "data", "plan_sha256", "model_lock"}, "Unexpected attempt schema")
            require(all(k in row and exact(row[k], v) for k, v in binding.items())
                    and all(k in row and exact(row[k], v) for k, v in attempt.items()), f"Attempt/plan/result mismatch: {rid}")
            require(row["status"] == "completed" and row["worker"] == i%4 and type(row["worker"]) is int
                    and row["plan_sha256"] == plan_sha, "Stage status/worker/plan differs")
            check_config(row); audit.data(row["data"])
            fitting.validate(model_row(row), complete=True, names=STATE)
            for state in row["state"]:
                check_state(state)
            require(len(row["telemetry"]) == 20, "Telemetry checkpoint grid differs")
            for j, telemetry in enumerate(row["telemetry"], 1):
                require(set(telemetry) == {"step", "train_loss", "gradient_norm", "weight_norm", "learning_rate"}
                        and telemetry["step"] == j*40 and all(number(v) and v >= 0 for v in telemetry.values()), "Invalid telemetry")
                if j <= 4:
                    require(row["state"][j-1]["grad_preclip_global_norm"] == telemetry["gradient_norm"], "State not bound to same update telemetry")
                factor = 1. if row["schedule"] == "flat" else .1+.9*(1+np.cos(np.pi*(j*40-40)/760))/2
                require(abs(telemetry["learning_rate"]-row["lr"]*factor) <= 1e-15, "Telemetry learning rate differs")
            begin, end = timestamp(row["started_utc"]), timestamp(row["completed_utc"])
            require(created < begin < end and number(row["elapsed_s"]) and row["elapsed_s"] > 0, "Invalid collection timing")
            points = {"800"} if stage == "development" else {"40", "120", "160", "800"}
            require(set(row["checkpoints"]) == points, "Wrong checkpoint inventory")
            for point, sha in row["checkpoints"].items():
                path = root/"checkpoints"/f"{rid}-{point}.pt"
                audit.bound(path, sha); expected_checkpoints.add(path.resolve())
            if stage == "development":
                require(row["model_lock"] is None and row["locks"] == {} and end < locked, "Development used/continued after frozen model")
                audit.bound(root/stage/(rid+".json"), seal["development"][rid])
            else:
                require(row["model_lock"] == model_sha and begin > locked and set(row["locks"]) == {"40", "120", "160"}, "Target started before model lock or has incomplete seals")
            audit.bound(root/stage/(rid+".json")); audit.bound(root/"attempts"/(rid+".json"))
            rows[rid] = row; starts.append(begin); ends.append(end); workers[str(row["worker"])] += row["elapsed_s"]
        groups = defaultdict(list)
        for row in rows.values():
            groups[row["lr"], row["seed"]].append(row)
        for matched in groups.values():
            require(len(matched) == 2 and {r["schedule"] for r in matched} == {"flat", "cosine"}, "Incomplete schedule pairing")
            require(exact(matched[0]["loss"][:2], matched[1]["loss"][:2])
                    and exact(matched[0]["state"][:1], matched[1]["state"][:1]), "Matched 40-step warmup differs")
        warmups[stage] = len(groups)
        stages[stage] = rows
        summaries[stage] = {"runs": len(rows), "started_utc": min(starts).isoformat(), "completed_utc": max(ends).isoformat(),
                            "wall_span_s": (max(ends)-min(starts)).total_seconds(), "worker_elapsed_s": dict(workers),
                            "elapsed_sum_s": sum(workers.values())}
    require({p.resolve() for p in (root/"checkpoints").glob("*.pt")} == expected_checkpoints, "Unbound or missing checkpoint")

    model = read(root/"model.json")
    development = [model_row(stages["development"][r["run_id"]]) for r in expected["development"]]
    comparison.same(model, fitting.fit(development), "development-only refit")
    refit_error, refit_numbers = comparison.maximum, comparison.count
    require(set(model["training_ids"]) == ids["development"], "Model contains unsupported training IDs")
    for cutoff, entry in model["cutoffs"].items():
        for name in entry["feature_names"]:
            if ":" in name:
                require(int(name.split(":", 1)[0]) <= int(cutoff), "Future state enters earlier model")

    seals, expected_locks, gaps = {}, set(), []
    prediction_comparison = Comparison()
    for rid, row in stages["targets"].items():
        previous = timestamp(row["started_utc"])
        for cutoff in fitting.CUTOFFS:
            path = root/"locks"/f"{rid}-{cutoff}.json"
            expected_locks.add(path.resolve())
            receipt = row["locks"][str(cutoff)]
            require(set(receipt) == {"sha256", "resume_utc"}, "Bad resume receipt")
            audit.bound(path, receipt["sha256"])
            record = read(path)
            require(set(record) == {"run_id", "cutoff", "visible", "forecasts", "model_lock", "checkpoint", "issued_utc"}, "Unexpected per-cutoff seal fields")
            require(record["run_id"] == rid and type(record["cutoff"]) is int and record["cutoff"] == cutoff
                    and record["model_lock"] == model_sha and record["checkpoint"] == row["checkpoints"][str(cutoff)], "Wrong cutoff/model/checkpoint binding")
            require(exact(record["visible"], visible(row, cutoff)), "Saved observation differs or exposes future")
            issued, resumed = timestamp(record["issued_utc"]), timestamp(receipt["resume_utc"])
            require(previous < issued < resumed < timestamp(row["completed_utc"]), "Forecast seal does not precede continuation")
            previous = resumed; gaps.append((resumed-issued).total_seconds())
            prediction_comparison.same(record["forecasts"], fitting.predict(model, record["visible"]), f"prediction/{rid}/{cutoff}")
            require(set(record["forecasts"]) == set(fitting.METHODS), "Incomplete method forecasts")
            for method, values in record["forecasts"].items():
                require(isinstance(values, list) and len(values) == 16 and all(number(v) and v >= 0 for v in values), "Invalid prediction values")
                seals[rid, cutoff, method] = values
    require({p.resolve() for p in (root/"locks").glob("*.json")} == expected_locks, "Missing or extra cutoff seals")
    combined = {}
    for line in (root/"predictions.jsonl").read_text().splitlines():
        require(line.strip(), "Empty combined prediction row")
        record = json.loads(line)
        require(isinstance(record, dict) and set(record) == {"run_id", "cutoff", "method", "prediction"}, "Bad combined forecast schema")
        require(type(record["cutoff"]) is int, "Noninteger combined cutoff")
        key = record["run_id"], record["cutoff"], record["method"]
        require(key in seals and key not in combined and exact(record["prediction"], seals[key]), "Changed/duplicate/unknown combined forecast")
        combined[key] = record["prediction"]
    require(set(combined) == set(seals), "Incomplete combined forecasts")
    audit.bound(root/"predictions.jsonl")
    profiles = preflight(audit, root)
    require({p.resolve() for p in root.rglob("*.pt")} == expected_checkpoints | {root/f"profile{i}.pt" for i in (0, 1)}, "Unexpected study checkpoint file")
    elapsed = sum(s["elapsed_sum_s"] for s in summaries.values())
    return {"status": "passed", "root": str(root), "development_runs": 40, "target_runs": 48,
            "target_lr_groups": 6, "attempts": 88, "checkpoints_bound": len(expected_checkpoints),
            "preflight_checkpoints_hashed_without_prior_binding": 2, "cutoff_seals": len(expected_locks),
            "forecast_vectors": len(combined), "forecast_scalar_values": prediction_comparison.count,
            "maximum_prediction_absolute_error": prediction_comparison.maximum, "maximum_refit_absolute_error": refit_error,
            "refit_numeric_comparisons": refit_numbers, "absolute_tolerance": TOLERANCE,
            "model_locked_utc": seal["locked_utc"], "minimum_issue_to_resume_s": min(gaps),
            "warmup_equal_groups": warmups, "state_features": sorted(STATE), "sources": sorted(audit.sources),
            "hashed_files": len(audit.hashes), "hashed_bytes": sum(p.stat().st_size for p in audit.hashes),
            "stages": summaries, "collection_worker_elapsed_s": elapsed, "preflight": profiles,
            "preflight_elapsed_s": sum(p["elapsed_s"] for p in profiles), "audit_seconds": time.monotonic()-started,
            "limitations": ["Saved timestamps establish recorded ordering, not independently attested remote execution.",
                "Checkpoints are hashed without deserialization; exact CUDA replay and nonmutation are verified from preflight receipts, not rerun.",
                "The two preflight checkpoint files have no previously saved expected digest; their computed hashes are inventory only.",
                "Numerical reconstruction uses the hash-bound implementation and development labels only; it is not an independent estimator implementation.",
                "Four workers can share devices; elapsed worker time includes logging/I/O and is not exclusive GPU compute.",
                "State consists of the twelve gradient/Adam summaries. Training-loss telemetry is preserved but is not passed to these predictors."]}


def self_test():
    """In-memory numerical and leakage regressions; no experiment files read."""
    rows = []
    for j, rate in enumerate((.0003, .0005, .0009, .0015, .0027)):
        for schedule in ("flat", "cosine"):
            for seed in range(4):
                loss = (3.2-1/(1+np.exp(-(fitting.GRID-300+15*seed+8*j)/70))
                        + .1*(schedule == "cosine")*fitting.GRID/800).tolist()
                state = [dict(grad_norm=.5+seed*.1+i*.02, adam_m=.01*(j+1)*(i+1), loss_mean=loss[i+1])
                         for i in range(4)]
                rows.append(dict(cell="gru_large", lr=rate, schedule=schedule, seed=seed,
                                 run_id=f"{j}-{schedule}-{seed}", loss=loss, state=state))
    saved = fitting.fit(rows)
    compared = Comparison()
    compared.same(json.loads(json.dumps(saved)), fitting.fit(list(reversed(rows))))
    predictions = 0
    for row in rows[:4]:
        for cutoff in fitting.CUTOFFS:
            before = fitting.predict(saved, visible(row, cutoff))
            changed = copy.deepcopy(row)
            changed["loss"][cutoff//40+1:] = [999.]*(20-cutoff//40)
            for state in changed["state"][cutoff//40:]:
                state.update({key: 999. for key in state})
            compared.same(before, fitting.predict(saved, visible(changed, cutoff)))
            predictions += len(before)
    corrupted = copy.deepcopy(saved)
    corrupted["cutoffs"]["40"]["models"]["timing_loss"]["coef"][0] += 1e-4
    try:
        Comparison().same(saved, corrupted)
    except ValueError:
        pass
    else:
        raise AssertionError("Changed model was accepted")
    try:
        Comparison().same([True], [1])
    except ValueError:
        pass
    else:
        raise AssertionError("Boolean was accepted as a numeric prediction")
    return {"status": "passed", "scope": "in-memory synthetic numeric and future-input regressions",
            "development_rows": len(rows), "prediction_vectors": predictions,
            "numeric_comparisons": compared.count, "maximum_absolute_error": compared.maximum}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic checks entirely in memory")
    args = parser.parse_args(argv)
    if args.self_test and args.root is not None:
        parser.error("--self-test does not take an experiment directory")
    if not args.self_test and args.root is None:
        parser.error("ROOT is required")
    try:
        print(json.dumps(self_test() if args.self_test else verify(args.root), sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
