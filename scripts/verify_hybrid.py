"""Audit the preserved long-horizon, cross-architecture hybrid study.

python -m scripts.verify_hybrid ROOT DEST writes a fresh DEST/audit.json only
after complete verification. No CUDA work, checkpoint loading or target fitting.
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

from scripts.verify_architecture_study import Audit, digest, exact, number, pairs, read, require, timestamp
from scripts.verify_meta import check_data, check_freshness, check_sources, prior_paths
from scripts.verify_transition import check_state
from tdmodel.hybrid_engine import SPECS

ARCHITECTURES = ("gru", "lstm", "tcn")
DONOR_RATES = (.00031, .00062, .00127, .00265)
TARGET_RATES = (.000373, .000513, .000769, .001093, .001617, .002243)
ABS_TOLERANCE = 1e-8
REL_TOLERANCE = 1e-8
LEGACY_TOLERANCE = 1e-12
VERIFY_FLAGS = {"saved_checkpoint_matches_snapshot", "unchanged_resume_equal", "sibling_order_independent",
                "checkpoint_unmodified", "measurement_snapshot_unchanged", "measurement_gradients_unchanged"}


class Comparison:
    def __init__(self):
        self.count, self.maximum_absolute, self.maximum_scaled = 0, 0., 0.

    def same(self, left, right, where="value"):
        if number(left) and number(right):
            error = abs(left-right)
            allowed = ABS_TOLERANCE+REL_TOLERANCE*abs(right)
            require(error <= allowed, f"Numerical mismatch at {where}: {error} exceeds {allowed}")
            self.count += 1
            self.maximum_absolute = max(self.maximum_absolute, error)
            self.maximum_scaled = max(self.maximum_scaled, error/allowed)
        elif isinstance(left, dict) and isinstance(right, dict):
            require(set(left) == set(right), f"Field mismatch at {where}")
            for key in left:
                self.same(left[key], right[key], where+"/"+str(key))
        elif isinstance(left, list) and isinstance(right, list):
            require(len(left) == len(right), f"Length mismatch at {where}")
            for i, (a, b) in enumerate(zip(left, right)):
                self.same(a, b, where+f"/{i}")
        else:
            require(exact(left, right), f"Value mismatch at {where}")

    def report(self):
        return dict(numeric_values=self.count, maximum_absolute_error=self.maximum_absolute,
                    maximum_fraction_of_tolerance=self.maximum_scaled)


def design(stage):
    require(stage in ("development", "targets"), "Unknown stage")
    dev = stage == "development"
    return [dict(run_id=f"{stage[0]}{i}-{arch}-{schedule}-{rep}", architecture=arch, cell=arch,
                 seed=(153000 if dev else 154000)+10*i+rep, lr=lr, wd=.075, schedule=schedule, steps=1600)
            for i, lr in enumerate(DONOR_RATES if dev else TARGET_RATES)
            for arch in (("gru",) if dev else ARCHITECTURES)
            for schedule in ("flat", "cosine") for rep in range(2)]


def visible(row):
    return {"architecture": row["architecture"], "lr": row["lr"], "schedule": row["schedule"],
            "loss": row["loss"][:5], "state": row["state"][:4]}


def check_config(row):
    cfg, arch = row["config"], row["architecture"]
    spec = SPECS[arch]
    require(cfg["device"] == "cuda" and cfg["precision"] == "float32" and cfg["threads"] == 2
            and type(cfg["seed"]) is int and cfg["seed"] == row["seed"], "Wrong runtime configuration")
    require(cfg["model"] == dict(width=spec["width"], layers=4, heads=4, context_length=64, dropout=.1), "Wrong matched architecture")
    require(cfg["metadata"] == dict(architecture=arch, schedule=row["schedule"]), "Wrong architecture metadata")
    require(cfg["optimizer"] == dict(learning_rate=row["lr"], weight_decay=.075, betas=[.9,.95], clip_norm=1.), "Wrong optimizer")
    require(cfg["training"] == dict(steps=1600, warmup_steps=80, batch_size=8, eval_every=1600,
            eval_batches=4, final_lr_ratio=1. if row["schedule"] == "flat" else .1), "Wrong training schedule")
    require(cfg["data"]["kind"] == "text" and cfg["data"]["name"] == "wikitext-2-raw-v1", "Wrong dataset")


def check_losses_state(row):
    require(isinstance(row["loss"], list) and len(row["loss"]) == 21
            and all(number(v) and v >= 0 for v in row["loss"]), "Invalid 0:1600:80 losses")
    require(isinstance(row["state"], list) and len(row["state"]) == 4, "Expected state at 80/160/240/320")
    for state in row["state"]:
        check_state(state)
    require(isinstance(row["telemetry"], list) and len(row["telemetry"]) == 20, "Wrong telemetry grid")
    for i, entry in enumerate(row["telemetry"], 1):
        require(set(entry) == {"step", "train_loss", "gradient_norm", "weight_norm", "learning_rate"}
                and entry["step"] == i*80 and all(number(v) and v >= 0 for v in entry.values()), "Invalid telemetry")
        factor = 1. if row["schedule"] == "flat" else .1+.9*(1+math.cos(math.pi*(i*80-80)/1520))/2
        require(abs(entry["learning_rate"]-row["lr"]*factor) <= 1e-15, "Wrong LR trajectory")
        if i <= 4:
            require(entry["gradient_norm"] == row["state"][i-1]["grad_preclip_global_norm"], "State/gradient telemetry differs")


def check_profiles(audit, root, repo, plan_sources):
    profiles, checkpoints = [], set()
    directories = [root] + ([root/"second"] if (root/"second").exists() else [])
    for directory in directories:
        environment = read(directory/"env.json")
        require(environment["schema_version"] == 1 and environment["device"] == "cuda"
                and environment["deterministic_algorithms"] is True and environment["cudnn_deterministic"] is True
                and environment["cudnn_benchmark"] is False
                and environment["cublas_workspace_config"] in (":4096:8", ":16:8"), "Invalid deterministic CUDA environment")
        require(all(isinstance(environment[k], str) and environment[k] for k in ("python", "torch", "cuda", "numpy", "gpu")), "Incomplete environment versions")
        check_sources(audit, environment["source_sha256"], repo)
        require(all(plan_sources.get(k) == v for k, v in environment["source_sha256"].items()), "Preflight source differs from plan")
        check_data(audit, environment["data"], repo)
        audit.bound(directory/"env.json")
        created = timestamp(environment["created_utc"])
        for index, arch in enumerate(ARCHITECTURES):
            path = directory/f"profile-{arch}.json"
            item = read(path)
            require(item["schema_version"] == 1 and item["architecture"] == arch and item["checks"] == "passed"
                    and item["absolute_tolerance"] == 0 and set(item["verification"]) == VERIFY_FLAGS
                    and all(v is True for v in item["verification"].values()), "Preflight verification failed")
            check_config(dict(config=item["config"], architecture=arch, seed=150000+index, lr=.001, schedule="cosine"))
            require(type(item["parameters"]) is int and item["parameters"] == SPECS[arch]["parameters"], "Preflight parameter count differs")
            check_state(item["gradient"])
            require([point["step"] for point in item["curve"]] == [0,20,40,80,320]
                    and all(number(p["value"]) and p["value"] >= 0 for p in item["curve"]), "Profile curve grid differs")
            require(item["profile_stop_step"] == 320 and item["checkpoint"]["step"] == 80
                    and item["checkpoint"]["file"] == f"profile-{arch}.pt", "Profile checkpoint differs")
            begin, end = timestamp(item["started_utc"]), timestamp(item["completed_utc"])
            require(created <= begin < end, "Invalid profile timestamps")
            require(all(number(item[k]) and item[k] > 0 for k in ("elapsed_s","prefix_s","suffix_s","state_s","suffix_updates_per_second")), "Invalid profile timing")
            require(math.isclose(item["suffix_updates_per_second"], 240/item["suffix_s"], rel_tol=1e-12), "Wrong measured update rate")
            require(type(item["peak_allocated_cuda_bytes"]) is int and item["peak_allocated_cuda_bytes"] > 0, "Invalid CUDA memory measurement")
            require(exact(item["data"], environment["data"]) and exact(item["source_sha256"], environment["source_sha256"]), "Profile provenance differs")
            expected_core = "causal convolution residual blocks including per-token norms" if arch == "tcn" else "recurrent stack"
            require(item["state_core_definition"] == expected_core, "Core gradient-energy semantics changed")
            cp = directory/item["checkpoint"]["file"]
            audit.bound(cp, item["checkpoint"]["sha256"]); checkpoints.add(cp.resolve()); audit.bound(path)
            profiles.append({"directory": str(directory), "architecture": arch, "gpu": environment["gpu"],
                "visible_devices": environment.get("visible_devices"), "parameters": item["parameters"],
                "completed_utc": item["completed_utc"], "elapsed_s": item["elapsed_s"],
                "prefix_s": item["prefix_s"], "suffix_s": item["suffix_s"], "state_s": item["state_s"],
                "suffix_updates_per_second": item["suffix_updates_per_second"],
                "peak_allocated_cuda_bytes": item["peak_allocated_cuda_bytes"], "checkpoint_sha256": item["checkpoint"]["sha256"]})
    return profiles, checkpoints


def legacy_replay(audit, root, repo, api, saved, legacy):
    published = repo/"reports"/api.OLD
    old = root.parent/api.OLD
    audit.bound(published/"lock.json", api.OLD_LOCK)
    old_lock = read(published/"lock.json")
    require(old_lock["model"] == api.OLD_SHA == saved["legacy_sha256"]
            and saved["legacy_lock_sha256"] == api.OLD_LOCK, "Wrong legacy binding")
    audit.bound(root/"legacy.json", api.OLD_SHA); audit.bound(old/"model.json", api.OLD_SHA)
    old_plan = read(published/"plan.json")
    audit.bound(published/"plan.json", old_lock["plan"])
    for name in ("tdmodel/transition_fit.py", "scripts/transition_recheck.py", "tdmodel/meta_methods.py"):
        require(saved["sources"][name] == old_plan["sources"][name], "Legacy function changed")
    previous = old_plan["targets"]
    require(len(previous) == 96 and len({r["run_id"] for r in previous}) == 96, "Incomplete historical inference fixtures")
    count, maximum = 0, 0.
    for row in previous:
        path = old/"locks"/(row["run_id"]+"-160.json")
        record = read(path); audit.bound(path)
        require(record["run_id"] == row["run_id"] and record["cutoff"] == 160
                and record["model_lock"] == api.OLD_LOCK, "Historical fixture has another model/cutoff")
        payload = {k: v for k, v in record["visible"].items() if k != "cell"}
        require(record["visible"]["cell"] == "gru_large", "Historical fixture is not GRU")
        payload["architecture"] = "gru"
        replayed = api.legacy_predict(legacy, payload)
        require(set(replayed) == {"frozen_20", "pca", "recipe_800"}, "Legacy adapter changed")
        for name, original in (("frozen_20","frozen_20"),("pca","meta_pca_state"),("recipe_800","recipe_mean")):
            left, right = replayed[name], record["forecasts"][original]
            require(len(left) == len(right) == 16 and all(number(v) for v in left+right), "Invalid legacy forecast")
            error = max(abs(a-b) for a,b in zip(left,right))
            require(error <= LEGACY_TOLERANCE, "Historical legacy prediction changed")
            maximum = max(maximum,error); count += 1
    require(number(saved["legacy_replay_max"]) and saved["legacy_replay_max"] <= LEGACY_TOLERANCE, "Original legacy replay failed")
    return {"runs": 96, "vectors": count, "maximum_absolute_error": maximum, "absolute_tolerance": LEGACY_TOLERANCE}


def verify(root, *, repo=None, api=None):
    started = time.monotonic(); root = Path(root).resolve(); repo = REPO if repo is None else Path(repo).resolve()
    if api is None:
        from tdmodel import hybrid_study as api
    audit = Audit(); expected = {s: design(s) for s in ("development","targets")}
    saved, seal = read(root/"plan.json"), read(root/"lock.json")
    preserved = repo/"reports"/root.name
    audit.bound(root/"plan.json", audit.bound(preserved/"plan.json"))
    audit.bound(root/"lock.json", audit.bound(preserved/"lock.json"))
    require(all(exact(saved[s], expected[s]) and exact(api.design(s), expected[s]) for s in expected), "Changed study grid")
    require(type(saved["cutoff"]) is int and saved["cutoff"] == 320
            and exact(saved["prefix_steps"], list(range(0,321,80)))
            and exact(saved["query_steps"], list(range(400,1601,80))), "Wrong prefix/future schedule")
    methods = saved["methods"]
    require(methods == sorted(set(methods)) == api.methods() and {"hybrid_primary","recipe_1600","frozen_20","pca"} <= set(methods), "Wrong method set")
    require(exact(saved["sources"], api.sources()), "Source drift")
    check_sources(audit, saved["sources"], repo)
    prior = [*prior_paths(root.parent), repo/"reports"/api.OLD/"plan.json"]
    fresh = check_freshness(prior, expected["targets"])
    for key in ("prior_plan_profile_rows","prior_unique_lrs","prior_unique_seed_count","new_lrs","new_seeds","rate_collisions","seed_collisions"):
        require(exact(fresh[key], saved["freshness"][key]), "Frozen freshness inventory differs")
    recorded_bindings = saved["freshness"]["source_sha256"]
    require(len(recorded_bindings) == len(fresh["source_sha256"]), "Incomplete prior-source hashes")
    # The freeze may use relative paths while a restored checkout is absolute.
    recorded = {}
    for name, sha in recorded_bindings.items():
        path = Path(name)
        if not path.is_absolute(): path = repo/path
        require(path.resolve() in {Path(p).resolve() for p in prior}, "Unexpected freshness source")
        recorded[path.resolve()] = sha; audit.bound(path,sha)
    require(recorded == {Path(p).resolve(): h for p,h in fresh["source_sha256"].items()}, "Prior-source hash drift")
    plan_sha, lock_sha = audit.bound(root/"plan.json"), audit.bound(root/"lock.json")
    require(set(seal) == {"plan","model","legacy","development","locked_utc"}, "Wrong model lock schema")
    audit.bound(root/"plan.json",seal["plan"]); audit.bound(root/"model.json",seal["model"])
    require(seal["legacy"] == api.OLD_SHA, "Frozen legacy changed")
    created, locked = timestamp(saved["created"]), timestamp(seal["locked_utc"])
    require(created < locked, "Model lock predates plan")
    legacy = read(root/"legacy.json")
    legacy_report = legacy_replay(audit,root,repo,api,saved,legacy)
    profiles, profile_checkpoints = check_profiles(audit,root,repo,saved["sources"])
    ids = {s:{r["run_id"] for r in rows} for s,rows in expected.items()}
    require(ids["development"].isdisjoint(ids["targets"]) and
            {r["seed"] for r in expected["development"]}.isdisjoint({r["seed"] for r in expected["targets"]}), "Donors and targets overlap")
    require(set(seal["development"]) == ids["development"], "Donor coverage differs")
    require(not list((root/"attempts").glob("*.failed.json")), "Failed attempts require explicit review")
    require({p.stem for p in (root/"attempts").glob("*.json")} == ids["development"] | ids["targets"], "Incomplete or extra attempts")
    stages, timing, checkpoints, locks, warmups, stored = {}, {}, set(), set(), {}, {}
    for stage, bindings in expected.items():
        require({p.stem for p in (root/stage).glob("*.json")} == ids[stage], "Incomplete or extra "+stage)
        rows, begins, ends, workers, architectures = {}, [], [], defaultdict(float), defaultdict(float)
        for i,binding in enumerate(bindings):
            rid = binding["run_id"]
            path, attempt_path = root/stage/(rid+".json"),root/"attempts"/(rid+".json")
            row, attempt = read(path),read(attempt_path)
            require(set(attempt) == set(binding) | {"stage","started_utc","worker","config","data","plan_sha256","model_lock"}, "Unexpected attempt schema")
            require(all(k in row and exact(row[k],v) for k,v in binding.items()) and
                    all(k in row and exact(row[k],v) for k,v in attempt.items()), "Attempt/plan/result mismatch")
            require(row["stage"] == stage and row["status"] == "completed" and type(row["worker"]) is int
                    and row["worker"] == i%4 and row["plan_sha256"] == plan_sha, "Status/worker/plan mismatch")
            check_config(row); check_losses_state(row); check_data(audit,row["data"],repo)
            require(type(row["parameters"]) is int and row["parameters"] == SPECS[row["architecture"]]["parameters"], "Parameter count differs")
            begin,end = timestamp(row["started_utc"]),timestamp(row["completed_utc"])
            require(created < begin < end and number(row["elapsed_s"]) and row["elapsed_s"] > 0, "Invalid row timing")
            if stage == "development":
                require(row["architecture"] == "gru" and row["model_lock"] is None and end < locked, "Donor architecture/model/timing differs")
                audit.bound(path,seal["development"][rid])
            else:
                require(row["model_lock"] == lock_sha and begin > locked, "Target started before frozen donor fit")
            require(set(row["checkpoints"]) == {"320","1600"} and set(row["seal"]) == {"sha256","resume_utc"}, "Wrong checkpoint/seal inventory")
            for step,sha in row["checkpoints"].items():
                cp = root/"checkpoints"/f"{rid}-{step}.pt"; audit.bound(cp,sha); checkpoints.add(cp.resolve())
            lp = root/"locks"/f"{rid}-320.json"; audit.bound(lp,row["seal"]["sha256"]); locks.add(lp.resolve())
            receipt = read(lp)
            require(set(receipt) == {"run_id","cutoff","visible","forecasts","model_lock","checkpoint","issued_utc"}, "Wrong forecast receipt fields")
            require(receipt["run_id"] == rid and type(receipt["cutoff"]) is int and receipt["cutoff"] == 320
                    and receipt["model_lock"] == row["model_lock"] and receipt["checkpoint"] == row["checkpoints"]["320"], "Seal binding differs")
            require(exact(receipt["visible"],visible(row)), "Forecast input differs or includes future")
            issued,resumed = timestamp(receipt["issued_utc"]),timestamp(row["seal"]["resume_utc"])
            require(begin < issued < resumed < end, "Seal was not issued before continuation")
            if stage == "development": require(receipt["forecasts"] == {}, "Development unexpectedly has target forecasts")
            else: stored[rid] = receipt
            audit.bound(path);audit.bound(attempt_path)
            rows[rid] = row; begins.append(begin);ends.append(end)
            workers[str(row["worker"])] += row["elapsed_s"];architectures[row["architecture"]] += row["elapsed_s"]
        groups=defaultdict(list)
        for row in rows.values(): groups[row["lr"],row["architecture"],row["seed"]].append(row)
        for group in groups.values():
            require(len(group) == 2 and {r["schedule"] for r in group} == {"flat","cosine"}, "Incomplete schedule pairing")
            require(exact(group[0]["loss"][:2],group[1]["loss"][:2]) and exact(group[0]["state"][:1],group[1]["state"][:1]), "Matched warmup differs")
        stages[stage]=rows;warmups[stage]=len(groups)
        timing[stage]=dict(runs=len(rows),started_utc=min(begins).isoformat(),completed_utc=max(ends).isoformat(),
                          wall_span_s=(max(ends)-min(begins)).total_seconds(),worker_elapsed_s=dict(workers),
                          architecture_elapsed_s=dict(architectures),elapsed_sum_s=sum(workers.values()))
    require({p.resolve() for p in root.rglob("*.pt")} == checkpoints | profile_checkpoints, "Unbound checkpoint files")
    require({p.resolve() for p in (root/"locks").glob("*.json")} == locks, "Unbound forecast/observation seals")
    for profile in profiles:
        deadline=timing["targets" if Path(profile["directory"]).name == "second" else "development"]["started_utc"]
        require(timestamp(profile["completed_utc"]) < timestamp(deadline), "Preflight completed after relevant collection began")
    model=read(root/"model.json")
    donors=[stages["development"][r["run_id"]] for r in expected["development"]]
    refit=api.fit(donors); fit_comparison=Comparison();fit_comparison.same(model,refit,"donor-only refit")
    require(set(model["hybrid"]["training_ids"]) == ids["development"] and len(model["hybrid"]["training_ids"]) == 16, "Model training IDs differ")
    predictions=Comparison();forecasts={}
    for rid,receipt in stored.items():
        actual=api.predict(model,legacy,receipt["visible"])
        require(sorted(receipt["forecasts"]) == sorted(actual) == methods, "Forecast method coverage differs")
        predictions.same(receipt["forecasts"],actual,"prediction/"+rid)
        for method,vector in receipt["forecasts"].items():
            require(isinstance(vector,list) and len(vector) == 16 and all(number(v) and v >= 0 for v in vector), "Invalid forecast vector")
            forecasts[rid,method]=vector
    combined=set()
    for line in (root/"predictions.jsonl").read_text().splitlines():
        require(line.strip(),"Blank prediction row");entry=json.loads(line,object_pairs_hook=pairs)
        require(set(entry) == {"run_id","method","cutoff","prediction"} and type(entry["cutoff"]) is int and entry["cutoff"] == 320,"Bad combined forecast schema")
        key=entry["run_id"],entry["method"]
        require(key in forecasts and key not in combined and exact(entry["prediction"],forecasts[key]),"Changed/duplicate/unknown combined prediction")
        combined.add(key)
    require(combined == set(forecasts),"Incomplete combined predictions");audit.bound(root/"predictions.jsonl")
    return dict(status="passed",root=str(root),development_runs=16,target_runs=72,target_rate_groups=6,
        target_architectures=list(ARCHITECTURES),methods=methods,attempts=88,seals=len(locks),
        bound_collection_checkpoints=len(checkpoints),bound_preflight_checkpoints=len(profile_checkpoints),
        preflight_environments=len(profiles)//3,profiles=profiles,forecast_vectors=len(forecasts),
        refit=fit_comparison.report(),prediction_replay=predictions.report(),legacy_replay=legacy_report,
        tolerances=dict(absolute=ABS_TOLERANCE,relative=REL_TOLERANCE),freshness=fresh,warmup_equal_groups=warmups,
        preserved_plan_sha256=plan_sha,preserved_lock_sha256=lock_sha,model_locked_utc=seal["locked_utc"],
        stages=timing,collection_worker_elapsed_s=sum(v["elapsed_sum_s"] for v in timing.values()),
        preflight_elapsed_s=sum(p["elapsed_s"] for p in profiles),sources=sorted(audit.sources),
        hashed_files=len(audit.hashes),hashed_bytes=sum(p.stat().st_size for p in audit.hashes),audit_seconds=time.monotonic()-started,
        limitations=["Preserved plan/lock copies are checked byte-for-byte; Git history and timestamps are not independently attested.",
            "CUDA replay and measurement nonmutation are verified from receipts; this CPU audit hashes checkpoints without loading tensors.",
            "Preflight environments are recorded, but collection rows omit physical device identity, so per-worker hardware placement is not verified.",
            "Added predictors are refitted only on the 16 GRU donors. Replay uses the bound estimator implementation, not an independent estimator.",
            "Scored tables and the separate GRU-based challenger selection are outside this artifact and prediction audit.",
            "Same feature names preserve formulas; TCN core energy refers to convolution/norm blocks and does not itself establish state transfer.",
            "Worker elapsed time includes logging and checkpoint I/O; four workers do not imply four physical GPUs."])


def write_audit(root,dest,**kwargs):
    dest=Path(dest);path=dest/"audit.json"
    require(not path.exists(),"Audit output already exists; use a fresh destination")
    report=verify(root,**kwargs);dest.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False);stream.write("\n")
    return dict(status="passed",development_runs=16,target_runs=72,output=str(path),sha256=digest(path))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("root",type=Path);parser.add_argument("dest",type=Path)
    args=parser.parse_args(argv)
    try:print(json.dumps(write_audit(args.root,args.dest),sort_keys=True,allow_nan=False))
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError,AssertionError) as error:
        print(json.dumps(dict(status="failed",error=str(error))));return 1
    return 0


if __name__ == "__main__":raise SystemExit(main())
