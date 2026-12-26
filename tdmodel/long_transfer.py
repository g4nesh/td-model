"""Second prospective panel, with frozen predictors and explicit 800-step adaptations."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from . import horizon_collect as pilot
from .forecast_run import INPUT, predict
from .horizon_metrics import evaluate, read
from .trajectory_collect import file_sha, load_data, observation_steps, write_json

MODEL = "281f470425f73938961762ad19277d2a7f736e9102997ae0f8ef8042da5196bb"
PARENT_LOCK = "9dbab6696ab50c001ce5b1ce162a3f9e5df7f25f892282ab0c489b2d5d5b1dd5"


def plan():
    rates = [a*(b/a)**p for a,b in zip(pilot.RATES,pilot.RATES[1:]) for p in (1/3, 2/3)]
    return [dict(run_id=f"long{i:02d}-{schedule}-{rep}", recipe=f"long{i:02d}", cohort=f"1200-{schedule}",
                 steps=1200, schedule=schedule, seed=831000+i*2+rep, lr=lr, wd=.075)
            for i, lr in enumerate(rates) for schedule in ("flat", "cosine") for rep in (0, 1)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources():
    names = ("branching", "trajectory_collect", "horizon_collect", "long_transfer", "trajectory_gaps",
             "horizon_anchor", "horizon_state", "horizon_laws", "horizon_metrics", "forecast_run", "seed_transfer")
    return {name: file_sha(Path(__file__).with_name(name+".py")) for name in names}


def collect(root, stage, shard, data_dir):
    rows = read(root/"plan.json")
    require(rows == plan() and shard in (0,1) and stage in ("prefix","outcomes"), "Invalid collection")
    data, meta = load_data(data_dir)
    lock = None
    if stage == "outcomes":
        lock, hashes = pilot.check_lock(root)
        require(read(root/"forecasts/manifest.json")["source_sha256"] == sources(), "Source mismatch")
    else:
        require(not (root/"forecasts").exists(), "Prefix collection closed")
    folder = root/stage
    folder.mkdir(exist_ok=True)
    for row in rows[shard::2]:
        rid = row["run_id"]
        start = time.perf_counter()
        receipt = {**row, "stage":stage, "shard":shard, "started_utc":pilot.now(), "data":meta,
                   "config":pilot.config(row), "plan_sha256":file_sha(root/"plan.json"), "forecast_lock":lock,
                   "source_sha256":{k:file_sha(Path(__file__).with_name(k+".py"))
                                    for k in ("branching", "trajectory_collect", "horizon_collect", "long_transfer")}}
        write_json(folder/(rid+".attempt.json"), receipt)
        try:
            if stage == "prefix":
                info = pilot.save_inputs(row, data, folder)
            else:
                path = root/"prefix"/(rid+".json")
                require(file_sha(path) == hashes[rid], "Prefix changed")
                visible = read(path)
                info = {k:visible[k] for k in (*row, "prefix", "state", "prefix_steps", "cutoff_sha256", "state_seconds")}
                info = pilot.finish(row, info, data, root/"prefix")
            record = {**receipt, **info, "status":"completed", "completed_utc":pilot.now(),
                      "elapsed_s":time.perf_counter()-start}
            write_json(folder/(rid+".json"), record)
            print(rid, record["completed_utc"], record["elapsed_s"], flush=True)
        except BaseException as error:
            write_json(folder/(rid+".failed.json"), {**receipt,"error":str(error),"elapsed_s":time.perf_counter()-start})
            raise


def extend(model, visible, adaptations):
    from .seed_transfer import corrections
    curves = predict(model, visible)["trajectories"]
    schedule = visible["schedule"]
    curves["routed"] = curves["blend" if schedule == "cosine" else "anchor_600"]
    for key in ("blend", "anchor_600"):
        curves[key+"_debiased"] = (np.array(curves[key])-adaptations["bias"][schedule][key]).tolist()
    for name, residual in corrections(adaptations["pairs"], visible).items():
        curves[name] = (np.array(curves["anchor_600_debiased"])+residual).tolist()
    return curves


def issue(root, model_path):
    from .seed_transfer import fit
    started = time.perf_counter()
    require(not (root/"outcomes").exists() and not list((root/"prefix").glob("*.final.pt")), "Already resumed")
    require(read(root/"plan.json") == plan() and file_sha(model_path) == MODEL, "Wrong panel or frozen model")
    parent = root.parent
    require(pilot.check_lock(parent)[0] == PARENT_LOCK, "Wrong parent")
    metrics = read(parent/"metrics.json")
    hashes = metrics["provenance"]["outcome_sha256_by_run"]
    rows, donor = [], {}
    for r in sorted(pilot.plans()["plan"],key=lambda r:r["run_id"]):
        if r["steps"] == 800 and r["schedule"] in ("flat","cosine"):
            rid = r["run_id"]
            p = parent/"outcomes"/(rid+".json")
            require(file_sha(p) == hashes[rid], "Changed donor")
            donor[rid] = hashes[rid]
            rows.append(read(p))
    bias = {s:{m:metrics["methods"][m]["by_cohort"]["800-"+s]["per_query_bias"] for m in ("blend","anchor_600")}
            for s in ("flat","cosine")}
    adaptations = {"bias":bias, "pairs":fit(rows)}
    model = read(model_path)
    folder = root/"forecasts"
    folder.mkdir()
    write_json(folder/"parameters.json",adaptations)
    methods, starts, prefix = None, {}, {}
    with (folder/"predictions.jsonl").open("x") as stream:
        for item in plan():
            rid = item["run_id"]
            p = root/"prefix"/(rid+".json")
            r = read(p)
            require(all(r[k]==v for k,v in item.items()) and r["status"]=="completed" and "future" not in r
                    and r["prefix_steps"]==observation_steps(1200)[0] and len(r["state"])==60, "Invalid cutoff")
            pair = r["prefix"], r["state"]
            require(starts.setdefault(r["seed"],pair)==pair, "Warmups differ")
            prefix[rid] = file_sha(p)
            curves = extend(model,{k:r[k] for k in INPUT | {"state"}},adaptations)
            if methods is None:
                methods = sorted(curves)
            require(sorted(curves)==methods and len(methods)==34, "Incomplete forecasts")
            for name in methods:
                require(len(curves[name])==19, "Wrong horizon")
                stream.write(json.dumps(dict(run_id=rid,method=name,prediction=curves[name]),allow_nan=False)+"\n")
    write_json(folder/"manifest.json", {
        "primary":["blend","anchor"], "secondary":["blend","anchor_600"], "methods":methods,
        "plan_sha256":file_sha(root/"plan.json"), "prefix_sha256":prefix, "source_sha256":sources(),
        "model_sha256":MODEL, "parent_lock":PARENT_LOCK, "donor_sha256":donor,
        "parent_metrics_sha256":file_sha(parent/"metrics.json"),"wall_seconds":time.perf_counter()-started})
    lock = {k:file_sha(folder/k) for k in ("manifest.json","parameters.json","predictions.jsonl")}
    write_json(folder/"lock.json",{**lock,"locked_utc":pilot.now()})
    print("Locked",len(methods),len(prefix),file_sha(folder/"lock.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",choices=("init","prefix","issue","outcomes","score"))
    parser.add_argument("--shard",type=int,choices=(0,1))
    parser.add_argument("--data",type=Path,default=Path("data/gpu-poc-text-20261120"))
    args = parser.parse_args()
    if args.stage=="init":
        args.root.mkdir()
        write_json(args.root/"plan.json",plan())
    elif args.stage=="issue":
        issue(args.root,args.root.parent/"predictor.json")
    elif args.stage=="score":
        pilot.check_lock(args.root)
        write_json(args.root/"metrics.json",evaluate(args.root))
    else:
        collect(args.root,args.stage,args.shard,args.data)
