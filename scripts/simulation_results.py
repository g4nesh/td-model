"""Offline, complete-grid audit. Only this stage needs the new final losses.

    python -m scripts.simulation_results runs/sim-transfer-2026-12-27 reports/sim-transfer-2026-12-27

Compare the delivered pod-files.sha256 with its source digest independently.
This verifier does not unpickle checkpoints or require live GPU access.
"""
import argparse
from datetime import datetime
import math
from pathlib import Path

import numpy as np

from scripts import simulation_clock as clock, simulation_local as local
from tdmodel import simulation_collect as collect, simulation_forecast as fc
from tdmodel.horizon_metrics import check, read
from tdmodel.simulation_metrics import evaluate
from tdmodel.trajectory_collect import file_sha, write_json, TEXT_SHA256

GATE = "0f7785de6472a2e0ae21a31e3f88a51759a36cbca982ffe3a65569925c347fc9"
CLOCK = "9c0c70195256f84174d243c8e9e4de05aa09e6235fae3006c5fee979396d314b"


def stamp(t):
    value = datetime.fromisoformat(t)
    check(value.utcoffset() is not None,"Missing timezone")
    return value


def verify_files(root, report):
    entries = {}
    for line in (report/"pod-files.sha256").read_text().splitlines():
        digest, path = line.split("  ",1)
        path = Path(path)
        check(path.is_relative_to(root) and ".." not in path.parts and path not in entries
              and path.is_file() and not path.is_symlink(), "Unexpected path in pod manifest")
        check(file_sha(path)==digest,f"File mismatch {path.name}")
        entries[path]=digest
    local_only = {"gain.json","clock.json","qwen.json"}
    expected = {p for p in root.rglob("*") if p.is_file() and str(p.relative_to(root)) not in local_only}
    check(expected==set(entries),"Missing or extra pod files")
    for name in (*local_only,"plan.json","gate.json","issued.json","weights.json"):
        check(file_sha(root/name)==file_sha(report/name),"Report copy drift")
    return entries


def check_receipts(root):
    check(file_sha(root/"gate.json")==GATE and file_sha(root/"clock.json")==CLOCK, "Changed commitment")
    gate = read(root/"gate.json")
    check(gate["plan"]==fc.PLAN and gate["forecasts"]==file_sha(root/"issued.json")
          and gate["frontier"]==file_sha(root/"qwen.json"),"Changed forecasts or Qwen results")
    gain = read(root/"gain.json")
    gain.pop("created")
    check(gain==fc.fit_history(root),"Cannot exactly reproduce gain fit")
    issued = local.locked(root)
    check(gate["prefix"]==issued["prefix"], "Gate differs from prefix set")
    qwen = read(root/"qwen.json")
    check(qwen == local.summarize(root,issued),"Qwen response aggregation drift")
    additional = read(root/"clock.json")
    additional.pop("created")
    check(additional == clock.generate(root),"Exploratory forecast replay drift")
    for name, digest in read(root/"plan.json")["profiles"].items():
        path = root/name
        check(file_sha(path)==digest and read(path)["checkpoint_sha256"]==file_sha(path.with_suffix(".pt")),
              "Changed preflight record")
    return issued,qwen,additional


def check_curve(item, row, stage, worker):
    h = row["steps"]
    ticks = 4 if stage=="prefix" else 20
    check(item["status"]=="completed" and item["row"]==row and item["stage"]==stage
          and item["plan"]==fc.PLAN and item["gate"]==(fc.PLAN if stage=="prefix" else GATE)
          and item["gpu"]==str(worker%2) and item["worker"]==worker,"Wrong trial or stage")
    check(item["config"]==collect.se.config(row)
          and item["parameters"]==collect.se.SPECS[row["architecture"]]["parameters"],"Recipe drift")
    check({k:v["sha256"] for k,v in item["data"].items()}==TEXT_SHA256,"Wrong corpus")
    check(len(item["loss"])==ticks+1 and all(math.isfinite(v) and v>=0 for v in item["loss"]),
          "Invalid loss grid")
    check(len(item["state"])==(4 if stage=="prefix" else 0) and
          [v["step"] for v in item["telemetry"]]==[i*h//20 for i in range(1,ticks+1)],"Wrong observations")
    for v in item["telemetry"]:
        fraction = v["step"]/h
        factor = 1. if row["schedule"]=="flat" else .55+.45*math.cos(math.pi*(fraction-.05)/.95)
        check(math.isclose(v["learning_rate"],row["lr"]*factor,abs_tol=1e-14), "Schedule mismatch")
    check(stamp(item["completed_utc"])>stamp(item["started_utc"]) and item["elapsed_s"]>0, "Broken clock")


def warmups(root):
    pairs = {}
    for row in collect.design():
        key = (row["panel"],row["lr"])
        pairs.setdefault(key,{})[row["schedule"]] = read(root/"prefix"/(row["run_id"]+".json"))
    for pair in pairs.values():
        a,b = pair["flat"],pair["cosine"]
        check(a["row"]["seed"]==b["row"]["seed"] and a["loss"][:2]==b["loss"][:2]
              and a["telemetry"][0]==b["telemetry"][0] and a["state"][0]==b["state"][0],
              "Different measured warmup")
    return len(pairs)


def outcomes(root, entries):
    runs, start, end, seconds = {}, {}, {}, {}
    for stage in ("prefix","final"):
        check((root/"logs"/f"{stage}.status.log").read_text().strip()=="0","Stage failed")
        start[stage], end[stage], seconds[stage] = [], [], []
    check(len(list((root/"attempts").glob("*.json")))==48 and
          all(len(list((root/stage).glob("*.json")))==24 for stage in ("prefix","final")) and
          len(list(root.rglob("*.pt")))==52,"Unexpected attempts or checkpoints")
    for worker in range(collect.WORKERS):
        for row in collect.work(worker):
            rid = row["run_id"]
            pair = {}
            for stage in ("prefix","final"):
                item = pair[stage] = read(root/stage/(rid+".json"))
                check_curve(item,row,stage,worker)
                attempt = read(root/"attempts"/f"{stage}-{rid}.json")
                check(set(attempt)=={"row","stage","started_utc","worker","config","data","gate","plan","gpu"}
                      and all(item[k]==v for k,v in attempt.items()),"Changed attempt")
                check(entries[root/"checkpoints"/f"{rid}-{stage}.pt"]==item["checkpoint"],"Wrong checkpoint")
                start[stage].append(stamp(item["started_utc"]))
                end[stage].append(stamp(item["completed_utc"]))
                seconds[stage].append(item["elapsed_s"])
            prefix,final = pair["prefix"],pair["final"]
            check(prefix["loss"]==final["loss"][:5] and prefix["telemetry"]==final["telemetry"][:4],
                  "Different continuation")
            runs[rid]=dict(row,loss=final["loss"])
    qtimes = [stamp(read(p)["created"]) for p in (root/"qwen").glob("*.json")]
    post = read(root/"weights-after.json")
    check(post["status"]=="verified" and post["before"]==file_sha(root/"weights.json")
          and post["source"]==local.REV and post["checked_files"]==16
          and stamp(post["verified"])>max(qtimes),"Second weight check failed")
    gate = stamp(read(root/"gate.json")["locked"])
    issued = stamp(read(root/"issued.json")["created"])
    check(len(qtimes)==32 and max(end["prefix"])<issued<min(qtimes)<=max(qtimes)<gate<min(start["final"]),
          "Broken forecast chronology")
    timing = {s:dict(start=min(start[s]).isoformat(),end=max(end[s]).isoformat(),
                     worker_elapsed_sum_s=sum(seconds[s]),wall_span_s=(max(end[s])-min(start[s])).total_seconds())
              for s in start}
    timing.update(total_updates=sum(r["steps"] for r in runs.values()),bytes_per_update=512,
                  qwen_max_order_elapsed_s=max(read(p)["order_elapsed_s"] for p in (root/"qwen").glob("*.json")),
                  first_prefix_to_last_final_s=(max(end["final"])-min(start["prefix"])).total_seconds(),
                  note="Two GPUs with concurrent workers. Summed worker time is not GPU time. Wall spans include measurement and checkpoint overhead.")
    return runs, timing


def compare(truth, predictions, shortlists):
    # Every method has the same two-run support for this secondary comparison.
    common = shortlists["screen"]
    ids = {rid for selected in common.values() for rid in selected}
    restricted = {m:{rid:p[rid] for rid in ids} for m,p in predictions.items()}
    policies = {m:fc.rank(common,p) for m,p in restricted.items()}
    shared = evaluate(common,{rid:truth[rid] for rid in ids},restricted,policies)
    return {m:v["aggregate"]["macro_complete_support"] for m,v in shared["methods"].items()}


def staged_control(panels, runs, forecasts):
    """Exploratory step-matched replay. First select 3/6, then 1/3 at 60%."""
    results = {}
    for panel,ids in panels.items():
        check(len(ids)==6 and len({runs[r]["steps"] for r in ids})==1, "Unequal panel")
        h = runs[ids[0]]["steps"]
        chosen = fc.rank({panel:ids},forecasts,3)[panel]
        winner = min(chosen,key=lambda r:(runs[r]["loss"][12],r))
        cost = 6*(h//5)+3*(2*h//5)+2*h//5
        check(cost==6*(h//5)+2*(4*h//5),"Unmatched training step budget")
        loss = runs[winner]["loss"][-1]
        best = min(runs[r]["loss"][-1] for r in ids)
        results[panel] = dict(at_20=chosen,at_60=winner,regret=loss-best,hit=int(loss==best),updates=cost)
    return dict(per_panel=results,mean_regret=float(np.mean([r["regret"] for r in results.values()])),
                winners=sum(r["hit"] for r in results.values()),updates=sum(r["updates"] for r in results.values()))


def score(issued, qwen, extra, runs):
    panels = issued["panels"]
    truth = {rid:r["loss"][5:] for rid,r in runs.items()}
    preds = {**issued["forecasts"],**extra["forecasts"],**qwen["predictions"]}
    lists = {**issued["shortlists"],**extra["shortlists"]}
    def order(name, curves):
        return fc.rank(lists["screen"] if name.startswith("qwen_short") else panels,curves)
    for name, curves in qwen["predictions"].items():
        lists[name] = order(name,curves)
    metrics = evaluate(panels,truth,preds,lists)
    metrics["same_eight"] = compare(truth,preds,lists)
    metrics["staged_replay"] = {m:staged_control(panels,runs,preds[m])
        for m in ("persistence","adaptive","gain_ridge","speed_sqrt","qwen_raw","qwen_assisted")}
    sensitivity = {}
    for name, samples in qwen["draws"].items():
        sensitivity[name] = {}
        for seed,sample in zip(qwen["orders"],samples,strict=True):
            part = evaluate(panels,truth,{name:sample},{name:order(name,sample)})
            sensitivity[name][str(seed)] = dict(metrics=part["methods"][name]["aggregate"]["macro_observed_panels"],
                                                policy=part["policies"][name]["macro"])
    metrics["qwen_order_sensitivity"] = sensitivity
    metrics["qwen_tokens"] = qwen["usage"]
    details = issued["adaptive_details"]
    metrics["adaptive_saturated"] = sum(abs(x["shift_eighths"])==x["limit_eighths"] for x in details.values())
    metrics["screen_equals_current_set"] = sum(set(lists["screen"][p])==set(lists["persistence"][p]) for p in panels)
    metrics["groups"] = {}
    for key in ("schedule","architecture","steps"):
        groups = {}
        for value in sorted({row[key] for row in runs.values()}):
            ids = [rid for rid,row in runs.items() if row[key]==value]
            gains = np.array([runs[r]["loss"][4]-truth[r][-1] for r in ids])
            forecasts = {}
            for name, curves in preds.items():
                if not all(r in curves for r in ids):
                    continue
                errors = np.array([np.subtract(curves[r],truth[r]) for r in ids])
                forecasts[name] = dict(trajectory_mae=float(np.abs(errors).mean()),
                    endpoint_bias=float(errors[:,-1].mean()),endpoint_mae=float(np.abs(errors[:,-1]).mean()),
                    late_mae=float(np.abs(errors[:,-5:]).mean()), predicted_gain=float(gains.mean()-errors[:,-1].mean()))
            groups[str(value)] = dict(count=len(ids),actual_gain=float(gains.mean()),methods=forecasts)
        metrics["groups"][key] = groups
    metrics["interpretation"] = ("All suffixes were trained. The screen and the Qwen rerankers cover the same eight. "
        "Winner retention measures the pair. Only top-one regret can separate the two Qwen rerankers on a fixed pair. "
        "Current-schedule restrictions and speed models are exploratory. Orders are not independent replications.")
    return metrics,dict(panels=panels,runs=runs,predictions=preds,shortlists=lists)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("report",type=Path)
    a = parser.parse_args()
    entries = verify_files(a.root,a.report)
    issued,qwen,extra = check_receipts(a.root)
    runs,timing = outcomes(a.root,entries)
    metrics,replay = score(issued,qwen,extra,runs)
    audit = dict(status="passed",created=collect.now(),pod_files=len(entries),
                 pod_bytes=sum(p.stat().st_size for p in entries),checkpoints=52,
                 matched_warmups=warmups(a.root),weights_reverified=True,
                 gate_sha256=GATE,clock_sha256=CLOCK,manifest_sha256=file_sha(a.report/"pod-files.sha256"),
                 evaluator_sha256=file_sha(__file__),timing=timing,targets=len(runs),failed_attempts=0,
                 preflights=[{k:read(p)[k] for k in ("device","python","torch","cuda","gpu","parameters","elapsed_s")}
                             for p in sorted(a.root.glob("profile*/*.json"))],
                 scope="File and receipt verification, historical re-fit, exact forecast replay and parsing of saved Qwen answers. No independent timestamp attestation or rerun of LLM generation.")
    for name,data in (("audit",audit),("metrics",metrics),("replay-data",replay)):
        write_json(a.report/(name+".json"),data)
    print(audit["timing"])


if __name__=="__main__":
    main()
