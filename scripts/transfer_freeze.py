"""Reproduce and pin the previously selected mixture before any target training."""
import math
from pathlib import Path
import sys

from scripts.simulate_prefix import REPORT, simulate
from scripts.transfer_data import SOURCES, audit_dataset
from scripts.transfer_qwen import (ARMS, DEFAULT, ORDERS, PANELS, RATES, REV, SCHEDULES, propose, recipe)
from tdmodel.horizon_metrics import read, check
from tdmodel.horizon_collect import now
from tdmodel.simulation_forecast import pins
from tdmodel.trajectory_collect import file_sha, write_json
from tdmodel.transfer_metrics import WEIGHTS
from tdmodel.transfer_engine import SPECS


def reproduce():
    inputs = read(REPORT/"issued.json")["inputs"]
    prior = read(REPORT/"recalibration.json")["results"]["other_architecture"]["predictions"]["blend_half"]
    actual = read(REPORT/"replay-data.json")["runs"]
    residuals = {s:[] for s in SCHEDULES}
    check(len(inputs)==24 and inputs.keys()==actual.keys()==prior.keys(), "Historical support")
    error = 0.
    for rid, x in inputs.items():
        y = simulate(x)["trajectory_nll"]["blend_half"]
        check(len(y)==len(prior[rid])==16, "Historical horizon")
        error = max(error,max(abs(a-b) for a,b in zip(y,prior[rid])))
        residuals[x["schedule"]].append(abs(y[-1]-actual[rid]["loss"][-1]))
    check(error<1e-12 and all(len(r)==12 for r in residuals.values()), "Historical replay mismatch")
    radius = {s:sorted(r)[math.ceil(.9*(len(r)+1))-1] for s,r in residuals.items()}
    return dict(reproduced_points=384, max_diff=error, radius=radius,
                interpretation="Max prior endpoint error by schedule. Heuristic under shift, no coverage guarantee.")


def freeze(root):
    sources = list(pins()) + ["scripts/"+s+".py" for s in (
        "transfer_freeze","transfer_preflight","transfer_data","transfer_qwen","simulate_prefix","simulation_clock")]
    sources += ["tdmodel/"+s+".py" for s in ("transfer_engine","branching","horizon_collect",
               "trajectory_collect","architecture_collect","transfer_metrics")]
    history = [str(REPORT/(s+".json")) for s in ("issued","recalibration","replay-data","gain","clock","plan")]
    check(read(root/"weights.json")["revision"]==REV,"Wrong offline ranker")
    write_json(root/"freeze.json",dict(created=now(),replay=reproduce(),historical_commit="c022cf76aef2a9f9aa368a8d743aeb9fb55fb633",
        sources={p:file_sha(p) for p in sources}, history={p:file_sha(p) for p in history},
        corpora={s:audit_dataset(s) for s in SOURCES}, architectures=SPECS, panels=PANELS,
        default=DEFAULT, menu_rates=RATES, schedules=SCHEDULES, orders=ORDERS, arms=ARMS, seeds=[171000+i for i in range(4)],
        weights=WEIGHTS, llm_sha256=file_sha(root/"weights.json"), model=REV,
        protocol=[
            "Pilot. Each panel crosses two schedules with three peak rates: default, local Qwen proposal, seeded nonduplicate draw.",
            "Predict all 16 remaining validation losses using only five losses through 20%, LR, schedule, horizon.",
            "Primary accuracy: equal-panel mean absolute endpoint and future-curve error for 0.5 adaptive + 0.5 speed_area.",
            "Radius = historical schedule maximum + half absolute component disagreement at endpoint.",
            "Live: lowest hybrid endpoint then lowest remaining endpoint minus radius. Ties by ID. Audit all rejects after live.",
            "Compare k=1,2,3 endpoint ranking by each numeric method and current loss, plus retain if lower <= best upper.",
            "Average Qwen forecasts over two orderings. Retain one or two, with/without hybrid hints on full or live pool.",
            "Also compare training the cosine default plus one as-proposed suggestion vs the default plus one seeded draw.",
            "Select best completed validation loss. Primary score per panel = .6 regret / mean random-one regret + "
            ".3 allocated GPU seconds / full GPU seconds + .1 warm LLM tokens / qwen_all tokens. Average over panels.",
            "Allocate two GPUs times synchronized round wall by elapsed worker run shares within round. "
            "Replay uses matching prefix/suffix costs. Include warm inference and shared Qwen proposal for pooled policies. "
            "Report cold load and setup separately. Training tokens count 512 targets/update. No API pricing.",
            "Any failed run halts scoring. Do not drop it. One seed per panel and partial factorial limit attribution."]))


def make_plan(root):
    lock = read(root/"freeze.json")
    check(lock["sources"]=={p:file_sha(p) for p in lock["sources"]},"Source drift")
    check(lock["llm_sha256"]==file_sha(root/"weights.json"),"Weights changed")
    rows, proposals, profiles = {}, {}, {}
    for i in range(2):
        for arch in SPECS:
            path=root/"preflight"/str(i)/(arch+".json")
            p=read(path)
            check(p["status"]=="passed" and p["atol"]==0 and p["gpu"]==str(i) and
                  p["engine"]==file_sha("tdmodel/transfer_engine.py") and p["parameters"]==SPECS[arch]["parameters"],
                  "Invalid preflight")
            profiles[str(path.relative_to(root))]=file_sha(path)
    for i,(panel,(arch,data,h)) in enumerate(PANELS.items()):
        path=root/"proposal"/(panel+".json")
        rec=read(path)
        check(rec["query"]==propose(panel) and rec["revision"]==REV and
              rec["code"]==file_sha("scripts/transfer_qwen.py"),"Proposal mismatch")
        chosen,control=recipe(panel,rec["response"])
        proposals[panel]=dict(sha256=file_sha(path),chosen=chosen,control=control)
        for j,rate in enumerate([DEFAULT,chosen["lr"],control["lr"]]):
            for k,s in enumerate(SCHEDULES):
                rid=panel+str(2*j+k+1)
                rows[rid]=dict(architecture=arch,cell=arch,dataset=data,steps=h,seed=lock["seeds"][i],
                               lr=rate,wd=.075,schedule=s,run_id=rid)
    return dict(rows=rows,proposals=proposals,profiles=profiles,freeze=file_sha(root/"freeze.json"),
                collector=file_sha("scripts/transfer_collect.py"))


if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2:] == ["freeze"]:
        freeze(root)
    elif sys.argv[2:] == ["plan"]:
        write_json(root/"plan.json",make_plan(root))
    else:
        raise ValueError("Expected freeze or plan")
