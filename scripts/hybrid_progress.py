"""Blind offline replay of effective learning rate and progress, after the main design was locked.

Forecast reads only the donor means and the sealed 20% prefixes. It does not read
the forecast vectors from the other methods or the target trajectories. Report
recomputes this file and requires a completed main audit and selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tdmodel.horizon_metrics import check, read
from tdmodel.hybrid_study import DONORS, design
from scripts.hybrid_results import load_contract, read_targets, summarize, in_scope, compare, SCOPES


def project(means, lr, schedule, prefix):
    """Score a grid of GRU trajectories against one prefix in units of 80 updates."""
    check(schedule in ("cosine", "flat") and DONORS[0] <= lr <= DONORS[-1], "Invalid recipe")
    y = np.asarray(prefix, dtype=float)
    check(y.shape == (5,) and np.isfinite(y).all() and min(y) >= 0, "Need exactly the first five losses")
    rows = sorted((r for r in means if r["schedule"] == schedule), key=lambda r:r["lr"])
    check(tuple(r["lr"] for r in rows) == DONORS, "Incomplete source grid")
    curves = np.asarray([r["loss"] for r in rows], dtype=float)
    check(curves.shape == (4,21) and np.isfinite(curves).all(), "Bad donor data")
    # All candidates are evaluated at once. Include the nominal recipe exactly.
    rates = np.unique(np.r_[np.linspace(np.log(DONORS[0]), np.log(DONORS[-1]), 65), np.log(lr)])
    base = np.column_stack([np.interp(rates, np.log(DONORS), col) for col in curves.T])
    # A delay advances gradually to its full value at the cutoff, then disappears
    # by the end. Positive shift = faster start. No extrapolation past donor end.
    shifts = np.arange(-16, 17) / 8.
    t = np.arange(21.)
    clock = t + shifts[:,None] * np.minimum(t/4., (20.-t)/16.)
    surface = np.array([np.interp(clock, t, curve) for curve in base])
    # Ignore the onset and initialization. Penalize large departures from the
    # declared rate or step count. NLL units, shared for all target families.
    err = surface[:,:,2:5] - y[2:]
    objective = (err**2 @ np.array([.15,.30,.55])
                 + (.05*(rates[:,None]-np.log(lr)))**2 + (.035*shifts)**2)
    def best(mask):
        i,j = np.unravel_index(np.where(mask, objective, np.inf).argmin(), objective.shape)
        ref = surface[i,j]
        return ref[5:], y[4]-ref[4], dict(lr=float(np.exp(rates[i])), shift_steps=float(80*shifts[j]))
    pace, gap, a = best(shifts[None,:] == 0)
    time, dt, b = best(rates[:,None] == np.log(lr))
    joint, dj, c = best(True)
    weight = 4./t[5:]
    out = dict(effective_rate=pace, effective_rate_decay=pace+gap*weight,
               effective_rate_offset=pace+gap, clock_decay=time+dt*weight,
               joint_decay=joint+dj*weight, joint_offset=joint+dj)
    return {name:np.maximum(0., value).tolist() for name,value in out.items()}, dict(rate=a, clock=b, joint=c)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forecast(root):
    lock = read(root/"lock.json")
    check(lock["model"] == sha(root/"model.json") and lock["plan"] == sha(root/"plan.json"), "Changed bindings")
    model = read(root/"model.json")
    check(read(root/"plan.json")["targets"] == design("targets"), "Unexpected target panel")
    results = {}
    for r in design("targets"):
        rid = r["run_id"]
        path = root/"locks"/(rid+"-320.json")
        seal = read(path)
        check(seal["run_id"] == rid and seal["cutoff"] == 320 and seal["model_lock"] == sha(root/"lock.json"),
              "Changed prefix binding")
        visible = seal["visible"]
        check(all(visible[k]==r[k] for k in ("architecture","schedule","lr")), "Wrong prefix")
        curves, alignment = project(model["means"], r["lr"], r["schedule"], visible["loss"])
        results[rid] = dict(seal_sha256=sha(path), forecast=curves, alignment=alignment)
    return dict(methods=sorted(curves), predictions=results, lock_sha256=sha(root/"lock.json"),
                source_sha256=sha(Path(__file__)), status="exploratory offline prefix replay")


def run(root, dest, report=None):
    pred = forecast(root)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/"progress-predictions.json"
    if report is None:
        with path.open("x") as out:
            json.dump(pred,out,sort_keys=True,allow_nan=False)
        return dict(sha256=sha(path), runs=len(pred["predictions"]), methods=pred["methods"])
    check(read(path)==pred, "Progress replay drifted")
    check(read(report/"audit.json")["status"]=="passed" and (report/"selection.json").is_file(), "Main audit required")
    _, targets, supplied, _ = load_contract(root)
    rows, _ = read_targets(root,targets)
    for rid, item in pred["predictions"].items():
        supplied.update({(rid,k):np.asarray(v) for k,v in item["forecast"].items()})
    metrics = {scope:summarize([r for r in rows if in_scope(r,scope)],supplied,pred["methods"]) for scope in SCOPES}
    results = dict(status=pred["status"], prediction_sha256=sha(path), methods_by_scope=metrics,
                   paired_vs_decay={m:compare(rows,supplied,m,"reference_decay",("unseen",)) for m in pred["methods"]})
    with (dest/"progress.json").open("x") as out:
        json.dump(results,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")
    return {m:metrics["unseen"][m]["all"]["trajectory_mae"] for m in pred["methods"]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--report",type=Path,help="Omit to generate blind forecasts. Supply after the main study to score.")
    print(run(**vars(parser.parse_args())))
