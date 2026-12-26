"""Exploratory reanalysis after seeing the sealed GRU scores.

Learn seed deviations around development recipe means. Predict each target
from its own saved prefix plus a development-only reference. No peer targets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.transition_results import load, score
from tdmodel import transition_fit as tf
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json

BLOCKS = ("loss", "grad", "adam", "full")


def fields(row, names, n):
    # State fields are nonnegative magnitudes or signed cosines.
    result = list(row["loss"][:n+1])
    for state in row["state"][:n]:
        result += [float(np.sign(state[k])*np.log1p(abs(state[k]))) for k in names]
    return result


def fit(rows):
    """Scale the shift and features by differences within one LR and schedule."""
    base = tf.fit(rows)
    names = base["state_names"]
    rows = sorted(rows, key=lambda x: x["run_id"])
    groups = [[i for i, r in enumerate(rows) if (r["lr"], r["schedule"]) == (m["lr"], m["schedule"])]
              for m in base["means"]]
    y = np.zeros(len(rows))
    for ids, ref in zip(groups, base["means"]):
        # Same time-shift grid as the prospective method. Only the reference changes.
        grid = np.array(sorted(tf.SHIFTS, key=lambda s: (abs(s), s)))
        candidates = np.array([tf._warp(np.asarray(ref["loss"]), s) for s in grid])
        for i in ids:
            y[i] = grid[((candidates - rows[i]["loss"][5:])**2).mean(axis=1).argmin()]
        y[ids] -= y[ids].mean()
    fitted = {}
    for cutoff in tf.CUTOFFS:
        n = cutoff // 40
        x = np.array([fields(r, names, n) for r in rows])
        channels = ["loss"]*(n+1) + [k.split("_")[0] for k in names]*n
        means = []
        for ids, ref in zip(groups, base["means"]):
            avg = x[ids].mean(axis=0)
            means.append(dict(lr=ref["lr"], schedule=ref["schedule"], loss=avg.tolist()))
            x[ids] -= avg
        scales = x.std(axis=0)
        scale = np.where(scales > 1e-10, scales, 1.)
        coefs = {}
        for block in BLOCKS:
            allowed = {"loss", "grad", "adam"} if block == "full" else {"loss", block}
            mask = (scales > 1e-10) & np.array([k in allowed for k in channels])
            z = np.clip(x / scale, -3., 3.) * mask
            # Average squared error plus a unit L2 penalty.
            coef = z.T @ np.linalg.solve(z @ z.T + len(rows)*np.eye(len(rows)), y)
            coefs[block] = coef.tolist()
        fitted[str(cutoff)] = dict(means=means, scale=scale.tolist(), coefs=coefs)
    return dict(development_sha256=base["development_sha256"], means=base["means"],
                state_names=names, centered_training_shifts=y.tolist(), fitted=fitted)


def forecast(model, visible):
    names = model["state_names"]
    tf.validate(visible, names=names)
    lr, schedule = visible["lr"], visible["schedule"]
    rates = [m["lr"] for m in model["means"]]
    tf.require(min(rates) <= lr <= max(rates), "Outside development support")
    n = len(visible["state"])
    spec = model["fitted"][str(n * 40)]
    ref = tf._reference(model["means"], lr, schedule)
    center = tf._reference(spec["means"], lr, schedule)
    z = np.clip((fields(visible, names, n) - center) / spec["scale"], -3., 3.)
    return {block: float(np.clip(z @ coef, -160., 160.)) for block, coef in spec["coefs"].items()}, ref


def run(root, dest):
    lock = read(root/"lock.json")
    inputs = []
    for rid, expected in lock["development"].items():
        path = root/"development"/(rid+".json")
        tf.require(file_sha(path) == expected, "Development row changed")
        item = read(path)
        inputs.append({k: item[k] for k in tf.COMPLETE})
    model = fit(inputs)
    tf.require(model["development_sha256"] == read(root/"model.json")["development_sha256"], "Refit mismatch")
    plan = read(root/"plan.json")
    tf.require(file_sha(root/"plan.json") == lock["plan"], "Plan mismatch")
    estimates, records = {}, []
    # Use only sealed, independently issued prefixes. Read outcomes after prediction.
    for row in plan["targets"]:
        rid = row["run_id"]
        for c in tf.CUTOFFS:
            seal = read(root/"locks"/f"{rid}-{c}.json")
            tf.require(seal["cutoff"] == c and seal["run_id"] == rid, "Wrong seal")
            shifts, ref = forecast(model, seal["visible"])
            tf.require(np.allclose(ref[5:], seal["forecasts"]["recipe_mean"], rtol=0, atol=1e-10), "Reference mismatch")
            for block, s in shifts.items():
                pred = np.maximum(0., tf._warp(ref, s))
                records.append(dict(run_id=rid, cutoff=c, block=block, shift=s, prediction=pred.tolist()))
                estimates[rid, c, block] = pred
    rows, rates, supplied, _ = load(root)
    truth = np.array([r["loss"][5:] for r in rows])
    scores = {}
    for c in tf.CUTOFFS:
        scores[str(c)] = {}
        baseline = np.array([supplied[r["run_id"], c, "recipe_mean"] for r in rows])
        for block in BLOCKS:
            pred = np.array([estimates[r["run_id"], c, block] for r in rows])
            delta = np.abs(baseline - truth) - np.abs(pred - truth)
            per_rate = [float(delta[[r["lr"] == rate for r in rows]].mean()) for rate in rates]
            scores[str(c)][block] = dict(score(pred, truth, rows), per_rate_mae_gain=per_rate)
    dest.mkdir(exist_ok=True, parents=True)
    write_json(dest/"centered.json", dict(status="Post-hoc exploratory replay on already inspected targets",
              source_sha256=file_sha(Path(__file__)), original_lock=file_sha(root/"lock.json"),
              scores=scores, rates=rates, predictor=model))
    with (dest/"centered-predictions.jsonl").open("x") as f:
        for record in records:
            print(json.dumps(record, allow_nan=False), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
