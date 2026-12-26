"""Recheck centered loss forecasts on an earlier, already inspected set of GRUs."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.transition_results import load, score
from tdmodel import transition_fit as tf
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json


def loss_only(model, lr, schedule, prefix):
    """Project the stored coefficients to the non-masked validation columns."""
    rates = [m["lr"] for m in model["means"]]
    tf.require(min(rates) <= lr <= max(rates), "Outside development support")
    tf.require(schedule in ("flat", "cosine"), "Wrong schedule")
    tf.require(all(tf.number(x) and x >= 0 for x in prefix), "Bad loss prefix")
    n = len(prefix)
    tf.require(40*(n-1) in tf.CUTOFFS, "Wrong cutoff")
    spec = model["fitted"][str(40*(n-1))]
    coef = spec["coefs"]["loss"]
    tf.require(all(x == 0 for x in coef[n:]), "State-dependent fit")
    ref = tf._reference(model["means"], lr, schedule)
    center = tf._reference(spec["means"], lr, schedule)[:n]
    z = np.clip((prefix - center) / spec["scale"][:n], -3., 3.)
    shift = float(np.clip(z @ coef[:n], -160., 160.))
    return np.maximum(0., tf._warp(ref, shift)), ref[5:], shift


def paired(pred, ref, truth, rows):
    rates = sorted({r["lr"] for r in rows})
    delta = np.abs(ref-truth) - np.abs(pred-truth)
    gains = np.array([delta[[r["lr"] == rate for r in rows]].mean() for rate in rates])
    draws = np.array(list(itertools.product(range(len(gains)), repeat=len(gains))))
    return dict(rates=rates, gains=gains.tolist(), mean_gain=float(gains.mean()),
                gains_omitting_each_rate=[float(np.delete(gains, i).mean()) for i in range(len(gains))],
                interval=np.quantile(gains[draws].mean(axis=1), [.025, .975]).tolist())


def prior_grus(old):
    history = []
    hashes = read(Path("reports")/old.name/"audit.json")["input_sha256"]
    for name, digest in hashes.items():
        if not name.startswith("outcomes/") or "-gru_large-" not in name or name.endswith(".attempt.json"):
            continue
        tf.require(file_sha(old/name) == digest, "Earlier result changed")
        r = read(old/name)
        tf.require(r["prefix_steps"] == [0, 8, 20, 40] and r["future_steps"] == list(range(80, 801, 40)), "Grid changed")
        r["loss"] = [r["prefix"][0], r["prefix"][-1], *r["future"]]
        history.append(r)
    return history


def run(root, old, report):
    model = read(report/"centered.json")["predictor"]
    tf.require(model["development_sha256"] == read(root/"model.json")["development_sha256"], "Different training rows")
    rows, _, saved, _ = load(root)
    records = [json.loads(s) for s in (report/"centered-predictions.jsonl").read_text().splitlines()]
    frozen = {(r["run_id"], r["cutoff"]): r for r in records if r["block"] == "loss"}
    history = prior_grus(old)
    tf.require(len(history) == 16 and len(frozen) == 144, "Incomplete recheck grid")
    tf.require(not {r["seed"] for r in history} & {r["seed"] for r in rows}, "Duplicate seeds")
    results = {}
    for panel, records in (("current", rows), ("earlier", history)):
        results[panel] = {}
        truth = np.array([r["loss"][5:] for r in records])
        for c in tf.CUTOFFS:
            predictions = [loss_only(model, r["lr"], r["schedule"], r["loss"][:1+c//40]) for r in records]
            pred = np.array([p for p, _, _ in predictions])
            base = np.array([b for _, b, _ in predictions])
            if panel == "current":
                for r, p, b in zip(rows, pred, base):
                    np.testing.assert_allclose(p, frozen[r["run_id"], c]["prediction"], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(b, saved[r["run_id"], c, "recipe_mean"], atol=1e-12, rtol=0)
            results[panel][str(c)] = dict(
                centered=score(pred, truth, records), recipe_mean=score(base, truth, records),
                paired=paired(pred, base, truth, records),
                shifts={r["run_id"]: s for r, (_, _, s) in zip(records, predictions)})
    # An in-sample timing diagnostic using future truth. Never a deployable forecast.
    grid = sorted(tf.SHIFTS, key=lambda s: (abs(s), s))
    best, applied = [], []
    for r in rows:
        ref = tf._reference(model["means"], r["lr"], r["schedule"])
        y = r["loss"][5:]
        shift = min(grid, key=lambda s: np.mean((tf._warp(ref, s)-y)**2))
        best.append(tf._warp(ref, shift))
        applied.append(float(shift))
    results["hindsight"] = dict(status="Optimized on the actual future, diagnostic only",
        shifts=applied, scores=score(np.array(best), np.array([r["loss"][5:] for r in rows]), rows))
    results["status"] = "Post-hoc. Both panels had already been examined before this analysis."
    results["centered_sha256"] = file_sha(report/"centered.json")
    write_json(report/"recheck.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run(args.root, args.old, args.report)
