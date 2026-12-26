"""Diagnostic comparison with matching the latest observed loss to a reference."""
import argparse
from pathlib import Path

import numpy as np

from scripts.transition_recheck import loss_only, paired, prior_grus
from scripts.transition_results import load, score
from tdmodel import transition_fit as tf
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import write_json


def matched_shift(curve, cutoff, last):
    """Select the closest loss within 160 steps of cutoff. Break ties toward zero."""
    tf.require(cutoff in tf.CUTOFFS and tf.number(last), "Invalid cutoff or loss")
    shifts = np.array(sorted(tf.SHIFTS, key=lambda s: (abs(s), s)))
    shifts = shifts[shifts + cutoff >= 0]
    dist = np.abs(np.interp(shifts + cutoff, tf.GRID, curve) - last)
    return float(shifts[dist.argmin()])


def compare(rows, model, cutoff):
    forecasts, simple, shifts = [], [], {}
    for r in rows:
        prefix = r["loss"][:1 + cutoff//40]
        lr, schedule = r["lr"], r["schedule"]
        forecast, _, _ = loss_only(model, lr, schedule, prefix)
        ref = tf._reference(model["means"], lr, schedule)
        shift = matched_shift(ref, cutoff, prefix[-1])
        shifts[r["run_id"]] = shift
        forecasts.append(forecast)
        simple.append(np.maximum(0., tf._warp(ref, shift)))
    actual = np.array([r["loss"][5:] for r in rows])
    simple = np.array(simple)
    return dict(shifts=shifts, metrics=score(simple, actual, rows),
                centered_gain=paired(np.array(forecasts), simple, actual, rows))


def run(root, old, report):
    model = read(report/"centered.json")["predictor"]
    current, _, _, _ = load(root)
    rows = prior_grus(old)
    tf.require(len(rows) == 16, "Incomplete history")
    out = {key: {str(c): compare(panel, model, c) for c in tf.CUTOFFS}
           for key, panel in (("current", current), ("earlier", rows))}
    out["status"] = "Exploratory. Match last loss on reference at nearest four-step grid point within 160 steps."
    write_json(report/"alignment.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run(args.root, args.old, args.report)
