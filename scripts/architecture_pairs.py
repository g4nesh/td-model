"""Post-hoc seed-pair diagnostics and method tables for the sealed transfer study."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from scripts.architecture_results import evaluate
from tdmodel.horizon_metrics import score


def pair_limits(y, pred):
    """Observed limits on a single common forecast for each pair, with hindsight."""
    y, pred = np.asarray(y), np.asarray(pred)
    if (y.ndim != 3 or y.shape[1] != 2 or pred.shape != y.shape or
            not np.isfinite(y).all() or not np.isfinite(pred).all()):
        raise ValueError("Expected finite paired loss curves")
    if not np.array_equal(pred[:, 0], pred[:, 1]):
        raise ValueError("A seed-dependent predictor has no shared-curve constraint")

    # Every point between the two observed losses minimizes their joint L1 loss.
    half_gap = np.abs(y[:, 0] - y[:, 1]) / 2
    mae = np.abs(y - pred).mean(axis=1)
    # A common prediction can meet both tolerance bands iff they intersect.
    overlap = 2 * half_gap <= math.log1p(.05) - math.log1p(-.05)
    error = pred[:, 0] - y.mean(axis=1)
    return {
        "pairs": len(y),
        "pairs_incompatible_at_any_query": int((~overlap.all(axis=1)).sum()),
        "pairs_incompatible_at_endpoint": int((~overlap[:, -1]).sum()),
        "observed_shared_mae_minimum": float(half_gap.mean()),
        "observed_shared_endpoint_mae_minimum": float(half_gap[:, -1].mean()),
        "donor_mae": float(mae.mean()),
        "excess_above_shared_minimum": float((mae - half_gap).mean()),
        "mae_by_query": mae.mean(axis=0).tolist(),
        "minimum_by_query": half_gap.mean(axis=0).tolist(),
        "mean_error_by_query": error.mean(axis=0).tolist(),
    }


def rank_agreement(ordered):
    """Retrospective only. Compare the order of two seeds, never fit to these labels."""
    for pair in ordered:
        for r in pair:
            if r["prefix_steps"][-1] != 40 or r["future_steps"] != list(range(80, 801, 40)):
                raise ValueError("Unexpected step grid")
    loss = np.asarray([[[r["prefix"][-1], *r["future"]] for r in pair] for pair in ordered])
    gap = loss[:, 0] - loss[:, 1]
    result = {}
    for i in range(4):
        products = gap[:, i:i + 1] * gap[:, 4:]
        result[str(40 * (i + 1))] = {
            "agreements_at_35pct": int((products[:, 2] > 0).sum()),
            "agreements_at_endpoint": int((products[:, -1] > 0).sum()),
            "agreements_from_25pct": int((products > 0).sum()),
            "ties_from_25pct": int((products == 0).sum()),
            "comparisons_from_25pct": products.size,
        }
    return result


def first_crossing(steps, losses, threshold=3.0):
    """Interpolate the first downward crossing. Leave censored times unknown."""
    if losses[0] <= threshold:
        return None
    for i in range(1, len(steps)):
        if losses[i] <= threshold:
            f = (losses[i - 1] - threshold) / (losses[i - 1] - losses[i])
            return float(steps[i - 1] + f * (steps[i] - steps[i - 1]))
    return None


def transition(ordered, y, predictions):
    steps = ordered[0][0]["future_steps"]
    truth = np.asarray(y)
    center = truth.mean(axis=1)
    shared = np.asarray(predictions)[:, 0]
    errors = shared[:, None, :] - truth
    total = np.square(errors).sum()
    mismatch = 2 * np.square(shared - center).sum()
    spread = np.square(truth - center[:, None, :]).sum()
    if not math.isclose(total, mismatch + spread, abs_tol=1e-12):
        raise ValueError("Seed-pair decomposition failed")
    crossings = []
    for p, obs, forecast, mean in zip(ordered, truth, shared, center):
        crossings.append({
            "ids": [r["run_id"] for r in p],
            "lr": p[0]["lr"], "schedule": p[0]["schedule"],
            "absolute_gap_at_step_40": abs(p[0]["prefix"][-1] - p[1]["prefix"][-1]),
            "absolute_gap_at_step_280": abs(float(obs[0, 5] - obs[1, 5])),
            "observed_steps": [first_crossing(steps, curve) for curve in obs],
            "pair_mean_step": first_crossing(steps, mean),
            "donor_step": first_crossing(steps, forecast),
        })
    return {
        "first_downward_crossing_of_3_nats": crossings,
        "mse_fraction_from_pair_mean_mismatch": float(mismatch / total) if total else None,
        "mse_fraction_from_pair_spread": float(spread / total) if total else None,
        "mse_fraction_25_to_45pct": float(np.square(errors[:, :, 3:8]).sum() / total) if total else None,
    }


def diagnostics(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["cell"]][row["recipe"], row["schedule"]].append(row)
    result = {}
    for cell, pairs in sorted(groups.items()):
        ordered = [pairs[k] for k in sorted(pairs)]
        if len(ordered) != 8 or any(len(p) != 2 or p[0]["seed"] == p[1]["seed"] for p in ordered):
            raise ValueError("Incomplete matched seed panel")
        y = [[r["future"] for r in p] for p in ordered]
        predictions = [[r["predictions"]["donor_curve"] for r in p] for p in ordered]
        result[cell] = pair_limits(y, predictions)
        result[cell]["retrospective_order_by_step"] = rank_agreement(ordered)
        result[cell]["retrospective_transition"] = transition(ordered, y, predictions)
    return result


def export(root, dest):
    result = evaluate(root)
    saved = result["metrics"]
    rows = result["rows"]
    methods = saved["population"]["methods"]
    transfer = [r for r in rows if r["cell"] != "transformer_small"]
    actual = np.array([r["future"] for r in transfer])
    scopes = {k: v for k, v in saved["methods_by_scope"].items()
              if k.startswith("cell:") and "/" not in k}
    scopes["three_transfer_cells"] = {
        m: score(np.array([r["predictions"][m] for r in transfer]), actual) for m in methods
    }
    pairs = diagnostics(rows)
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "seed-pairs.json").open("x") as f:
        json.dump(pairs, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    with (dest / "methods.csv").open("x", newline="") as f:
        output = csv.writer(f, lineterminator="\n")
        output.writerow(["scope", "method", "information", "runs", "trajectory_mae",
                         "endpoint_mae", "endpoint_signed_bias", "endpoint_hits_5pct", "whole_curve_hits_5pct"])
        for key, values in sorted(scopes.items()):
            for name in sorted(methods):
                s = values[name]
                h = s["relative_perplexity_hits"]["0.05"]
                output.writerow([key, name, saved["population"]["method_roles"][name], s["runs"],
                                 s["trajectory_mae"], s["endpoint_mae"], s["endpoint_signed_bias"],
                                 h["endpoint_count"], h["all_count"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.root, args.dest)
