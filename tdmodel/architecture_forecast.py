"""Explicit source-only and few-shot cross-architecture trajectory forecasts.

fit(history, donors) returns a JSON-safe bundle. predict(bundle, visible) reads
one target's recipe and four permitted prefix losses; it cannot see companion
runs or target outcomes. All trajectories share the declared 800-step grid.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math

import numpy as np
from sklearn.linear_model import Ridge

VISIBLE = {"cell", "steps", "lr", "wd", "schedule", "params", "prefix"}
COMPLETE = VISIBLE | {"run_id", "seed", "future"}
QUERIES = np.arange(2, 21, dtype=float) / 20
GRID = np.r_[0., .01, .025, .05, QUERIES]
PHASES = np.exp(np.linspace(math.log(.5), math.log(2.), 41))
ZERO_METHODS = ("zero_plan_interp", "zero_plan_nearest", "zero_normalized_drop",
                "zero_progress_align", "zero_prefix_ridge")
DONOR_METHODS = ("donor_curve", "donor_prefix_drop", "donor_middle_residual",
                 "donor_three_residual", "donor_schedule_difference")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(row, complete=False):
    require(isinstance(row, dict) and set(row) == (COMPLETE if complete else VISIBLE),
            "Unexpected fields; visible targets must not include IDs, seeds, or future labels")
    require(isinstance(row["cell"], str) and row["cell"], "Cell must be a nonempty string")
    require(type(row["steps"]) is int and row["steps"] == 800, "Only the declared 800-step grid is supported")
    require(row["schedule"] in ("flat", "cosine"), "Unsupported schedule")
    require(number(row["lr"]) and row["lr"] > 0 and number(row["wd"]) and row["wd"] >= 0,
            "Invalid LR or weight decay")
    require(number(row["params"]) and row["params"] > 0, "Invalid parameter count")
    for key, length in (("prefix", 4),) + ((("future", 19),) if complete else ()):
        require(isinstance(row[key], list) and len(row[key]) == length
                and all(number(v) and v >= 0 for v in row[key]), f"Invalid {key} losses")
    if complete:
        require(isinstance(row["run_id"], str) and row["run_id"], "Invalid historical run ID")
        require(type(row["seed"]) is int and row["seed"] >= 0, "Invalid historical seed")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_interpolation(history, lr, wd, schedule):
    """Average replicates, interpolate log LR within each WD, then linear WD.

    Values outside historical support are clamped explicitly. No target or
    donor labels enter this source-history control.
    """
    cells = defaultdict(list)
    for row in history:
        if row["schedule"] == schedule:
            cells[(row["wd"], row["lr"])].append(row["prefix"] + row["future"])
    require(cells, "Source schedule has no historical support")
    decays, curves = sorted({key[0] for key in cells}), []
    for decay in decays:
        rates = sorted(rate for w, rate in cells if w == decay)
        values = np.asarray([np.mean(cells[decay, rate], axis=0) for rate in rates])
        curves.append([np.interp(math.log(lr), np.log(rates), values[:, i]) for i in range(23)])
    curves = np.asarray(curves)
    return np.asarray([np.interp(wd, decays, curves[:, i]) for i in range(23)])


def ridge_features(row):
    initial, one, mid, last = row["prefix"]
    return [math.log(row["lr"]), row["wd"], float(row["schedule"] == "cosine"),
            initial, one - initial, mid - initial, last - initial]


def fit(history, donors):
    require(isinstance(history, list) and history, "Source history is required")
    require(isinstance(donors, list), "Donors must be a list, possibly empty")
    for row in history + donors:
        validate(row, True)
    ids = [r["run_id"] for r in history + donors]
    require(len(ids) == len(set(ids)), "Duplicate or overlapping historical/calibration run IDs")
    require(len({(r["cell"], r["params"]) for r in history}) == 1, "History must represent one source architecture/size")
    require({r["schedule"] for r in history} == {"flat", "cosine"}, "History needs both schedules")
    history, donors = sorted(history, key=lambda r: r["run_id"]), sorted(donors, key=lambda r: r["run_id"])
    # JSON round trip detaches the fitted bundle from caller mutations.
    history, donors = json.loads(json.dumps(history)), json.loads(json.dumps(donors))
    calibration = defaultdict(list)
    for row in donors:
        calibration[row["cell"]].append(row)
    for cell, rows in calibration.items():
        rates = sorted({r["lr"] for r in rows})
        require(len(rows) == 6 and len(rates) == 3
                and {(r["lr"], r["schedule"]) for r in rows} == {(rate, schedule) for rate in rates for schedule in ("flat", "cosine")},
                f"Calibration cell {cell} needs exactly three matched rates x two schedules")
        require(len({(r["params"], r["wd"]) for r in rows}) == 1, "Calibration cell mixes parameter counts or weight decays")
    x = np.asarray([ridge_features(r) for r in history])
    mean, scale = x.mean(0), x.std(0)
    constant = scale < 1e-10
    scale[constant] = 1.
    z = (x - mean) / scale; z[:, constant] = 0.
    fitted = Ridge(alpha=1., solver="svd").fit(z, np.asarray([r["future"] for r in history]))
    plan_x = np.asarray([[math.log(r["lr"]), r["wd"]] for r in history])
    plan_scale = plan_x.std(0); plan_scale[plan_scale < 1e-10] = 1.
    information = {
        "zero_plan_interp": "Source outcomes only; known schedule, log LR and linear WD interpolation; no target prefix",
        "zero_plan_nearest": "Source outcomes only; three nearest same-schedule plans; no target prefix",
        "zero_normalized_drop": "Source interpolated relative loss drop times target last-prefix loss",
        "zero_progress_align": "Source interpolated trajectory; target four-point prefix selects bounded time alignment",
        "zero_prefix_ridge": "Source-fitted ridge on recipe and four prefix losses; no donor labels",
        "donor_curve": "Three same-schedule completed target-cell donor curves; log LR interpolation; no target prefix",
        "donor_prefix_drop": "Same three donor curves and prefixes; target last-prefix loss rescales relative drop",
        "donor_middle_residual": "One middle-LR same-schedule target donor minus its source forecast, added to target source forecast; no target prefix",
        "donor_three_residual": "Three same-schedule target-minus-source donor residuals interpolated in log LR; no target prefix",
        "donor_schedule_difference": "Three opposite-schedule target donor curves plus source schedule difference; no same-schedule target donor labels or target prefix",
    }
    return {"schema_version": 1, "source_cell": history[0]["cell"], "source_params": history[0]["params"],
            "history": history, "donors": dict(calibration), "history_sha256": canonical_hash(history),
            "donors_sha256": canonical_hash(donors), "query_fractions": QUERIES.tolist(),
            "prefix_fractions": GRID[:4].tolist(), "information": information,
            "ridge": {"feature_names": ["log_lr", "wd", "cosine", "initial_loss", "loss_change_at_1pct", "loss_change_at_2.5pct", "loss_change_at_5pct"],
                      "mean": mean.tolist(), "scale": scale.tolist(), "constant_columns": constant.tolist(),
                      "coefficients": fitted.coef_.tolist(), "intercept": fitted.intercept_.tolist(), "alpha": 1., "solver": "svd"},
            "hyperparameters": {"nearest_neighbors": 3, "distance_floor": .1, "nearest_plan_scale": plan_scale.tolist(),
                                "alignment_phases": PHASES.tolist(), "alignment_offset_decay": .05,
                                "alignment_log_phase_penalty": .001, "tail_points": 5,
                                "source_extrapolation": "LR and WD clamp at source support endpoints",
                                "time_extrapolation": "Linear in log time from final five historical query points",
                                "donor_extrapolation": "Forbidden: target LR must be bracketed by donor rates", "output_floor": 0.},
            "limits": ["Source-only means no target calibration labels; transformer_small may already be the historical source cell.",
                       "Parameter count and cell names route compatible donor cells but have no learned source-only size/architecture coefficient.",
                       "All calibration compute and labels must be charged separately. Caller must establish that evaluation seeds/runs are disjoint; visible inputs intentionally omit those identifiers.",
                       "History and donor provenance must establish common data, tokenizer, metric, and evaluation grid outside this scalar-only contract."]}


def donor_interpolation(rows, lr, schedule):
    ordered = sorted((r for r in rows if r["schedule"] == schedule), key=lambda r: r["lr"])
    rates = np.asarray([r["lr"] for r in ordered])
    require(len(rates) == 3 and rates[0] <= lr <= rates[-1], "Target LR is not bracketed by the three calibration rates")
    values = np.asarray([r["prefix"] + r["future"] for r in ordered])
    return np.asarray([np.interp(math.log(lr), np.log(rates), values[:, j]) for j in range(23)])


def time_curve(curve, positions, tail_points=5):
    result = np.interp(positions, GRID, curve)
    outside = positions > 1
    if np.any(outside):
        x, y = np.log(GRID[-tail_points:]), curve[-tail_points:]
        slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
        result[outside] = curve[-1] + slope * np.log(positions[outside])
    return result


def predict(model, visible):
    validate(visible, False)
    require(model["schema_version"] == 1, "Unsupported fitted bundle")
    history, h = model["history"], model["hyperparameters"]
    baseline = source_interpolation(history, visible["lr"], visible["wd"], visible["schedule"])
    result = {"zero_plan_interp": baseline[4:]}
    candidates = [r for r in history if r["schedule"] == visible["schedule"]]
    target_plan = np.asarray([math.log(visible["lr"]), visible["wd"]])
    distance = lambda r: float(np.linalg.norm((np.asarray([math.log(r["lr"]), r["wd"]]) - target_plan) / h["nearest_plan_scale"]))
    chosen = sorted(candidates, key=lambda r: (distance(r), r["run_id"]))[:h["nearest_neighbors"]]
    weights = np.asarray([1 / max(distance(r), h["distance_floor"]) for r in chosen]); weights /= weights.sum()
    result["zero_plan_nearest"] = weights @ np.asarray([r["future"] for r in chosen])
    result["zero_normalized_drop"] = visible["prefix"][-1] * baseline[4:] / max(baseline[3], 1e-6)
    best = None
    offset = visible["prefix"][0] - baseline[0]
    for phase in h["alignment_phases"]:
        positions = GRID * phase
        curve = time_curve(baseline, positions, h["tail_points"]) + offset * np.exp(-positions / h["alignment_offset_decay"])
        error = float(np.mean((curve[1:4] - visible["prefix"][1:]) ** 2) + h["alignment_log_phase_penalty"] * math.log(phase) ** 2)
        if best is None or error < best[0]:
            best = error, curve[4:]
    result["zero_progress_align"] = best[1]
    ridge = model["ridge"]
    x = (np.asarray(ridge_features(visible)) - ridge["mean"]) / ridge["scale"]
    x[ridge["constant_columns"]] = 0.
    result["zero_prefix_ridge"] = np.asarray(ridge["coefficients"]) @ x + ridge["intercept"]
    if visible["cell"] in model["donors"]:
        rows = model["donors"][visible["cell"]]
        require(all(r["params"] == visible["params"] and r["wd"] == visible["wd"] for r in rows),
                "Target parameter count/WD differs from its calibration cell")
        donor = donor_interpolation(rows, visible["lr"], visible["schedule"])
        result["donor_curve"] = donor[4:]
        result["donor_prefix_drop"] = visible["prefix"][-1] * donor[4:] / max(donor[3], 1e-6)
        same = sorted((r for r in rows if r["schedule"] == visible["schedule"]), key=lambda r: r["lr"])
        residuals = [np.asarray(r["future"]) - source_interpolation(history, r["lr"], r["wd"], r["schedule"])[4:] for r in same]
        result["donor_middle_residual"] = baseline[4:] + residuals[1]
        result["donor_three_residual"] = baseline[4:] + np.asarray([
            np.interp(math.log(visible["lr"]), np.log([r["lr"] for r in same]), np.asarray(residuals)[:, j]) for j in range(19)])
        other = "cosine" if visible["schedule"] == "flat" else "flat"
        opposite = donor_interpolation(rows, visible["lr"], other)
        historical_opposite = source_interpolation(history, visible["lr"], visible["wd"], other)
        result["donor_schedule_difference"] = opposite[4:] + baseline[4:] - historical_opposite[4:]
    for name, value in result.items():
        require(np.asarray(value).shape == (19,) and np.isfinite(value).all(), f"Invalid prediction: {name}")
    return {name: np.maximum(value, h["output_floor"]).tolist() for name, value in result.items()}
