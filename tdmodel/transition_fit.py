"""Fixed development-only GRU transition forecasters (NumPy, JSON artifacts).

Rows contain losses at 0:800:40 and state at 40:160:40. Visible records may
stop at 40, 120, or 160. All forecasts query 200:800:40. Timing models learn a
bounded additive shift of a same-schedule, log-LR interpolated development
mean; labels and residuals use leave-entire-LR-out reference curves.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict

import numpy as np

VISIBLE = {"cell", "lr", "schedule", "loss", "state"}
COMPLETE = VISIBLE | {"seed", "run_id"}
GRID = np.arange(0, 801, 40, dtype=float)
QUERIES = GRID[5:]
CUTOFFS = (40, 120, 160)
METHODS = ("recipe_mean", "timing_loss", "timing_grad", "timing_adam", "timing_full",
           "residual_loss", "residual_full")
ALPHA = 10.
SHIFTS = np.arange(-160., 161., 4.)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate(row, complete=False, names=None):
    require(isinstance(row, dict) and set(row) == (COMPLETE if complete else VISIBLE),
            "Unexpected fields: visible input must contain only cell, lr, schedule, loss, state")
    require(row["cell"] == "gru_large", "Only gru_large is supported")
    require(number(row["lr"]) and row["lr"] > 0, "Invalid learning rate")
    require(row["schedule"] in ("flat", "cosine"), "Unsupported schedule")
    loss, state = row["loss"], row["state"]
    require(isinstance(loss, list) and all(number(v) and v >= 0 for v in loss), "Invalid losses")
    require(isinstance(state, list), "Invalid state")
    if complete:
        require(len(loss) == 21 and len(state) == 4, "Development grid must be 21 losses and four states")
        require(isinstance(row["run_id"], str) and row["run_id"], "Invalid run ID")
        require(type(row["seed"]) is int and row["seed"] >= 0, "Invalid seed")
    else:
        require((len(loss), len(state)) in ((2, 1), (4, 3), (5, 4)), "Invalid cutoff: use 40, 120, or 160")
    for item in state:
        require(isinstance(item, dict) and item and all(isinstance(k, str) and
                k.startswith(("loss_", "grad_", "adam_")) and number(v) for k, v in item.items()),
                "State needs finite loss_, grad_, or adam_ fields")
        require(set(item) == set(names or state[0]), "State schema mismatch")
    return tuple(sorted(state[0]))


def _reference(means, lr, schedule, exclude=None):
    rows = sorted((r for r in means if r["schedule"] == schedule and r["lr"] != exclude), key=lambda r: r["lr"])
    x, values = np.log([r["lr"] for r in rows]), np.asarray([r["loss"] for r in rows])
    # Linear log-LR extrapolation is used only for outer-rate training folds.
    j = int(np.clip(np.searchsorted(x, math.log(lr)) - 1, 0, len(x) - 2))
    w = (math.log(lr) - x[j]) / (x[j + 1] - x[j])
    return (1 - w) * values[j] + w * values[j + 1]


def _warp(curve, shift):
    positions = QUERIES + float(np.clip(shift, -160., 160.))
    result = np.interp(positions, GRID, curve)
    # No hidden post-800 observations: fixed linear extension of the last 120 steps.
    slope = (curve[-1] - curve[-4]) / 120.
    result += np.maximum(positions - 800., 0.) * slope
    return result


def _features(row, reference, state_names):
    loss = np.asarray(row["loss"])
    values = [math.log(row["lr"]), float(row["schedule"] == "cosine"), *loss, *(loss - reference[:len(loss)])]
    groups = ["loss"] * len(values)
    names = ["log_lr", "cosine"] + [f"validation_{i*40}" for i in range(len(loss))] + [f"reference_residual_{i*40}" for i in range(len(loss))]
    for i, item in enumerate(row["state"], 1):
        for name in state_names:
            v = item[name]
            values.append(math.copysign(math.log1p(abs(v)), v))
            groups.append(name.split("_", 1)[0])
            names.append(f"{i*40}:{name}:signed_log1p")
    return np.asarray(values), groups, names


def _ridge(x, y, groups, block):
    mean, scale = x.mean(0), x.std(0)
    allowed = {"loss"} | ({"grad", "adam"} if block == "full" else {block})
    mask = np.asarray([g in allowed for g in groups]) & (scale >= 1e-10)
    scale = np.where(scale >= 1e-10, scale, 1.)
    z = ((x - mean) / scale) * mask
    target_mean = y.mean(0)
    coef = z.T @ np.linalg.solve(z @ z.T + ALPHA * np.eye(len(z)), y - target_mean)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "mask": mask.tolist(),
            "coef": coef.tolist(), "intercept": target_mean.tolist()}


def _apply(model, x):
    return (((x - model["mean"]) / model["scale"]) * model["mask"]) @ np.asarray(model["coef"]) + model["intercept"]


def fit(rows):
    """Fit exactly the declared 5-rate x 2-schedule x 4-seed development panel."""
    require(isinstance(rows, list) and rows, "Development rows required")
    names = validate(rows[0], True)
    for row in rows:
        validate(row, True, names)
    require(any(k.startswith("grad_") for k in names) and any(k.startswith("adam_") for k in names), "Gradient and Adam blocks are required")
    require(len({r["run_id"] for r in rows}) == len(rows), "Duplicate run IDs")
    require(len({(r["lr"], r["schedule"], r["seed"]) for r in rows}) == len(rows), "Duplicate recipe/seed")
    rows = sorted(rows, key=lambda r: r["run_id"])
    groups = defaultdict(list)
    for row in rows:
        groups[row["lr"], row["schedule"]].append(row["loss"])
    rates = sorted({r["lr"] for r in rows})
    require(len(rates) == 5 and len(groups) == 10 and all(len(v) == 4 for v in groups.values()),
            "Expected complete five-rate, two-schedule, four-seed development panel")
    means = [{"lr": lr, "schedule": schedule, "loss": np.mean(groups[lr, schedule], axis=0).tolist()}
             for lr, schedule in sorted(groups)]
    references = [_reference(means, r["lr"], r["schedule"], exclude=r["lr"]) for r in rows]
    # Prefer the smallest absolute shift when candidate errors tie.
    candidates = sorted(SHIFTS, key=lambda x: (abs(x), x))
    shift_targets = np.asarray([min(candidates, key=lambda s: float(np.mean((_warp(ref, s) - row["loss"][5:]) ** 2)))
                                for row, ref in zip(rows, references)])
    residual_targets = np.asarray([np.asarray(r["loss"][5:]) - ref[5:] for r, ref in zip(rows, references)])
    fitted = {}
    for cutoff in CUTOFFS:
        n = cutoff // 40
        feature_rows = [_features({**r, "loss": r["loss"][:n+1], "state": r["state"][:n]}, ref, names)
                        for r, ref in zip(rows, references)]
        x = np.asarray([v[0] for v in feature_rows]); blocks = feature_rows[0][1]
        models = {f"timing_{block}": _ridge(x, shift_targets, blocks, block) for block in ("loss", "grad", "adam", "full")}
        models.update({f"residual_{block}": _ridge(x, residual_targets, blocks, block) for block in ("loss", "full")})
        fitted[str(cutoff)] = {"feature_names": feature_rows[0][2], "models": models}
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return {"schema_version": 1, "means": means, "state_names": list(names), "cutoffs": fitted,
            "query_steps": QUERIES.astype(int).tolist(), "development_sha256": digest,
            "training_ids": [r["run_id"] for r in rows], "shift_labels_steps": shift_targets.tolist(),
            "hyperparameters": {"ridge_alpha": ALPHA, "shift_grid": SHIFTS.tolist(), "constant_threshold": 1e-10,
                "state_transform": "signed_log1p", "training_reference": "leave-entire-LR-out; outer rates linearly extrapolated in log LR",
                "timing_tail": "linear extension using reference losses at steps 680 and 800", "prediction_floor": 0.},
            "information": {"recipe_mean": "Same-schedule log-LR interpolation of seed means; no target observations",
                "timing": "Ridge predicts additive time shift; validation and training-loss telemetry always included; grad/adam/full add named blocks",
                "residual": "Same reference, features, masks, alpha and rows; direct 16-output residual ridge",
                "capacity": "Identical stored feature width with masked blocks; effective input dimension differs",
                "limits": "Development-only training; no calibrated uncertainty; no evidence of target performance in this bundle"}}


def predict(model, visible):
    """Forecast one independently supplied prefix; no IDs, seeds, or future accepted."""
    require(model["schema_version"] == 1, "Unsupported fitted bundle")
    validate(visible, names=model["state_names"])
    rates = [r["lr"] for r in model["means"]]
    require(min(rates) <= visible["lr"] <= max(rates), "Target LR outside development support")
    cutoff = 40 * (len(visible["loss"]) - 1)
    ref = _reference(model["means"], visible["lr"], visible["schedule"])
    x, _, _ = _features(visible, ref, model["state_names"])
    result = {"recipe_mean": ref[5:]}
    for method, fitted in model["cutoffs"][str(cutoff)]["models"].items():
        correction = _apply(fitted, x)
        result[method] = _warp(ref, correction) if method.startswith("timing_") else ref[5:] + correction
    require(all(np.asarray(v).shape == (16,) and np.isfinite(v).all() for v in result.values()), "Invalid forecast")
    return {k: np.maximum(v, 0.).tolist() for k, v in result.items()}
