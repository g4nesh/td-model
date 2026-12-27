"""Frozen 20% forecasts of validation NLL and overfitting reversal risk.

An event requires final validation > cutoff + 0.01 nats/byte AND final train
< cutoff. A reversal in the ranking of two recipes is a separate outcome.
Sort by predicted terminal validation, ascending. Risk is a diagnostic score.
Only the two historical gap panels supply labels. Their twelve positive cases
come from one model at one exposure level, so scores have no calibration claim.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import gap_forecast

REPORTS = Path(__file__).resolve().parents[1] / "reports"
# Exact compact records committed in 05f1fff. Exclude dense audit measurements.
SOURCES = {
    "gap-match-2026-12-27/plan.json": "4e8f9f3c75e693e346148a51401149f9247ca2eaa19a74deaa6c9e1b9ff0c163",
    "gap-match-2026-12-27/trajectories.json": "2bbae3c61e43db2a73ddd6e2bc9a21d7782a001ef946f1f9f63783510d3284a6",
    "gap-reuse-2026-12-27/plan.json": "0d63fc727307c3c61b1738d3b14368f97499bcc4b74bca810e38cd6b324e9562",
    "gap-reuse-2026-12-27/trajectories.json": "0d04327e6cd5ce5d92bd681f817429e9424a51274f510f90bf10b91e0114ad11",
}
MARGIN = .01
PRIMARY = "reversal"
BLEND = {"reversal_interpolate": .5, "reversal_ridge": .25, "reversal_neighbors": .25}
RECIPE = ("rate", "rate_sq", "cosine", "size", "horizon", "rate_horizon", "rate_cosine")
REUSE = ("passes", "passes_rate", "passes_size")
VALIDATION = ("level", "early_gain", "recent_gain", "last_gain", "level_rate")
PAIRED = ("gap", "gap_rate", "gap_level", "gap_growth", "train_gain")
FEATURES = {
    "reversal_ridge": RECIPE + REUSE + VALIDATION + PAIRED,
    "reversal_validation": RECIPE + REUSE + VALIDATION,
    "reversal_metadata": RECIPE + REUSE,
    "reversal_no_reuse": RECIPE + VALIDATION + PAIRED,
}
METHODS = (PRIMARY, *FEATURES, "reversal_split", "reversal_neighbors", "reversal_interpolate")


def is_reversal(train_cutoff, validation_cutoff, train_end, validation_end):
    """Strict thresholds for the two measured losses on fixed evaluation windows."""
    return validation_end > validation_cutoff + MARGIN and train_end < train_cutoff


def _features(x):
    gap_forecast._input(x)  # Exact existing seven-field, five-observation contract.
    t, v = x["train"], x["validation"]
    r = math.log(x["lr"] / .0026)
    p = math.log(512 * x["steps"] / x["train_bytes"])
    h, s = math.log(x["steps"] / 3200), math.log(x["parameters"] / 400000)
    cosine = int(x["schedule"] == "cosine")
    g = v[4] - t[4]
    return dict(rate=r, rate_sq=r*r, cosine=cosine, size=s, horizon=h, rate_horizon=r*h,
                rate_cosine=r*cosine, passes=p, passes_rate=p*r, passes_size=p*s,
                level=v[4], early_gain=v[1]-v[2], recent_gain=v[2]-v[4], last_gain=v[3]-v[4],
                level_rate=(v[4]-2)*r, gap=g, gap_rate=g*r, gap_level=g*(v[4]-2),
                gap_growth=g-(v[2]-t[2]), train_gain=t[2]-t[4])


def _history():
    files = {}
    for path, expected in SOURCES.items():
        data = (REPORTS / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Historical source hash mismatch for {path}")
        files[path] = json.loads(data)
    records = []
    for study, count in (("gap-match", 128), ("gap-reuse", 64)):
        plan = files[f"{study}-2026-12-27/plan.json"]
        curves = files[f"{study}-2026-12-27/trajectories.json"]
        groups = {rid: name for name, members in plan["panels"].items() for rid in members}
        if len(groups) != count or not groups.keys() == plan["rows"].keys() == curves["train"].keys() == curves["validation"].keys():
            raise ValueError("Historical records incomplete")
        for rid in sorted(groups):
            t, v = curves["train"][rid], curves["validation"][rid]
            if len(t) != 21 or len(v) != 21 or not all(math.isfinite(a) and a >= 0 for a in t+v):
                raise ValueError("Invalid historical losses")
            x = {k: plan["rows"][rid][k] for k in gap_forecast.INPUT_KEYS - {"train", "validation"}}
            f = _features(dict(x, train=t[:5], validation=v[:5]))
            records.append(dict(rid=rid, group=groups[rid], features=f, train=t[-1],
                                validation=v[-1], event=is_reversal(t[4], v[4], t[-1], v[-1])))
    return records


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40., 40.)))


def _regression(records, names, target, *, logistic=True):
    """Ridge and regularized logistic regression with unpenalized intercepts."""
    raw = np.array([[r["features"][n] for n in names] for r in records])
    mean, scale = raw.mean(axis=0), np.maximum(.03, raw.std(axis=0))
    a = np.column_stack([np.ones(len(raw)), np.clip((raw-mean)/scale, -4., 4.)])
    penalty = np.diag([0.] + [1.] * len(names))
    beta = np.linalg.solve(a.T @ a + 4*penalty, a.T @ target)
    result = dict(features=list(names), mean=mean.tolist(), scale=scale.tolist(), beta=beta.tolist())
    if logistic:
        y = np.array([r["event"] for r in records], dtype=float)
        b = np.zeros(a.shape[1])
        for _ in range(40):
            p = _sigmoid(a @ b)
            hessian = (a.T * (p*(1-p))) @ a + penalty
            step = np.linalg.solve(hessian, a.T @ (p-y) + penalty @ b)
            b -= step
            if np.max(np.abs(step)) < 1e-10:
                break
        result["logit"] = b.tolist()
    return result


def _apply(spec, f):
    raw = np.array([f[n] for n in spec["features"]])
    z = np.r_[1., np.clip((raw-spec["mean"])/spec["scale"], -4., 4.)]
    return z @ spec["beta"], _sigmoid(z @ spec["logit"]) if "logit" in spec else None


def _anchors(records):
    # Pool books and seeds for each size, schedule, reuse level and LR.
    # Rounding log exposure combines nearly identical full-book lengths.
    cells = defaultdict(list)
    for row in records:
        f = row["features"]
        cells[f["size"], f["cosine"], round(f["passes"], 1), f["rate"]].append(
            [row["validation"], f["level"], row["event"]])
    return [[*k, *np.mean(values, axis=0).tolist()] for k, values in sorted(cells.items())]


def fit():
    """Return a self-contained JSON model using only the pinned 192 historical runs."""
    rows = _history()
    final = np.array([r["validation"] for r in rows])
    train = np.array([r["train"] for r in rows])
    fitted = {name: _regression(rows, fields, final) for name, fields in FEATURES.items()}
    # Use distinct feature sets. Two identically specified linear fits would sum
    # to exactly the direct ridge prediction and provide no separate hypothesis.
    fitted["train"] = _regression(rows, RECIPE + REUSE + ("level", "gap", "train_gain"), train, logistic=False)
    fitted["gap"] = _regression(rows, RECIPE + REUSE + PAIRED, final-train, logistic=False)
    bandwidth = dict(size=.10, passes=.65, rate=.32, horizon=.45, cosine=.25,
                     level=.18, recent_gain=.15, gap=.14)
    neighbors = [[*[r["features"][n] for n in bandwidth], r["validation"], r["event"]] for r in rows]
    return dict(schema_version=1, primary=PRIMARY, methods=list(METHODS), blend=dict(BLEND),
                training=dict(runs=len(rows), positives=sum(r["event"] for r in rows),
                              run_ids=[r["rid"] for r in rows], groups=sorted({r["group"] for r in rows}),
                              source_sha256=dict(SOURCES),
                              implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              input_contract_sha256=hashlib.sha256(Path(gap_forecast.__file__).read_bytes()).hexdigest()),
                fixed=dict(margin=MARGIN, targets_per_step=512, ridge_alpha=4., logistic_alpha=1.,
                           input_steps_percent=[0, 5, 10, 15, 20], risk_calibrated=False),
                fitted=fitted, anchors=_anchors(rows), neighbors=neighbors,
                neighbor_fields=list(bandwidth), bandwidth=list(bandwidth.values()))


def _interpolate(anchors, f):
    """Interpolate log rate within each level, then log exposure across levels.

    Use the nearest known parameter count in the same schedule and clamp each
    coordinate to support. Carry a quarter of the validation prefix residual
    into the endpoint to allow for differences in corpus difficulty.
    """
    rows = np.asarray(anchors)
    rows = rows[rows[:, 1] == f["cosine"]]
    size = rows[np.argmin(abs(rows[:, 0]-f["size"])), 0]
    rows = rows[rows[:, 0] == size]
    levels = np.unique(rows[:, 2])
    estimates = []
    for level in levels:
        cell = rows[rows[:, 2] == level]
        estimates.append([np.interp(f["rate"], cell[:, 3], col) for col in cell[:, 4:].T])
    v, cutoff, risk = [np.interp(f["passes"], levels, col) for col in np.array(estimates).T]
    return v + .25*(f["level"]-cutoff), risk


def _neighbors(model, f):
    """Gaussian kernel regression over the full historical bank."""
    bank = np.asarray(model["neighbors"])
    query = np.array([f[n] for n in model["neighbor_fields"]])
    d2 = np.sum(((bank[:, :-2]-query)/model["bandwidth"])**2, axis=1)
    return np.average(bank[:, -2:], weights=np.exp(-.5*(d2-d2.min())), axis=0)


def predict(model, x):
    """One forecast per method. Reads neither files nor other candidate prefixes."""
    if (model.get("schema_version") != 1 or model.get("primary") != PRIMARY
            or model.get("methods") != list(METHODS) or model.get("blend") != BLEND):
        raise ValueError("Unsupported reversal model")
    f = _features(x)
    fits = model["fitted"]
    values = {name: _apply(fits[name], f) for name in FEATURES}
    train, _ = _apply(fits["train"], f)
    gap, _ = _apply(fits["gap"], f)
    # Smooth both inequalities with a fixed 0.05-nat scale as a diagnostic.
    risk = _sigmoid((train+gap-f["level"]-MARGIN)/.05) * _sigmoid((x["train"][4]-train)/.05)
    values["reversal_split"] = train+gap, risk
    values["reversal_neighbors"] = _neighbors(model, f)
    values["reversal_interpolate"] = _interpolate(model["anchors"], f)
    result = {}
    for name, (v, risk) in values.items():
        if not math.isfinite(v) or not 0 <= risk <= 1 + 1e-12:
            raise ValueError("Invalid forecast")
        result[name] = dict(validation=float(max(0., v)), risk=float(min(1., risk)))
    result[PRIMARY] = {k: sum(w*result[n][k] for n, w in BLEND.items()) for k in ("validation", "risk")}
    return {n: result[n] for n in METHODS}
