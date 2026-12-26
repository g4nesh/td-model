"""Four statistical fixed-prefix forecasting surfaces; no PyTorch or target labels.

Natural cubic query bases extrapolate linearly in log absolute updates. The
shape pathway predicts nonnegative Bernstein amplitudes rather than a clock or
power law. All preprocessing and coefficients are fitted to historical rows.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy.optimize import nnls

METHODS = ("surface_log_nll", "surface_anchored", "surface_monotone", "surface_state")
FIELDS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed", "prefix", "state"}
QUERIES = np.arange(2, 21, dtype=float)/20
RIDGE_ALPHA = 10.
EPSILON = 1e-6
CONTEXT_NAMES = ("log_lr", "log1p_100_wd", "log_horizon", "initial_loss", "cutoff_loss",
                 "first_drop", "middle_drop", "late_drop", "asinh_early_rate_100",
                 "asinh_late_rate_100", "terminal_lr_factor")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _validate(rows, *, training):
    if not isinstance(rows, list) or (training and not rows):
        raise ValueError("Expected historical/target lists, with nonempty history")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != FIELDS | ({"future"} if training else set()):
            raise ValueError("Rows must match the exact contract; targets must not contain future")
        if not isinstance(row["run_id"], str) or not row["run_id"] or row["run_id"] in ids:
            raise ValueError("Run IDs must be nonempty and unique within each list")
        ids.add(row["run_id"])
        if not isinstance(row["recipe"], str) or type(row["seed"]) is not int:
            raise ValueError("Invalid recipe or seed")
        if not _number(row["lr"]) or row["lr"] <= 0 or not _number(row["wd"]) or row["wd"] < 0:
            raise ValueError("Invalid LR/WD")
        if type(row["steps"]) is not int or row["steps"] < 40 or row["steps"] % 40:
            raise ValueError("Horizon must support the exact prefix/query grid (multiple of 40)")
        if row["schedule"] not in ("flat", "cosine", "linear"):
            raise ValueError("Unknown schedule")
        for field, count in (("prefix", 4), *(([("future", 19)]) if training else [])):
            values = row[field]
            if not isinstance(values, list) or len(values) != count or not all(_number(v) and v >= 0 for v in values):
                raise ValueError(f"{field} must contain {count} finite nonnegative losses")
        if not isinstance(row["state"], dict) or not row["state"] or not all(
                isinstance(k, str) and k.startswith(("grad_", "adam_", "loss_")) and _number(v)
                for k, v in row["state"].items()):
            raise ValueError("State needs finite grad_, adam_, loss_ measurements")


def _context(row, state_keys=()):
    p, horizon = row["prefix"], row["steps"]
    log_lr, log_h = math.log(row["lr"]), math.log(horizon)
    values = [log_lr, math.log1p(100*row["wd"]), log_h, p[0], p[-1], p[0]-p[1],
              p[1]-p[2], p[2]-p[3], math.asinh(100*(p[0]-p[3])/(.05*horizon)),
              math.asinh(100*(p[2]-p[3])/(.025*horizon)),
              1. if row["schedule"] == "flat" else .1]
    values.extend(math.asinh(row["state"][key]) for key in state_keys)
    return np.asarray(values, dtype=float)


def _schedule(row, fractions):
    u = (fractions-.05)/.95
    if row["schedule"] == "flat":
        return np.ones_like(u), np.zeros_like(u)
    if row["schedule"] == "linear":
        return 1-.9*u, np.full_like(u, -.9/.95)
    return .1+.45*(1+np.cos(np.pi*u)), -.45*np.pi/.95*np.sin(np.pi*u)


def _spline(x, knots):
    """Natural cubic basis: one linear column and K-2 linear-tail contrasts."""
    x = np.asarray(x, dtype=float)
    if len(knots) < 3:
        return x[:, None]
    def d(k):
        return (np.maximum(x-k, 0)**3-np.maximum(x-knots[-1], 0)**3)/(knots[-1]-k)
    last = d(knots[-2])
    return np.column_stack([x, *(d(k)-last for k in knots[:-2])])


def _query_features(row, knots, state_keys, anchored, context_mask=None):
    context = _context(row, state_keys)
    if context_mask is not None:
        # A constant historical horizon/state cannot identify its interaction
        # with time. Mask it before interactions, including on shifted targets.
        context *= context_mask
    times = QUERIES*row["steps"]
    basis = _spline(np.log(times), knots)
    u = (QUERIES-.05)/.95
    factor, derivative = _schedule(row, QUERIES)
    if anchored:
        basis -= _spline(np.array([math.log(.05*row["steps"])]), knots)
        query = np.column_stack((u, basis, (factor-1)*u, derivative*u))
        return np.column_stack((query, *(query*value for value in context)))
    query = np.column_stack((basis, u, factor, derivative))
    return np.column_stack((np.ones((19, 1))*context, query,
                            *(basis*value for value in context)))


def _feature_names(knots, state_keys, anchored):
    contexts = list(CONTEXT_NAMES)+[f"asinh_state:{key}" for key in state_keys]
    splines = [f"log_step_spline_{i}" for i in range(max(1, len(knots)-1))]
    if anchored:
        query = ["relative_remaining_progress"]+["cutoff_difference:"+s for s in splines]+["lr_change_times_progress", "lr_derivative_times_progress"]
        return query+[f"{c}*{q}" for c in contexts for q in query]
    return contexts+splines+["relative_remaining_progress", "instantaneous_lr_factor", "lr_factor_derivative"]+[
        f"{c}*{s}" for c in contexts for s in splines]


def _fit_ridge(x, y, *, intercept=True):
    """Unweighted equal-grid rows; all runs contribute exactly nineteen targets."""
    mean = x.mean(axis=0) if intercept else np.zeros(x.shape[1])
    scale = x.std(axis=0)
    constant = np.ptp(x, axis=0) < 1e-12
    scale[constant] = 1.
    z = (x-mean)/scale
    if intercept:
        z[:, constant] = 0.
    else:
        # Anchored features vanish at the cutoff. Preserve nonzero constant
        # columns if present rather than inventing a free additive intercept.
        scale[constant] = np.maximum(np.abs(x[:, constant]).max(axis=0), 1.)
        z = x/scale
    y_mean = y.mean(axis=0) if intercept else np.zeros(y.shape[1])
    coefficients = np.linalg.solve(z.T@z+RIDGE_ALPHA*np.eye(z.shape[1]), z.T@(y-y_mean))
    return {"mean": mean.tolist(), "scale": scale.tolist(), "constant_columns": constant.tolist(),
            "mask_constant_columns": intercept, "coefficients": coefficients.tolist(),
            "intercept": y_mean.tolist(), "ridge_alpha": RIDGE_ALPHA,
            "objective": "sum squared residuals + alpha * sum squared standardized coefficients"}


def _apply(model, x):
    z = (x-np.asarray(model["mean"]))/np.asarray(model["scale"])
    if model["mask_constant_columns"]:
        z[:, np.asarray(model["constant_columns"], dtype=bool)] = 0.
    return z@np.asarray(model["coefficients"])+np.asarray(model["intercept"])


def _shape_basis():
    u = (QUERIES-.05)/.95
    return np.column_stack([sum(math.comb(4,k)*u**k*(1-u)**(4-k) for k in range(j+1,5)) for j in range(4)])


def forecast(train, targets):
    """Fit historical surfaces and independently forecast each prefix-only target.

    IDs, recipe labels and seeds bind outputs/provenance; none are features.
    Targets cannot contain future labels. No target-derived transform is fitted.
    """
    _validate(train, training=True)
    _validate(targets, training=False)
    if {r["run_id"] for r in train} & {r["run_id"] for r in targets}:
        raise ValueError("Historical and target run IDs must be disjoint")
    state_keys = sorted(train[0]["state"])
    if any(sorted(row["state"]) != state_keys for row in train+targets):
        raise ValueError("Historical and target state schemas must match")
    knots = np.unique(np.quantile(np.log(np.concatenate([QUERIES*r["steps"] for r in train])), [0,.25,.5,.75,1])).tolist()
    predictions = {method: {} for method in METHODS}
    parameters = {"schema_version": 1, "query_fractions": QUERIES.tolist(),
                  "historical_run_ids": [r["run_id"] for r in train],
                  "historical_sha256": hashlib.sha256(json.dumps(train, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                  "knots_log_absolute_steps": knots, "state_transform": "asinh(value)",
                  "ridge_alpha_fixed": RIDGE_ALPHA, "nll_floor": EPSILON, "methods": {},
                  "scope": "Fixed statistical development variants; no target label access or target-based tuning",
                  "limitations": ["Linear-tail spline extrapolation is an assumption, not validated long-horizon transfer.",
                                  "Linear schedules use analytic instantaneous LR/derivative features; unseen schedule transfer is unverified.",
                                  "The monotone variant rules out genuine loss increases and may underfit stochastic or nonmonotone trajectories.",
                                  "No calibrated uncertainty or training-replacement savings claim."]}
    for method in ("surface_log_nll", "surface_anchored", "surface_state"):
        anchored = method == "surface_anchored"
        keys = state_keys if method == "surface_state" else []
        context_mask = np.ptp(np.vstack([_context(row, keys) for row in train]), axis=0) >= 1e-12
        x = np.vstack([_query_features(row, knots, keys, anchored, context_mask) for row in train])
        responses = [np.asarray(row["future"])-row["prefix"][-1] if anchored else
                     np.log(np.maximum(row["future"], EPSILON)/max(row["prefix"][-1], EPSILON)) for row in train]
        model = _fit_ridge(x, np.concatenate(responses)[:,None], intercept=not anchored)
        names = _feature_names(knots, keys, anchored)
        if len(names) != x.shape[1]:
            raise AssertionError("Feature-name binding mismatch")
        parameters["methods"][method] = {"fit": model, "feature_names": names, "state_keys": keys,
                                         "context_mask_before_interactions": context_mask.tolist(),
                                         "response": "nll_minus_cutoff_nll" if anchored else "log_nll_over_cutoff_nll",
                                         "log_ratio_clip": None if anchored else [-12.,12.]}
        for row in targets:
            response = _apply(model, _query_features(row, knots, keys, anchored, context_mask)).ravel()
            values = row["prefix"][-1]+response if anchored else max(row["prefix"][-1], EPSILON)*np.exp(np.clip(response,-12.,12.))
            predictions[method][row["run_id"]] = np.maximum(values, EPSILON).tolist()
    basis = _shape_basis()
    amplitudes = np.asarray([nnls(basis, row["prefix"][-1]-np.asarray(row["future"]))[0] for row in train])
    shape_model = _fit_ridge(np.vstack([_context(row) for row in train]), amplitudes)
    parameters["methods"]["surface_monotone"] = {
        "fit": shape_model, "feature_names": list(CONTEXT_NAMES), "state_keys": [],
        "shape": "degree-4 Bernstein cumulative basis j=0..3, B_j(u)=sum_{k=j+1}^4 choose(4,k)*u^k*(1-u)^(4-k)",
        "shape_basis_at_queries": basis.tolist(), "historical_nonnegative_amplitudes": amplitudes.tolist(),
        "amplitude_postprocess": "clip negative predicted amplitudes to zero; proportionally cap their sum at cutoff loss minus epsilon"}
    for row in targets:
        a = np.maximum(_apply(shape_model, _context(row)[None,:]).ravel(), 0.)
        cap = max(row["prefix"][-1]-EPSILON, 0.)
        if a.sum() > cap:
            a *= cap/a.sum()
        predictions["surface_monotone"][row["run_id"]] = np.maximum(row["prefix"][-1]-basis@a, EPSILON).tolist()
    if not all(len(v)==19 and all(math.isfinite(x) for x in v) for method in predictions.values() for v in method.values()):
        raise FloatingPointError("Nonfinite surface forecasts")
    return predictions, parameters
