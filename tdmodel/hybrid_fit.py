"""Fixed hybrids for one 20%-prefix forecast of a 1,600-step training run.

Fit only 16 completed GRU development runs. Targets may be GRU/LSTM/TCN;
there are no learned architecture coefficients and no target-cohort fitting.
Legacy curves are supplied by the caller on the same 16 fractional queries.
The predeclared primary is hybrid_primary, never selected by this module.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math

import numpy as np

VISIBLE = {"architecture", "lr", "schedule", "loss", "state"}
COMPLETE = VISIBLE | {"run_id", "seed"}
LEGACY = {"frozen_20", "pca", "recipe_800"}
RATES = (.00031, .00062, .00127, .00265)
QUERY_STEPS = list(range(400, 1601, 80))
METHODS = ("recipe_1600", "hybrid_loss", "hybrid_state", "hybrid_shrink", "hybrid_slope",
           "hybrid_legacy", "hybrid_shape", "hybrid_gated", "hybrid_primary_loss", "hybrid_primary")
PRIMARY = "hybrid_primary"
STATE_NAMES = ("adam_m_grad_cosine", "adam_m_rms", "adam_update_grad_cosine",
               "adam_update_rms", "adam_update_to_parameter_norm", "adam_v_mean",
               "grad_abs_mean", "grad_parameter_cosine", "grad_preclip_global_norm",
               "grad_recurrent_energy_fraction", "grad_rms", "grad_to_parameter_norm")
HYPER = {"early_ridge_alpha": 16., "late_ridge_alpha": 32., "early_queries": 8,
         "pca_components": 2, "constant_threshold": 1e-10, "standardized_clip": 3.,
         "prefix_scale_floor": .05, "gate_free_radius": 1., "state_free_radius": 2.,
         "correction_cap_nll": .5, "shrink_weight": .5, "state_weight": .25,
         "legacy_state_weight": .25, "primary_source_weight": .5,
         "primary_shape_weight": .5, "legacy_start_drop_cap_nll": .3}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def vector(x, n, label):
    require(isinstance(x, list) and len(x) == n and all(number(v) and v >= 0 for v in x), f"Invalid {label}")


def validate(row, complete=False):
    require(isinstance(row, dict) and set(row) == (COMPLETE if complete else VISIBLE), "Unexpected input fields")
    require(row["architecture"] in (("gru",) if complete else ("gru", "lstm", "tcn")), "Unsupported architecture")
    require(number(row["lr"]) and row["lr"] > 0 and row["schedule"] in ("flat", "cosine"), "Invalid recipe")
    vector(row["loss"], 21 if complete else 5, "loss grid")
    require(isinstance(row["state"], list) and len(row["state"]) == 4, "Expected four states")
    for state in row["state"]:
        require(isinstance(state, dict) and set(state) == set(STATE_NAMES)
                and all(number(v) for v in state.values()), "Invalid twelve-field state schema")
    if complete:
        require(isinstance(row["run_id"], str) and row["run_id"] and type(row["seed"]) is int and row["seed"] >= 0, "Invalid historical ID/seed")


def _state(row):
    return np.asarray([math.copysign(math.log1p(abs(s[k])), s[k]) for s in row["state"] for k in STATE_NAMES])


def _reference(means, lr, schedule, key="loss"):
    rows = sorted((r for r in means if r["schedule"] == schedule), key=lambda r:r["lr"])
    x = np.log([r["lr"] for r in rows]); values = np.asarray([r[key] for r in rows])
    return np.asarray([np.interp(math.log(lr), x, values[:, i]) for i in range(values.shape[1])])


def _loss_features(prefix, reference):
    d = np.asarray(prefix) - reference[:5]
    return np.r_[d[1:], d[3]-d[2], d[4]-d[3]]


def _normalization(x):
    mean, scale = x.mean(0), x.std(0)
    active = scale >= HYPER["constant_threshold"]
    return {"mean": mean.tolist(), "scale": np.where(active, scale, 1.).tolist(), "active": active.tolist()}


def _standardize(x, spec, clip):
    return np.clip((x-spec["mean"])/spec["scale"], -clip, clip) * spec["active"]


def _ridge(x, y):
    mean_x, mean_y = x.mean(0), y.mean(0)
    z = x-mean_x
    coef = np.zeros((x.shape[1], 16))
    for begin, end, alpha in ((0, 8, HYPER["early_ridge_alpha"]), (8, 16, HYPER["late_ridge_alpha"])):
        coef[:, begin:end] = z.T @ np.linalg.solve(z@z.T + alpha*np.eye(len(z)), y[:, begin:end]-mean_y[begin:end])
    return {"mean": mean_x.tolist(), "coef": coef.tolist(), "intercept": mean_y.tolist()}


def _apply(spec, x):
    return (x-spec["mean"]) @ np.asarray(spec["coef"]) + spec["intercept"]


def fit(rows):
    """Fit source mean and paired-seed deviations, never supplied legacy/targets."""
    require(isinstance(rows, list) and rows, "Development rows required")
    for row in rows:
        validate(row, True)
    require(len({r["run_id"] for r in rows}) == len(rows), "Duplicate IDs")
    require(len({(r["lr"],r["schedule"],r["seed"]) for r in rows}) == len(rows), "Duplicate recipe/seed")
    rows = sorted(rows, key=lambda r:r["run_id"])
    cells = defaultdict(list)
    for row in rows:
        cells[row["lr"],row["schedule"]].append(row)
    require(tuple(sorted({r["lr"] for r in rows})) == RATES and len(cells) == 8
            and all(len(v) == 2 for v in cells.values()), "Expected four declared rates x two schedules x two seeds")
    means = [{"lr": lr, "schedule": schedule, "loss": np.mean([r["loss"] for r in cell],0).tolist(),
              "state": np.mean([_state(r) for r in cell],0).tolist()} for (lr,schedule),cell in sorted(cells.items())]
    peers = [next(q for q in cells[r["lr"],r["schedule"]] if q["run_id"] != r["run_id"]) for r in rows]
    raw_loss = np.asarray([_loss_features(r["loss"][:5],np.asarray(q["loss"])) for r,q in zip(rows,peers)])
    raw_state = np.asarray([_state(r)-_state(q) for r,q in zip(rows,peers)])
    y = np.asarray([np.asarray(r["loss"][5:])-q["loss"][5:] for r,q in zip(rows,peers)])
    offset = np.asarray([r["loss"][4]-q["loss"][4] for r,q in zip(rows,peers)])
    loss_norm, state_norm = _normalization(raw_loss), _normalization(raw_state)
    loss = _standardize(raw_loss,loss_norm,HYPER["standardized_clip"])
    state = _standardize(raw_state,state_norm,HYPER["standardized_clip"])
    _, singular, basis = np.linalg.svd(state,full_matrices=False)
    rank = min(HYPER["pca_components"],int((singular > HYPER["constant_threshold"]).sum()))
    basis = basis[:rank]
    for component in basis:
        if component[np.argmax(abs(component))] < 0:
            component *= -1
    scores = state @ basis.T
    score_norm = _normalization(scores)
    scores = _standardize(scores,score_norm,HYPER["standardized_clip"])
    full = np.column_stack((loss,scores))
    digest = hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return {"schema_version": 1, "primary": PRIMARY, "methods": list(METHODS), "query_steps": list(QUERY_STEPS),
            "prefix_steps": [0,80,160,240,320], "state_steps": [80,160,240,320],
            "means": means, "loss_norm": loss_norm, "state_norm": state_norm,
            "pca": {"basis": basis.tolist(), "score_norm": score_norm},
            "models": {"loss": _ridge(loss,y), "state": _ridge(full,y), "anchor": _ridge(loss,y-offset[:,None])},
            "prefix_gate_scale": np.maximum(raw_loss[:,:4].std(0),HYPER["prefix_scale_floor"]).tolist(),
            "training_ids": [r["run_id"] for r in rows], "development_sha256": digest,
            "hyperparameters": dict(HYPER),
            "information": {"training": "16 GRU rows; eight recipe/schedule cells and eight paired-seed contrasts; four LR groups, with possible shared seeds across schedules",
                "mean": "Seed mean interpolated linearly in log LR separately by schedule; no architecture label learned",
                "residual": "Current minus other development seed at identical recipe; prefix-only feature normalization and two state PCs",
                "horizon_calibration": "Separate fixed ridge penalties: 16 at steps400..960,32 at1040..1600; no hyperparameter search",
                "gate": "exp(-.5*max(0,RMS standardized prefix residual-1)^2); prefix scale floor .05 NLL",
                "shape": "Legacy is already projected to fractional queries by caller; its cutoff level is estimated from first two forecast points, never from actual future observations",
                "primary": "Equal anchored-source/anchored-frozen-shape mix; .25 gated long-state-minus-loss and .25 gated legacy-PCA-minus-frozen shape corrections",
                "ablation": "hybrid_primary_loss removes both state terms; source-only loss methods never use legacy PCA or target state",
                "limits": "No target architecture labels in fit, no target-cohort adaptation, no calibrated uncertainty, no demonstrated transfer or novelty"}}


def _gate(values, radius):
    rms = float(np.linalg.norm(values)/np.sqrt(max(1,len(values))))
    return math.exp(-.5*max(0.,rms-radius)**2) if math.isfinite(rms) else 0.


def _legacy_shape(curve, latest, cap):
    curve = np.asarray(curve)
    # Estimate the preceding 20% value by extending the 25%-30% forecast slope.
    implied_cutoff = curve[0] + float(np.clip(curve[0]-curve[1],-cap,cap))
    return latest + curve-implied_cutoff


def predict(model, visible, legacy):
    """One independent target prefix and precomputed legacy curves only."""
    require(model["schema_version"] == 1, "Unsupported fitted bundle")
    validate(visible)
    require(isinstance(legacy,dict) and set(legacy) == LEGACY, "Expected exactly three legacy curves")
    for key,values in legacy.items():
        vector(values,16,f"legacy {key}")
    rates = [r["lr"] for r in model["means"]]
    require(min(rates) <= visible["lr"] <= max(rates), "Target LR outside development support")
    h = model["hyperparameters"]
    ref = _reference(model["means"],visible["lr"],visible["schedule"])
    raw_loss = _loss_features(visible["loss"],ref)
    raw_state = _state(visible)-_reference(model["means"],visible["lr"],visible["schedule"],"state")
    loss = _standardize(raw_loss,model["loss_norm"],h["standardized_clip"])
    state = _standardize(raw_state,model["state_norm"],h["standardized_clip"])
    basis = np.asarray(model["pca"]["basis"])
    scores = state @ basis.T if basis.size else np.empty(0)
    scores = _standardize(scores,model["pca"]["score_norm"],h["standardized_clip"])
    cap = h["correction_cap_nll"]
    dl = np.clip(_apply(model["models"]["loss"],loss),-cap,cap)
    ds = np.clip(_apply(model["models"]["state"],np.r_[loss,scores]),-cap,cap)
    da = np.clip(_apply(model["models"]["anchor"],loss),-cap,cap)
    gate = _gate(raw_loss[:4]/model["prefix_gate_scale"],h["gate_free_radius"])
    active = np.asarray(model["state_norm"]["active"])
    state_support = _gate(((raw_state-model["state_norm"]["mean"])/model["state_norm"]["scale"])[active],h["state_free_radius"])
    state_gate = gate*state_support
    anchor = visible["loss"][-1]+ref[5:]-ref[4]
    slope = anchor+gate*da
    frozen_shape = _legacy_shape(legacy["frozen_20"],visible["loss"][-1],h["legacy_start_drop_cap_nll"])
    pca_shape = _legacy_shape(legacy["pca"],visible["loss"][-1],h["legacy_start_drop_cap_nll"])
    primary_loss = h["primary_source_weight"]*slope+h["primary_shape_weight"]*frozen_shape
    primary = primary_loss+h["state_weight"]*state_gate*np.clip(ds-dl,-cap,cap)+h["legacy_state_weight"]*state_gate*np.clip(pca_shape-frozen_shape,-cap,cap)
    result = {"recipe_1600": ref[5:], "hybrid_loss": ref[5:]+dl, "hybrid_state": ref[5:]+ds,
              "hybrid_shrink": ref[5:]+h["shrink_weight"]*state_gate*ds,
              "hybrid_slope": slope, "hybrid_legacy": ref[5:]+np.clip(np.asarray(legacy["pca"])-legacy["recipe_800"],-cap,cap),
              "hybrid_shape": pca_shape, "hybrid_gated": state_gate*(ref[5:]+ds)+(1-state_gate)*slope,
              "hybrid_primary_loss": primary_loss, "hybrid_primary": primary}
    require(all(np.asarray(v).shape == (16,) and np.isfinite(v).all() for v in result.values()), "Nonfinite forecast")
    return {name:np.maximum(result[name],0.).tolist() for name in METHODS}
