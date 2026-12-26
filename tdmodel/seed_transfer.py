"""Conservative single-prefix corrections learned from historical seed gaps.

Two paired runs supply training differences. Prediction requires only one run.
Applying an 800-step residual relationship at a longer horizon is an unverified
transfer assumption, not a calibrated noise model or training replacement.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math

import numpy as np


VISIBLE = {"steps", "lr", "wd", "prefix", "schedule", "state"}
RIDGE = .5
DAMPING = .25
DEPARTURE_CAP = 2.
GAP_CAP = 2.
ARMS = {"paired_scalar": ("prefix",), "paired_state": ("prefix", "loss", "update")}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _vector(v, n):
    _check(isinstance(v, list) and len(v) == n and all(_number(x) and x >= 0 for x in v), "Invalid loss vector")


def _visible(r):
    _check(type(r["steps"]) is int and r["steps"] >= 800, "Expected a horizon at least 800 steps")
    _check(r["schedule"] in ("flat", "cosine"), "Seed transfer supports flat/cosine only")
    _check(_number(r["lr"]) and r["lr"] > 0 and _number(r["wd"]) and r["wd"] >= 0, "Invalid LR/WD")
    _vector(r["prefix"], 4)
    _check(isinstance(r["state"], dict) and r["state"] and all(
        isinstance(k, str) and k.startswith(("loss_", "grad_", "adam_")) and _number(v)
        for k, v in r["state"].items()), "Invalid state summaries")


def _rms(x):
    maximum = np.max(abs(x), axis=0)
    safe = np.where(maximum == 0, 1., maximum)
    return safe*np.sqrt(np.mean((x/safe)**2, axis=0))


def _blocks(row, fields):
    return {"prefix": np.asarray(row["prefix"], dtype=float),
            **{name: np.array([row["state"][k] for k in keys], dtype=float) for name, keys in fields.items()}}


def fit(rows):
    """Fit four fixed no-intercept ridge models on 40 completed source rows."""
    _check(isinstance(rows, list) and len(rows) == 40, "Expected 40 completed 800-step source runs")
    groups, ids, state_keys, recipes, config_recipes = defaultdict(list), set(), None, {}, {}
    for r in rows:
        _visible(r)
        _check(r["steps"] == 800 and r.get("status") == "completed", "Only completed 800-step outcomes may fit")
        _check(isinstance(r.get("run_id"), str) and r["run_id"] and r["run_id"] not in ids, "Invalid or duplicate run ID")
        _check(isinstance(r.get("recipe"), str) and r["recipe"] and type(r.get("seed")) is int, "Invalid recipe/seed")
        ids.add(r["run_id"])
        _vector(r["future"], 19)
        keys = sorted(r["state"])
        _check(state_keys is None or state_keys == keys, "Inconsistent state schema")
        state_keys = keys
        config = r["lr"], r["wd"]
        _check(recipes.setdefault(r["recipe"], config) == config and
               config_recipes.setdefault(config, r["recipe"]) == r["recipe"], "Recipe/config mismatch")
        groups[r["recipe"], r["schedule"]].append(r)
    _check(len(recipes) == 10 and set(groups) == {(r, s) for r in recipes for s in ("flat", "cosine")}, "Incomplete recipe/schedule grid")
    fields = {"loss": [k for k in state_keys if k.startswith("loss_") and k != "loss_mean"],
              "update": [k for k in state_keys if k.startswith(("grad_", "adam_"))]}
    _check(all(fields.values()), "Nonduplicated loss and gradient/Adam summaries are required")
    for recipe in recipes:
        a, b = groups[recipe, "flat"], groups[recipe, "cosine"]
        _check(len(a) == len(b) == 2 and len({r["seed"] for r in a}) == 2 and
               {r["seed"] for r in a} == {r["seed"] for r in b}, "Expected the same two seeds across schedules")
    result = {"schema_version": 1, "source_steps": 800, "training_run_ids": sorted(ids),
              "state_keys": state_keys, "fields": fields, "excluded_state": ["loss_mean"],
              "settings": {"ridge_per_pair": RIDGE, "damping": DAMPING,
                           "departure_cap_rms": DEPARTURE_CAP, "correction_cap_gap_rms": GAP_CAP,
                           "intercept": False, "normalization": "paired training RMS per column, then divide by sqrt(block width)",
                           "reference": "within-schedule historical seed means; log-LR interpolation with clipped edges; linear WD interpolation with clipped edges"},
              "scope": "Single-run prefix relative to historical mean context; 800-to-longer-horizon residual transfer is unverified. No companion run, horizon rescaling, tuning or uncertainty calibration.",
              "schedules": {}}
    for schedule in ("flat", "cosine"):
        diffs, targets, references, pairs = [], [], [], []
        for recipe in sorted(recipes):
            low, high = sorted(groups[recipe, schedule], key=lambda r:r["seed"])
            lb, hb = _blocks(low, fields), _blocks(high, fields)
            diffs.append({k: hb[k]-lb[k] for k in lb})
            targets.append(np.array(high["future"])-low["future"])
            references.append({"lr": low["lr"], "wd": low["wd"],
                               "blocks": {k: ((lb[k]+hb[k])/2).tolist() for k in lb}})
            pairs.append([low["run_id"], high["run_id"]])
        y, models = np.array(targets), {}
        for method, names in ARMS.items():
            matrices, transforms = [], {}
            for name in names:
                x = np.array([r[name] for r in diffs])
                rms = _rms(x)
                rms[rms == 0] = 1.
                transforms[name] = {"rms": rms.tolist(), "width": x.shape[1]}
                matrices.append(x/rms/np.sqrt(x.shape[1]))
            z = np.concatenate(matrices, axis=1)
            weights = np.linalg.solve(z.T@z + len(y)*RIDGE*np.eye(z.shape[1]), z.T@y)
            _check(np.isfinite(weights).all(), "Nonfinite fitted coefficients")
            models[method] = {"weights": weights.tolist(), "transforms": transforms}
        result["schedules"][schedule] = {"references": references, "pairs": pairs,
                                          "gap_rms": _rms(y).tolist(), "models": models}
    selected = [{k:r[k] for k in (*sorted(VISIBLE), "run_id", "recipe", "seed", "future")} for r in sorted(rows,key=lambda r:r["run_id"])]
    result["training_content_sha256"] = hashlib.sha256(json.dumps(selected,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return result


def _reference(references, lr, wd, name):
    decays = sorted({r["wd"] for r in references})
    by_decay = []
    for decay in decays:
        rows = sorted((r for r in references if r["wd"] == decay), key=lambda r:r["lr"])
        rates = np.log([r["lr"] for r in rows])
        values = np.array([r["blocks"][name] for r in rows])
        by_decay.append([np.interp(math.log(lr), rates, values[:,j]) for j in range(values.shape[1])])
    matrix = np.array(by_decay)
    return np.array([np.interp(wd, decays, matrix[:,j]) for j in range(matrix.shape[1])])


def corrections(model, visible):
    """Return two 19-point corrections from exactly one visible prefix."""
    _check(isinstance(visible, dict) and set(visible) == VISIBLE, "Only the single-run visible fields are permitted")
    _visible(visible)
    _check(model.get("schema_version") == 1 and sorted(visible["state"]) == model["state_keys"], "Model/state schema mismatch")
    setting = model["settings"]
    schedule = model["schedules"][visible["schedule"]]
    blocks = _blocks(visible, model["fields"])
    deviations = {k:v-_reference(schedule["references"],visible["lr"],visible["wd"],k) for k,v in blocks.items()}
    result = {}
    for method, names in ARMS.items():
        arm = schedule["models"][method]
        x = np.concatenate([np.clip(deviations[name]/arm["transforms"][name]["rms"],
                                    -setting["departure_cap_rms"], setting["departure_cap_rms"])
                            /np.sqrt(arm["transforms"][name]["width"]) for name in names])
        raw = x@np.array(arm["weights"])
        cap = setting["correction_cap_gap_rms"]*np.array(schedule["gap_rms"])
        value = setting["damping"]*np.clip(raw,-cap,cap)
        _check(value.shape == (19,) and np.isfinite(value).all(), "Invalid seed-transfer correction")
        result[method] = value.tolist()
    return result
