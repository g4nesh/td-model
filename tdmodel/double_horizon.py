"""Fixed exploratory transfer from 1,600-step means to exactly 3,200 steps.

Source means have 21 losses at 0:80:1600. A single target supplies five losses
at 0:160:640; predictions are at 800:160:3200. Interpolation is linear in log
peak LR within a schedule, never in architecture. No target peers or future
labels are accepted, and the four state records are validated but ignored.

Methods compare equal-fraction transfer, a cutoff offset (constant or 640/t
decay), and physical-step reuse with flat or bounded log-time tails. The tail
uses the median pairwise slope over the last eight donor points; its change per
doubling is capped to [-0.25,+0.10] NLL. The LR-clock heuristic uses the known
5% linear warmup and cosine floor 0.1 (or flat LR), matching the training recipe.
It is a schedule-exposure hypothesis, not an identified training law.

The fixed blend is 1/2 fractional-decay + 1/4 physical-flat + 1/4 physical-log.
No coefficients, caps or mixture weights are selected using target outcomes.
All outputs are floored at zero and saturate only at float64's finite maximum.
"""
from __future__ import annotations

import math
import numpy as np

from .transition_state import ADAM_FEATURES, GRAD_FEATURES

METHODS = ("doubled_fractional", "doubled_fractional_anchor", "doubled_fractional_decay",
           "doubled_physical_flat", "doubled_physical_log", "doubled_lr_clock", "doubled_blend")
SOURCE_STEPS = np.arange(0., 1601., 80.)
PREFIX_STEPS = np.arange(0., 641., 160.)
QUERY_STEPS = np.arange(800., 3201., 160.)
TAIL_POINTS = 8
TAIL_CHANGE_PER_DOUBLING = (-.25, .10)
STATE_KEYS = set(GRAD_FEATURES+ADAM_FEATURES)
MAX_FINITE = np.finfo(float).max


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _loss(value, size):
    _require(isinstance(value, list) and len(value) == size
             and all(_number(v) and v >= 0 for v in value), f"Expected {size} finite nonnegative losses")


def _interpolate(x, values, requested):
    """Convex interpolation without a large y-difference divided by tiny dx."""
    x, values = np.asarray(x, dtype=float), np.asarray(values, dtype=float)
    requested = np.asarray(requested, dtype=float)
    left = np.clip(np.searchsorted(x, requested, side="right")-1, 0, len(x)-2)
    weight = np.clip((requested-x[left])/(x[left+1]-x[left]), 0., 1.)
    # The source loss is nonnegative. Convex weights avoid subtraction overflow.
    with np.errstate(over="ignore"):
        result = (1-weight)*values[left]+weight*values[left+1]
    return np.minimum(result, MAX_FINITE)


def _clock(steps, horizon, schedule):
    """Cumulative scheduled LR divided by peak LR, using exact update indices."""
    warmup = horizon//20
    updates = np.arange(1., horizon+1.)
    factors = np.ones(horizon)
    factors[:warmup] = updates[:warmup]/warmup
    if schedule == "cosine":
        progress = (updates[warmup:]-warmup)/(horizon-warmup)
        factors[warmup:] = .1+.9*(1+np.cos(np.pi*progress))/2
    cumulative = np.r_[0., np.cumsum(factors)]
    return cumulative[np.asarray(steps, dtype=int)]


def _tail(curve, coordinates, requested, flat=False):
    result = _interpolate(coordinates, curve, requested)
    outside = requested > coordinates[-1]
    if flat or not np.any(outside):
        return result
    x, y = np.log(coordinates[-TAIL_POINTS:]), curve[-TAIL_POINTS:]
    low, high = np.asarray(TAIL_CHANGE_PER_DOUBLING)/math.log(2.)
    slopes = []
    with np.errstate(over="ignore"):
        for i in range(len(x)):
            for j in range(i+1, len(x)):
                slopes.append(np.clip((y[j]-y[i])/(x[j]-x[i]), low, high))
    slope = float(np.median(slopes))
    change = np.clip(slope*np.log(requested[outside]/coordinates[-1]),
                     TAIL_CHANGE_PER_DOUBLING[0], TAIL_CHANGE_PER_DOUBLING[1])
    with np.errstate(over="ignore"):
        result[outside] = np.clip(curve[-1]+change, 0., MAX_FINITE)
    return result


def _offset(curve, difference, decay):
    with np.errstate(over="ignore"):
        return np.clip(curve+difference*decay, 0., MAX_FINITE)


def predict(means, visible):
    """Return seven fixed 16-query forecasts from one 640-step observation.

    Means must cover both schedules at the same 2, 4 or 6 distinct peak LRs.
    Target LR must be bracketed by those means. Architecture routes validation
    only; identical visible numbers produce identical forecasts across models.
    """
    _require(isinstance(visible, dict) and set(visible) == {"architecture", "lr", "schedule", "loss", "state"},
             "Visible input must contain only architecture, lr, schedule, loss and state")
    _require(visible["architecture"] in ("gru", "lstm", "tcn"), "Unsupported architecture")
    _require(visible["schedule"] in ("flat", "cosine") and _number(visible["lr"]) and visible["lr"] > 0,
             "Invalid target recipe")
    _loss(visible["loss"], 5)
    _require(isinstance(visible["state"], list) and len(visible["state"]) == 4,
             "Expected four state records at 160/320/480/640")
    for state in visible["state"]:
        _require(isinstance(state, dict) and set(state) == STATE_KEYS
                 and all(_number(v) for v in state.values()), "Invalid twelve-field state record")
    _require(isinstance(means, list) and len(means) in (4, 8, 12), "Expected 2, 4 or 6 source LRs per schedule")
    cells = {}
    for row in means:
        _require(isinstance(row, dict) and set(row) == {"lr", "schedule", "loss"}, "Unexpected mean fields")
        _require(_number(row["lr"]) and row["lr"] > 0 and row["schedule"] in ("flat", "cosine"), "Invalid source recipe")
        _loss(row["loss"], 21)
        key = row["lr"], row["schedule"]
        _require(key not in cells, "Duplicate source LR/schedule mean")
        cells[key] = row["loss"]
    rates = sorted({key[0] for key in cells})
    _require(len(rates) in (2,4,6) and set(cells) == {(r,s) for r in rates for s in ("flat", "cosine")},
             "Source schedules must have identical complete LR support")
    _require(rates[0] <= visible["lr"] <= rates[-1], "Target LR is outside donor support")
    values = np.asarray([cells[rate, visible["schedule"]] for rate in rates])
    curve = np.array([_interpolate(np.log(rates), values[:, i], math.log(visible["lr"])).item() for i in range(21)])
    last = visible["loss"][-1]
    decay = 640./QUERY_STEPS
    fractional = curve[5:].copy()
    fractional_anchor = _offset(fractional, last-curve[4], 1.)
    fractional_decay = _offset(fractional, last-curve[4], decay)
    physical_difference = last-curve[8]  # actual source step 640, not fraction 20%
    physical_flat = _offset(_tail(curve, SOURCE_STEPS, QUERY_STEPS, flat=True), physical_difference, decay)
    physical_log = _offset(_tail(curve, SOURCE_STEPS, QUERY_STEPS), physical_difference, decay)
    source_clock = _clock(SOURCE_STEPS, 1600, visible["schedule"])
    target_clock = _clock(np.r_[640., QUERY_STEPS], 3200, visible["schedule"])
    clock_cutoff = _interpolate(source_clock, curve, target_clock[0]).item()
    clock_forecast = _offset(_tail(curve, source_clock, target_clock[1:]), last-clock_cutoff, decay)
    with np.errstate(over="ignore"):
        blend = .5*fractional_decay+.25*physical_flat+.25*physical_log
    outputs = (fractional, fractional_anchor, fractional_decay, physical_flat,
               physical_log, clock_forecast, np.minimum(blend, MAX_FINITE))
    result = {name: np.maximum(values, 0.).tolist() for name, values in zip(METHODS, outputs)}
    _require(all(len(values) == 16 and all(_number(v) and v >= 0 for v in values) for values in result.values()),
             "Nonfinite derived forecast")
    return result
