"""Deterministic training-only response laws for longer planned horizons.

Primary hypothesis: law_schedule_power. All laws forecast absolute effective
training exposure, not fraction-of-budget lookup. Target labels are forbidden.
The prefix-only phase correction is independent for every requested target.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

PRIMARY = "law_schedule_power"
METHODS = ("law_step_power", "law_lr_integral", PRIMARY, "law_rate_tail")
BASE_KEYS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed", "prefix", "state"}
FRACTIONS = np.r_[0., .01, .025, .05, np.arange(2, 21) / 20]
PHASE_GRID = np.exp(np.linspace(math.log(.5), math.log(2.), 29))


def validate(rows, training):
    ids = set()
    for row in rows:
        if set(row) != BASE_KEYS | ({"future"} if training else set()):
            raise ValueError("Training/target fields must match exactly; targets cannot contain future")
        if not isinstance(row["run_id"], str) or not row["run_id"] or row["run_id"] in ids:
            raise ValueError("Expected unique nonempty run IDs")
        ids.add(row["run_id"])
        if (type(row["steps"]) is not int or row["steps"] < 200 or row["steps"] % 200
                or row["schedule"] not in ("flat", "cosine", "linear")):
            raise ValueError("Expected a multiple-of-200 horizon and supported schedule")
        for key in ("lr", "wd"):
            if type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0 or (key == "lr" and row[key] == 0):
                raise ValueError("Invalid learning rate or weight decay")
        for key, count in (("prefix", 4),) + ((("future", 19),) if training else ()):
            if len(row[key]) != count or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in row[key]):
                raise ValueError(f"Invalid {key} loss vector")
        if not isinstance(row["state"], dict):
            raise ValueError("State must be a dictionary; these laws do not read its values")


def schedule(row):
    t = np.arange(1, row["steps"] + 1, dtype=float) / row["steps"]
    z = (t - .05) / .95
    decay = np.ones_like(t)
    if row["schedule"] == "cosine":
        decay = .1 + .45 * (1 + np.cos(np.pi * z))
    elif row["schedule"] == "linear":
        decay = 1 - .9 * z
    return np.where(t <= .05, t / .05, decay) * row["lr"]


def prepare(rows, reference_lr):
    n, maximum = len(rows), max(r["steps"] for r in rows)
    rates = np.zeros((n, maximum + 1), dtype=float)
    positions = np.asarray([np.rint(FRACTIONS * r["steps"]).astype(int) for r in rows])
    for i, row in enumerate(rows):
        rates[i, 1:row["steps"] + 1] = schedule(row) / reference_lr
    current = rates[np.arange(n)[:, None], positions]
    return {"rates": rates, "positions": positions, "current": current,
            "lr_ratio": np.asarray([r["lr"] / reference_lr for r in rows])[:, None],
            "wd": np.asarray([r["wd"] for r in rows])[:, None]}


def exposure(data, exponent, raw=False):
    if raw:
        return data["positions"] * data["lr_ratio"] ** exponent
    accumulated = np.cumsum(data["rates"] ** exponent, axis=1)
    return accumulated[np.arange(len(accumulated))[:, None], data["positions"]]


def response(coefficients, age, current, wd, extended=False):
    floor, amplitude, tau, alpha, _, wd_coef = coefficients[:6]
    hill = amplitude / (1 + (np.maximum(age, 0) / tau) ** alpha)
    prediction = floor + hill + wd_coef * wd * (1 - np.exp(-age / 100))
    if extended:
        late_amp, late_power, rate_coef = coefficients[6:]
        prediction += late_amp * (1 + age / 100) ** (-late_power)
        prediction += rate_coef * current * (1 - np.exp(-age / 30))
    return prediction


def fit_law(data, labels, *, raw=False, extended=False, fixed_exponent=None, tail_weight=False):
    # Bounds allow a rapid initial transition and power-law late improvement.
    lower = [0., .05, .2, .15, .15, -1.]
    upper = [6., 8., 500., 5., 2., 1.]
    initial = [2.2, 3.4, 35., 1.5, .8, 0.]
    if extended:
        lower += [0., .05, -.15]
        upper += [2., 2., .15]
        initial += [.3, .4, 0.]
    # Every complete run has the same query count and contributes equal weight.
    weights = np.ones_like(labels)
    if tail_weight:
        weights[:, 4:] = np.sqrt(2.)
    cache = {}

    def objective(coefficients):
        exponent = coefficients[4] if fixed_exponent is None else fixed_exponent
        if cache.get("exponent") != exponent:
            cache["exponent"] = exponent
            cache["age"] = exposure(data, exponent, raw)
        prediction = response(coefficients, cache["age"], data["current"], data["wd"], extended)
        residual = ((prediction - labels) * weights).ravel()
        # Small, fixed shrinkage on the non-size nuisance coefficients.
        penalty = [.05 * coefficients[5]] + ([.1 * coefficients[-1]] if extended else [])
        return np.r_[residual, penalty]

    result = least_squares(objective, initial, bounds=(lower, upper), x_scale="jac",
                           max_nfev=200, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    coefficients = result.x.copy()
    if fixed_exponent is not None:
        coefficients[4] = fixed_exponent
    return {"coefficients": coefficients.tolist(), "raw_steps": raw, "extended": extended,
            "tail_weight": tail_weight, "fixed_lr_exponent": fixed_exponent,
            "cost": float(result.cost), "evaluations": int(result.nfev),
            "converged": bool(result.success), "termination": str(result.message),
            "near_bound_indices": [i for i, value in enumerate(coefficients)
                                   if min(abs(value - lower[i]), abs(value - upper[i])) < 1e-5],
            "bounds": [lower, upper], "initial": initial}


def evaluate_law(law, data, phase=1.):
    coefficients = law["coefficients"]
    age = exposure(data, coefficients[4], law["raw_steps"]) * phase
    return response(coefficients, age, data["current"], data["wd"], law["extended"]), age


def calibrate(row, data, evaluator):
    """One target's four permitted losses fit a bounded phase correction only."""
    base, _ = evaluator(1.)
    offset = row["prefix"][0] - float(base[0, 0])
    best = None
    for phase in PHASE_GRID:
        prediction, age = evaluator(float(phase))
        corrected = prediction + offset * np.exp(-age / 30)
        error = np.mean((corrected[0, 1:4] - np.asarray(row["prefix"][1:])) ** 2)
        score = float(error + .001 * math.log(phase) ** 2)
        if best is None or score < best[0]:
            best = (score, phase, corrected)
    score, phase, corrected = best
    result = np.maximum(corrected[0, 4:], 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite analytic forecast")
    return result.tolist(), {"phase": float(phase), "initial_loss_offset": float(offset),
                             "prefix_only_objective": score}


def forecast(train, targets):
    """Return method/run forecasts and JSON-safe complete fit provenance.

    Fitting is a pure function of train. Target rows never change reference LR,
    coefficients or each other's calibration. State summaries are intentionally
    unused; these are complementary history/schedule laws, not state models.
    """
    if not train:
        raise ValueError("Historical training runs are required")
    validate(train, True)
    validate(targets, False)
    train = sorted(train, key=lambda row: row["run_id"])
    if {r["run_id"] for r in train} & {r["run_id"] for r in targets}:
        raise ValueError("Training and target run IDs overlap")
    reference_lr = float(np.median([r["lr"] for r in train]))
    data = prepare(train, reference_lr)
    labels = np.asarray([r["prefix"] + r["future"] for r in train])
    laws = {"law_step_power": fit_law(data, labels, raw=True),
            "law_lr_integral": fit_law(data, labels),
            PRIMARY: fit_law(data, labels, extended=True)}
    rates = sorted({r["lr"] for r in train})
    local = []
    for rate in rates:
        subset = [r for r in train if r["lr"] == rate]
        local.append(fit_law(prepare(subset, reference_lr), np.asarray([r["prefix"] + r["future"] for r in subset]),
                             fixed_exponent=laws["law_lr_integral"]["coefficients"][4], tail_weight=True))
    parameters = {"schema_version": 1, "primary": PRIMARY, "training_run_ids": [r["run_id"] for r in train],
                  "reference_lr": reference_lr, "query_fractions": FRACTIONS[4:].tolist(),
                  "coefficient_names": ["floor", "amplitude", "tau", "power", "lr_exponent", "wd_coefficient",
                                        "late_amplitude", "late_power", "current_lr_coefficient"],
                  "laws": laws, "rate_tail": {"rates": rates, "laws": local, "interpolation": "linear in log LR; clamp outside historical rate support"},
                  "calibration": {"phase_grid": PHASE_GRID.tolist(), "log_phase_penalty": .001,
                                  "initial_offset_decay_age": 30., "uses": "four target-prefix values only"},
                  "units": "validation nats/byte", "state_features_used": False,
                  "fit_settings": {"solver": "scipy least_squares", "max_nfev": 200, "tolerances": 1e-8,
                                   "nuisance_shrinkage": [.05, .1], "rate_tail_future_weight": 2.,
                                   "wd_age_scale": 100., "late_age_scale": 100., "rate_onset_age_scale": 30.,
                                   "x_scale": "jac", "forecast_lower_bound": 0.,
                                   "future_grid": "10..100% every5%", "schedule": "discrete linear warmup through5%, then flat or cosine/linear to0.1"},
                  "target_calibration": {}, "scope": "Empirical extrapolation hypotheses; no uncertainty calibration or guarantee outside historical horizons"}
    predictions = {method: {} for method in METHODS}
    for row in targets:
        target_data = prepare([row], reference_lr)
        parameters["target_calibration"][row["run_id"]] = {}
        for method, law in laws.items():
            prediction, calibration = calibrate(row, target_data, lambda phase, law=law: evaluate_law(law, target_data, phase))
            predictions[method][row["run_id"]] = prediction
            parameters["target_calibration"][row["run_id"]][method] = calibration

        def local_response(phase):
            responses = [evaluate_law(law, target_data, phase)[0][0] for law in local]
            interpolated = np.asarray([np.interp(math.log(row["lr"]), np.log(rates), [r[j] for r in responses]) for j in range(23)])
            age = exposure(target_data, laws["law_lr_integral"]["coefficients"][4]) * phase
            return interpolated[None, :], age

        prediction, calibration = calibrate(row, target_data, local_response)
        predictions["law_rate_tail"][row["run_id"]] = prediction
        parameters["target_calibration"][row["run_id"]]["law_rate_tail"] = calibration
    return predictions, parameters
