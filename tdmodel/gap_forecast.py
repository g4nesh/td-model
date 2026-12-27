"""Fixed historical gap-aware endpoint forecasts; no target fitting or Torch.

Public API: fit(), predict(model, x), historical_diagnostics(). Input x has
exactly steps/lr/schedule/parameters/train_bytes/train/validation. Both loss
lists contain five dropout-free observations through 20%. Historical train
measurements exist only at 20/100%; earlier new train observations are unused.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HISTORY = Path(__file__).resolve().parents[1]/"reports/transfer-cost-2026-12-27"
FILES = ("gap.json", "replay-data.json", "plan.json", "freeze.json")
INPUT_KEYS = {"steps", "lr", "schedule", "parameters", "train_bytes", "train", "validation"}
BASE = ("validation_cutoff", "validation_recent_gain", "validation_early_gain", "validation_curvature", "log_lr", "cosine", "log_steps")
EXPOSURE = ("log_exposure", "log_capacity_per_byte", "log_updates_per_parameter")
ENSEMBLE = ("gap_schedule", "gap_ratio", "gap_power", "gap_exposure_scaled", "gap_ridge")
VARIANTS = ("full", "no_exposure", "no_speed")
METHODS = ("gap_retention", "gap_schedule", "gap_ratio", "gap_power", "gap_exposure_scaled", "gap_ridge",
           "gap_ridge_no_exposure", "gap_ridge_no_speed", "gap_ridge_strong", "gap_ensemble",
           "validation_persistence", "validation_schedule", "validation_ridge", "validation_ridge_no_exposure",
           "validation_ridge_no_speed", "validation_ridge_strong")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _input(x):
    _check(isinstance(x, dict) and set(x) == INPUT_KEYS, "Input must have exactly the seven declared fields")
    _check(type(x["steps"]) is int and x["steps"] > 0 and x["steps"] % 20 == 0, "Invalid planned steps")
    _check(type(x["parameters"]) is int and x["parameters"] > 0 and type(x["train_bytes"]) is int and x["train_bytes"] > 0, "Invalid model/data size")
    _check(_finite(x["lr"]) and x["lr"] > 0 and x["schedule"] in ("flat", "cosine"), "Invalid training recipe")
    for key in ("train", "validation"):
        _check(isinstance(x[key], list) and len(x[key]) == 5 and all(_finite(v) and v >= 0 for v in x[key]), "Expected five finite nonnegative losses")
    return dict(steps=x["steps"], lr=x["lr"], schedule=x["schedule"], parameters=x["parameters"], train_bytes=x["train_bytes"],
                train_cutoff=float(x["train"][-1]), validation=list(x["validation"]))


def _features(x):
    v = x["validation"]
    exposure = x["steps"]*512/x["train_bytes"]
    return dict(validation_cutoff=v[-1], validation_recent_gain=v[2]-v[4], validation_early_gain=v[1]-v[2],
                validation_curvature=(v[2]-v[3])-(v[3]-v[4]), log_lr=math.log(x["lr"]), cosine=float(x["schedule"] == "cosine"),
                log_steps=math.log(x["steps"]), gap_cutoff=v[-1]-x["train_cutoff"],
                log_exposure=math.log1p(exposure), log_capacity_per_byte=math.log1p(x["parameters"]/x["train_bytes"]),
                log_updates_per_parameter=math.log1p(x["steps"]*.2*512/x["parameters"]))


def _names(variant, gap=False):
    names = [key for key in BASE if variant != "no_speed" or key not in BASE[1:4]]
    if variant != "no_exposure":
        names += list(EXPOSURE)
    if gap:
        names += ["gap_cutoff"]
    return names


def _ridge(records, names, targets, alpha):
    raw = np.array([[_features(r["x"])[k] for k in names] for r in records], dtype=float)
    mean = raw.mean(axis=0)
    # A fixed scale floor prevents almost-constant historical parameter counts
    # from creating enormous standardized extrapolations on smaller models.
    scale = np.maximum(raw.std(axis=0), [.25 if k.startswith("log_") else .05 for k in names])
    x = np.column_stack([np.ones(len(raw)), np.clip((raw-mean)/scale, -4., 4.)])
    y = np.array(targets, dtype=float).reshape(len(records), -1)
    penalty = np.diag([0., *([alpha]*len(names))])
    coef = np.linalg.solve(x.T@x+penalty, x.T@y)
    return dict(features=list(names), mean=mean.tolist(), scale=scale.tolist(), coefficients=coef.tolist(), ridge_alpha=alpha, z_clip=4.)


def _apply(spec, features):
    z = np.array([(features[k]-m)/s for k, m, s in zip(spec["features"], spec["mean"], spec["scale"])])
    return np.r_[1., np.clip(z, -spec["z_clip"], spec["z_clip"])]@np.array(spec["coefficients"])


def _load_history():
    raw = {name: (HISTORY/name).read_bytes() for name in FILES}
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in raw.items()}
    gap, replay, plan, freeze = [json.loads(raw[name]) for name in FILES]
    ids = set(gap["runs"])
    _check(len(ids) == 24 and ids == set(plan["rows"]) == set(replay["truth"]) == set(replay["issued"]["visible"]), "Historical 24-run coverage differs")
    _check(plan["freeze"] == hashes["freeze.json"] and replay["issued"]["freeze"] == hashes["freeze.json"], "Historical freeze binding differs")
    groups = {rid: p for p, members in replay["issued"]["panels"].items() for rid in members}
    _check(set(groups) == ids and len(set(groups.values())) == 4, "Historical panel coverage differs")
    records = []
    for rid in sorted(ids):
        row, observed = plan["rows"][rid], replay["issued"]["visible"][rid]
        a, b = gap["runs"][rid]["prefix"], gap["runs"][rid]["final"]
        _check(a["step"] == row["steps"]//5 and b["step"] == row["steps"] and a["primary"] == observed["loss"][-1]
               and b["primary"] == replay["truth"][rid][-1], "Historical measurement alignment differs")
        for measurement in (a, b):
            _check(all(_finite(measurement[k]) and measurement[k] >= 0 for k in ("train", "validation")), "Invalid historical measured loss")
            _check(abs(measurement["validation"]-measurement["train"]-measurement["gap"]) < 1e-10, "Historical gap differs")
        # Preserve observed primary validation differences. Only the 20% dense
        # level is known; this offset is a proxy, not five dense observations.
        shift = a["validation"]-observed["loss"][-1]
        x = dict(steps=row["steps"], lr=row["lr"], schedule=row["schedule"],
                 parameters=freeze["architectures"][row["architecture"]]["parameters"],
                 train_bytes=freeze["corpora"][row["dataset"]]["split_bytes"]["train"],
                 train_cutoff=a["train"], validation=[v+shift for v in observed["loss"]])
        records.append(dict(run_id=rid, group=groups[rid], x=x, train_end=b["train"], validation_end=b["validation"],
                            train_gain=a["train"]-b["train"], validation_gain=a["validation"]-b["validation"],
                            gap_growth=b["gap"]-a["gap"]))
    return records, hashes


def _fit(records, hashes):
    _check(len(records) >= 4, "Need at least four historical records")
    train_target = [[r["train_gain"]] for r in records]
    val_target = [[r["validation_gain"]] for r in records]
    joint_target = [[r["train_gain"], r["gap_growth"]] for r in records]
    fitted = {"train_gain": _ridge(records, _names("full"), train_target, 10.)}
    for variant in VARIANTS:
        fitted["validation_"+variant] = _ridge(records, _names(variant), val_target, 10.)
        fitted["joint_"+variant] = _ridge(records, _names(variant, gap=True), joint_target, 10.)
    fitted["validation_strong"] = _ridge(records, _names("full"), val_target, 100.)
    fitted["joint_strong"] = _ridge(records, _names("full", gap=True), joint_target, 100.)
    power_names = ["log_exposure", "log_capacity_per_byte", "log_lr", "cosine", "gap_cutoff"]
    fitted["power"] = _ridge(records, power_names, [[math.log(max(0., r["gap_growth"])+.01)] for r in records], 10.)
    schedules = {}
    for schedule in ("flat", "cosine"):
        rows = [r for r in records if r["x"]["schedule"] == schedule] or records
        schedules[schedule] = dict(records=len(rows),
            validation_gain=float(np.median([r["validation_gain"] for r in rows])),
            gap_growth=float(np.median([r["gap_growth"] for r in rows])),
            gap_growth_ratio=float(np.median([r["gap_growth"]/(abs(_features(r["x"])["gap_cutoff"])+.02) for r in rows])),
            exposure=float(np.median([r["x"]["steps"]*512/r["x"]["train_bytes"] for r in rows])),
            capacity_per_byte=float(np.median([r["x"]["parameters"]/r["x"]["train_bytes"] for r in rows])))
    return dict(schema_version=1, primary="gap_ensemble", methods=list(METHODS), fitted=fitted, schedules=schedules,
        training=dict(runs=len(records), groups=sorted({r["group"] for r in records}), run_ids=[r["run_id"] for r in records],
                      source_sha256=dict(hashes), implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      parameter_range=[min(r["x"]["parameters"] for r in records), max(r["x"]["parameters"] for r in records)]),
        fixed=dict(ensemble=list(ENSEMBLE), aggregation="coordinate medians of validation/train endpoints; gap is their difference",
                   gap_definition="Final validation NLL minus final train NLL; predicted growth is this gap minus the observed 20% gap.",
                   growth_clip=[-2., 2.], train_gain_clip=[-2., 3.], loss_clip=[.01, 20.],
                   exposure_power=.5, capacity_power=.25, exposure_factor_clip=[.25, 4.], ratio_floor=.02, power_floor=.01),
        limitations=["Historical train/dense validation are measured only at 20% and 100%; early train observations are not used.",
            "Historical validation speed uses primary sparse windows, offset to the dense 20% level; this is not an observed dense validation prefix.",
            "Historical train evaluation uses 65,536 targets and dense validation; target measurement uses 8,192 fixed targets. Sampling-definition shift is uncalibrated.",
            "Only four historical panels and almost-constant approximately 5M parameter models support fitting. Transfer to 0.3–0.9M parameters is extrapolation, not validated scaling.",
            "Exposure formulas assume 512 training byte targets per update; parameter/data effects are confounded in the historical panels.",
            "Methods, penalties, clipping and ensemble membership are fixed without fresh labels. Historical diagnostics are descriptive, not tuning or independent confirmation."])


def fit():
    """Fit only the four fixed historical report files and return a JSON model."""
    records, hashes = _load_history()
    return _fit(records, hashes)


def _predict(model, x):
    _check(model.get("schema_version") == 1 and model.get("primary") == "gap_ensemble" and model.get("methods") == list(METHODS), "Unsupported gap model")
    f, fixed = _features(x), model["fixed"]
    stats, fits = model["schedules"][x["schedule"]], model["fitted"]
    clip = lambda value, bounds: float(np.clip(value, *bounds))
    val0, train0, gap0 = x["validation"][-1], x["train_cutoff"], f["gap_cutoff"]
    gain = clip(_apply(fits["train_gain"], f)[0], fixed["train_gain_clip"])
    result = {}
    def endpoint(name, validation, train=None):
        v = clip(validation, fixed["loss_clip"])
        t = clip(train, fixed["loss_clip"]) if train is not None else None
        _check(math.isfinite(v) and (t is None or math.isfinite(t)), "Nonfinite fitted endpoint")
        result[name] = dict(validation=v, train=t, gap=v-t if t is not None else None)
    def gap_method(name, growth, train_gain=gain):
        t = train0-clip(train_gain, fixed["train_gain_clip"])
        g = gap0+clip(growth, fixed["growth_clip"])
        endpoint(name, t+g, t)
    gap_method("gap_retention", 0.)
    gap_method("gap_schedule", stats["gap_growth"])
    gap_method("gap_ratio", stats["gap_growth_ratio"]*(abs(gap0)+fixed["ratio_floor"]))
    gap_method("gap_power", max(0., math.exp(float(np.clip(_apply(fits["power"], f)[0], -12., 3.)))-fixed["power_floor"]))
    exposure = x["steps"]*512/x["train_bytes"]
    capacity = x["parameters"]/x["train_bytes"]
    factor = (exposure/stats["exposure"])**fixed["exposure_power"]*(capacity/stats["capacity_per_byte"])**fixed["capacity_power"]
    gap_method("gap_exposure_scaled", stats["gap_growth"]*clip(factor, fixed["exposure_factor_clip"]))
    for variant in (*VARIANTS, "strong"):
        suffix = "" if variant == "full" else "_"+variant
        train_gain, growth = _apply(fits["joint_"+variant], f)
        gap_method("gap_ridge"+suffix, growth, train_gain)
        val_gain = _apply(fits["validation_"+variant], f)[0]
        endpoint("validation_ridge"+suffix, val0-val_gain)
    endpoint("validation_persistence", val0)
    endpoint("validation_schedule", val0-stats["validation_gain"])
    endpoint("gap_ensemble", float(np.median([result[m]["validation"] for m in fixed["ensemble"]])),
             float(np.median([result[m]["train"] for m in fixed["ensemble"]])))
    _check(set(result) == set(METHODS), "Incomplete gap forecasts")
    return {name: result[name] for name in METHODS}


def predict(model, x):
    """One-shot endpoints from this run only; no I/O or target-label access."""
    return _predict(model, _input(x))


def historical_diagnostics():
    """Fixed leave-one-panel-out diagnostics; no hyperparameter selection."""
    records, hashes = _load_history()
    folds = {}
    for group in sorted({r["group"] for r in records}):
        train = [r for r in records if r["group"] != group]
        held = [r for r in records if r["group"] == group]
        model = _fit(train, hashes)
        predictions = {r["run_id"]: _predict(model, r["x"]) for r in held}
        scores = {}
        for method in METHODS:
            errors = {field: [] for field in ("validation", "train", "gap")}
            for row in held:
                actual = dict(validation=row["validation_end"], train=row["train_end"], gap=row["validation_end"]-row["train_end"])
                for field in errors:
                    estimate = predictions[row["run_id"]][method][field]
                    if estimate is not None:
                        errors[field].append(estimate-actual[field])
            scores[method] = {field: dict(mae=float(np.mean(np.abs(values))), bias=float(np.mean(values))) if values else None for field, values in errors.items()}
        folds[group] = dict(train_runs=len(train), heldout_runs=len(held), scores=scores)
    macro = {m: {field: {stat: float(np.mean([f["scores"][m][field][stat] for f in folds.values()])) for stat in ("mae", "bias")}
                      if all(f["scores"][m][field] is not None for f in folds.values()) else None
                 for field in ("validation", "train", "gap")} for m in METHODS}
    return dict(source_sha256=hashes, folds=folds, macro=macro, selection_performed=False,
                primary="gap_ensemble", limitations="Four historical panels; validation-speed proxy and measurement-definition shift remain. No smaller-model or fresh-target evaluation.")
