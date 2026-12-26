"""Export a compact numerical predictor and forecast from one visible prefix."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PPoly

from . import horizon_anchor as base
from . import horizon_laws as law
from . import horizon_state as surface
from .trajectory_collect import file_sha, write_json
from .trajectory_gaps import transform

INPUT = {"steps", "lr", "wd", "schedule", "prefix"}


def export(root, historical):
    """Package fitted coefficients and compact historical feature curves only."""
    path = root / "forecasts"
    lock = json.loads((path/"lock.json").read_text())
    for name in ("manifest.json", "parameters.json"):
        if file_sha(path/name) != lock[name]:
            raise ValueError("Changed parameter bundle")
    manifest = json.loads((path/"manifest.json").read_text())
    data = json.loads((path/"parameters.json").read_text())
    history = []
    for rid, digest in manifest["historical_sha256"].items():
        entry = historical/"inputs"/(rid+".json")
        if file_sha(entry) != digest:
            raise ValueError("Historical feature binding changed")
        history.append(json.loads(entry.read_text()))
    for key in ("laws", "laws600"):
        data[key].pop("target_calibration")
        data[key].pop("training_run_ids")
    for key in ("surfaces", "surfaces600"):
        data[key].pop("historical_run_ids")
        data[key]["methods"]["surface_monotone"].pop("historical_nonnegative_amplitudes")
    anchor = data["anchor"]
    anchor["context"] = {}
    for block in anchor["features"]:
        def values(row):
            if block == "prefix":
                return row["prefix"]
            return [row["state"][k] for k in anchor["state_fields"][block]]
        spline = base.aggregate(history, 400, "flat", values)
        anchor["context"][block] = {"x": spline.x.tolist(), "c": spline.c.tolist()}
    return {"schema": 1, "source_parameters_sha256": lock["parameters.json"], "fitted": data,
            "units": "validation nats per byte, WikiText-2 fixed 2048-byte monitor",
            "scope": "Tiny 64-wide two-layer transformer only. New 400/800-step experiment, no calibration guarantee."}


def spline(stored, lr):
    return PPoly(stored["c"], stored["x"], extrapolate=False)(np.log(lr))


def anchor_curves(model, row):
    lr, steps, schedule = row["lr"], row["steps"], row["schedule"]
    def curve(n, s):
        return spline(model["curve_knots"][f"{n}-{s}"], lr)
    matched = curve(400, "flat" if schedule == "flat" else "cosine")
    def dose(n, power=1.):
        if steps == 400 and schedule != "linear":
            return matched[3:]
        return base.projected(base.exposure(n, "flat", power), curve(n, "flat"),
                              base.exposure(steps, schedule, power)[3:])
    anchor = dose(400)
    calibrated = .5*(anchor+dose(600))
    out = {"lookup": matched[3:], "time_interp": np.interp(steps*base.QUERY, 400*base.GRID, matched),
           "anchor": anchor, "anchor_600": calibrated, "sqrt_exposure": dose(400, .5)}
    effective_lr = np.clip(lr*(steps/400), .0003, .0027)
    for method in ("prefix", "full"):
        if method == "full" and not row["state"]:
            continue
        fit = model["models"][method]
        blocks = ["prefix"] if method == "prefix" else ["prefix", "loss", "update"]
        values, cap = {}, []
        for b in blocks:
            x = row["prefix"] if b == "prefix" else [row["state"][k] for k in model["state_fields"][b]]
            values[b] = x - spline(model["context"][b], effective_lr)
            cap.extend([model["state_clip_rms"]/np.sqrt(len(x))]*len(x))
        scaled = transform([{"blocks":values}],method,fit["transforms"])[0][0]
        correction = np.clip(scaled, -np.array(cap), cap) @ np.asarray(fit["weights"])
        if method == "prefix":
            out["anchor_prefix"] = anchor + correction
        else:
            first = np.where(base.QUERY == .1, correction, 0.)
            out.update(anchor_state=anchor+correction, anchor_first=anchor+first,
                       anchor_decay=anchor+correction*np.exp(-(base.QUERY-.1)/model["decay_constant"]),
                       calibrated_first=calibrated+first)
    return out


def laws(model, row):
    data = law.prepare([row], model["reference_lr"])
    output = {}
    for key, fitted in model["laws"].items():
        def response(phase):
            return law.evaluate_law(fitted, data, phase)
        output[key] = np.asarray(law.calibrate(row, data, response)[0])
    local = model["rate_tail"]
    def interpolate(phase):
        y = [law.evaluate_law(m, data, phase)[0][0] for m in local["laws"]]
        p = [np.interp(math.log(row["lr"]), np.log(local["rates"]), values) for values in zip(*y)]
        age = law.exposure(data, model["laws"]["law_lr_integral"]["coefficients"][4])*phase
        return np.asarray([p]), age
    output["law_rate_tail"] = np.asarray(law.calibrate(row, data, interpolate)[0])
    return output


def surfaces(model, row):
    out = {}
    cutoff = row["prefix"][-1]
    for key, item in model["methods"].items():
        if item["state_keys"] and not row["state"]:
            continue
        if key == "surface_monotone":
            a = np.maximum(surface._apply(item["fit"], surface._context(row)[None, :]).ravel(), 0.)
            cap = max(0., cutoff-model["nll_floor"])
            if a.sum() > cap:
                a *= cap/a.sum()
            v = cutoff - np.asarray(item["shape_basis_at_queries"]) @ a
        else:
            anchored = key == "surface_anchored"
            x = surface._query_features(row, model["knots_log_absolute_steps"], item["state_keys"],
                                        anchored, np.array(item["context_mask_before_interactions"]))
            response = surface._apply(item["fit"], x).ravel()
            v = cutoff + response if anchored else max(cutoff,model["nll_floor"])*np.exp(np.clip(response,-12.,12.))
        out[key] = np.maximum(model["nll_floor"], v)
    return out


def predict(model, visible):
    if model["schema"] != 1 or set(visible) not in (INPUT, INPUT | {"state"}):
        raise ValueError("Supply only steps, lr, wd, schedule, prefix and optional state")
    data = model["fitted"]
    row = dict(state={}, run_id="prediction", seed=0, recipe="prediction", **{k:visible[k] for k in INPUT})
    if "state" in visible:
        row["state"] = visible["state"]
    law.validate([row], False)
    if row["state"]:
        keys = data["surfaces"]["methods"]["surface_state"]["state_keys"]
        if sorted(row["state"]) != keys or not all(type(x) in (int,float) and math.isfinite(x)
                                                   for x in row["state"].values()):
            raise ValueError("Expected complete finite cutoff state")
    if row["steps"] < 400 or not .0003 <= row["lr"] <= .0027:
        raise ValueError("Historical anchor requires at least 400 updates and a peak LR in [.0003,.0027]")
    result = anchor_curves(data["anchor"], row)
    for key, fn in (("laws",laws),("surfaces",surfaces)):
        for tag in ("", "600"):
            result.update({m+("_600" if tag else ""): values for m,values in fn(data[key+tag],row).items()})
    for key, weights in data["blend_weights"].items():
        if all(m in result for m in weights):
            result[key] = sum(w*result[m] for m,w in weights.items())
    if not all(len(x)==19 and np.isfinite(x).all() for x in result.values()):
        raise ValueError("Nonfinite result")
    return {"input":visible, "query_steps":np.rint(base.QUERY*row["steps"]).astype(int).tolist(),
            "units":model["units"], "scope":model["scope"],
            "trajectories":{k:v.tolist() for k,v in result.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    package = sub.add_parser("export")
    package.add_argument("root", type=Path)
    package.add_argument("history", type=Path)
    package.add_argument("model", type=Path)
    infer = sub.add_parser("predict")
    infer.add_argument("model", type=Path)
    infer.add_argument("input", type=Path)
    infer.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        write_json(args.model,export(args.root,args.history))
    else:
        result = predict(json.loads(args.model.read_text()),json.loads(args.input.read_text()))
        result["model_sha256"] = file_sha(args.model)
        write_json(args.output,result)
