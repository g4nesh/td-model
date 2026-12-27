"""Bind the published loss-only fit and its challengers before collecting new GRUs."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.transition_alignment import matched_shift
from scripts.transition_centered import forecast
from scripts.transition_recheck import loss_only
from . import meta_methods, transition_fit as tf
from .horizon_collect import now
from .horizon_metrics import check, read
from .trajectory_collect import file_sha, write_json
from .transition_collect import plan as previous_plan

OLD = "transition-gru-2026-12-26"
HISTORY = Path("runs") / OLD
REPORT = Path("reports") / OLD
RATES = (.000347, .000411, .000503, .000601, .000719, .000861,
         .001031, .001233, .001477, .001769, .002119, .002537)
SCREEN = (0, 3, 4, 7, 8, 11)
# Published inputs from b908f0b. Never estimate new weights for frozen_20.
PINNED = {
    "centered.json": "b1cd9e61f1ffc863fbc70faabb7351239bcb070cf8f5f2ed6aedee7789277da1",
    "centered-predictions.jsonl": "60f4db55cdb2b1daa43c49f70aaff10a8971edcde2a34fc89f2694b5a7284cf9",
    "lock.json": "2e9d07f354d7578be3187e986a5c7a5834c0dffddafdb41f6fc0bf3a6ae6b2a6",
}
FUNCTIONS = {
    "scripts/transition_recheck.py": "0b42111bfb2cf7c624ab648a2c3f0ea635fd6f9244fa53dbbebe619159045814",
    "tdmodel/transition_fit.py": "9033a1ef6dc51e9eab524082ce5d9a11107ffa5b79d0c0a53668269511588299",
    "scripts/transition_centered.py": "a31c05093c96f6ad859a15f2bd0bdda8dd3c49b9552939e023434ab39c2cb9bf",
}


def targets():
    return [dict(run_id=f"t{j}-{schedule}-{rep}", seed=128000 + 10*j + rep, lr=lr,
                 schedule=schedule, width=270, layers=4, architecture="gru",
                 wd=.075, cell="gru_large", steps=800)
            for j, lr in enumerate(RATES)
            for schedule in ("flat", "cosine") for rep in range(4)]


def sources():
    names = ("meta_freeze", "meta_collect", "meta_methods", "transition_collect",
             "transition_fit", "transition_state", "architecture_collect", "architecture_models",
             "trajectory_collect", "horizon_collect", "horizon_metrics", "branching")
    scripts = ("transition_recheck", "transition_alignment", "transition_centered",
               "transition_results", "transition_preflight")
    paths = [f"tdmodel/{n}.py" for n in names] + [f"scripts/{n}.py" for n in scripts]
    return {p: file_sha(p) for p in paths + ["scripts/meta_stage.sh"]}


def fit_extra(root_old):
    """Only the original development set is available to new fitting functions."""
    hashes = read(REPORT/"lock.json")["development"]
    rows = []
    for r in previous_plan("development"):
        rid = r["run_id"]
        p = root_old/"development"/(rid + ".json")
        check(file_sha(p) == hashes[rid], "Development record changed")
        item = read(p)
        check(item["status"] == "completed" and all(item[k] == v for k, v in r.items()), "Bad donor")
        rows.append({k: item[k] for k in sorted(tf.COMPLETE)})
    check(len(rows) == len(hashes) == 40, "Incomplete development")
    return meta_methods.fit(rows), hashes


def predict(model, visible):
    """Issue all fixed forecasts for the same prefix. No peer runs or identifiers."""
    center = model["centered"]
    tf.validate(visible, names=center["state_names"])
    check(len(visible["loss"]) == 5, "Expected exactly 20%")
    lr, schedule, loss = (visible[k] for k in ("lr", "schedule", "loss"))
    primary, baseline, shift = loss_only(center, lr, schedule, loss)
    out = tf.predict(model["historical"], visible)
    np.testing.assert_allclose(baseline, out["recipe_mean"], atol=1e-12, rtol=0)
    out["frozen_20"] = primary.tolist()
    shifts, ref = forecast(center, visible)
    check(abs(shift - shifts.pop("loss")) < 1e-10, "Loss-only projection changed")
    for block, s in shifts.items():
        out["centered_" + block] = np.maximum(0., tf._warp(ref, s)).tolist()
    out["last_alignment"] = np.maximum(0., tf._warp(ref, matched_shift(ref, 160, loss[-1]))).tolist()
    # Simple robustness controls for the scale of between-seed deviations.
    out["half_shift"] = np.maximum(0., tf._warp(ref, shift/2)).tolist()
    out["last_offset"] = np.maximum(0., baseline + loss[-1] - ref[4]).tolist()
    extra = meta_methods.predict(model["extra"], visible)
    check(not set(out).intersection(extra), "Duplicate method")
    out.update(extra)
    for name, values in out.items():
        check(len(values) == 16 and all(tf.number(x) and x >= 0 for x in values), f"Invalid {name}")
    return out


def parity(model):
    """Historical fixtures exercise inference only. No outcome enters fitting."""
    saved = [json.loads(line) for line in (REPORT/"centered-predictions.jsonl").read_text().splitlines()]
    golden = {r["run_id"]: r["prediction"] for r in saved if r["block"] == "loss" and r["cutoff"] == 160}
    check(len(golden) == 48, "Missing regression fixtures")
    errors, methods = [], None
    for r in previous_plan("targets"):
        rid = r["run_id"]
        x = read(HISTORY/"locks"/(rid+"-160.json"))["visible"]
        y = predict(model, x)
        check(methods is None or methods == sorted(y), "Inconsistent methods")
        methods = sorted(y)
        errors.append(float(np.max(np.abs(np.subtract(y["frozen_20"], golden[rid])))))
    check(max(errors) <= 1e-12, "Frozen predictions differ")
    return methods, dict(count=len(errors), max_abs_error=max(errors))


def freeze(root):
    check(not root.exists(), "Use a new study directory")
    code = sources()
    check(all(code[p] == h for p, h in FUNCTIONS.items()), "Original prediction code changed")
    check(all(file_sha(REPORT/p) == h for p, h in PINNED.items()), "Published fit changed")
    old_sha = file_sha(HISTORY/"model.json")
    check(old_sha == read(REPORT/"lock.json")["model"], "Historical model changed")
    centered = read(REPORT/"centered.json")["predictor"]
    historical = read(HISTORY/"model.json")
    check(centered["development_sha256"] == historical["development_sha256"], "Different donors")
    extra, hashes = fit_extra(HISTORY)
    model = dict(centered=centered, historical=historical, extra=extra)
    methods, replay = parity(model)
    old = previous_plan("development") + previous_plan("targets")
    for key in ("seed", "lr"):
        check(not {r[key] for r in old} & {r[key] for r in targets()}, f"Reused {key}")
    root.mkdir(parents=True)
    write_json(root/"plan.json", dict(
        created=now(), sources=code, cutoffs=[160], methods=methods,
        query_steps=list(range(200, 801, 40)), targets=targets(),
        screen_lrs=[RATES[j] for j in SCREEN],
        confirm_lrs=[v for j, v in enumerate(RATES) if j not in SCREEN],
        primary="recipe_mean minus frozen_20 trajectory NLL MAE, equal weight per LR across all 12 rates",
        secondary_control="last_alignment",
        selection="Lowest screen trajectory MAE excluding recipe_mean and frozen_20, ties by method name. "
                  "Compare the one selected challenger against frozen_20 and recipe_mean on confirmation rates.",
        diagnostics="Timing, endpoint, 5% perplexity coverage, schedule, seed order and pooled method tables",
        training="Fixed original 40 development runs only. No target adaptation or replacement of failures."))
    write_json(root/"model.json", model)
    write_json(root/"lock.json", dict(model=file_sha(root/"model.json"), plan=file_sha(root/"plan.json"),
               development=hashes, historical_sha256=old_sha, published=PINNED,
               replay=replay, locked_utc=now()))
    print(replay, methods)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    freeze(parser.parse_args().root)
