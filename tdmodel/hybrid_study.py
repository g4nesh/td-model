"""Fixed 20%-prefix study for long runs. No peer targets, future inputs or online updates."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from scripts.transition_recheck import loss_only
from . import hybrid_fit, meta_methods, transition_fit as tf
from .horizon_collect import now
from .horizon_metrics import check, read
from .trajectory_collect import file_sha, write_json

OLD = "meta-gru-2026-12-27"
OLD_SHA = "f224fcabee117aa4858a459564c29b7b397f72fb2a7687707b6f79b1e6be5811"
OLD_LOCK = "167bee0aedbda97467ffc4377a3ec9cd260d0c362dfa49775ca74b73f925447e"
ARCHS = ("gru", "lstm", "tcn")
DONORS = (.00031, .00062, .00127, .00265)
RATES = (.000373, .000513, .000769, .001093, .001617, .002243)
GRID = list(range(0, 1601, 80))
CONTROLS = ("frozen_20", "pca", "recipe_800", "persistence", "prefix_power", "reference_offset",
            "reference_decay", "legacy_offset", "legacy_pca_offset")
LONG_KEYS = {"run_id", "architecture", "lr", "schedule", "seed", "loss", "state"}
VISIBLE = LONG_KEYS - {"run_id", "seed"}


def design(stage):
    check(stage in ("development", "targets"), "Invalid stage")
    dev = stage == "development"
    return [
        dict(run_id=f"{stage[0]}{j}-{arch}-{schedule}-{rep}", architecture=arch, cell=arch,
             seed=(153000 if dev else 154000)+10*j+rep, lr=lr, wd=.075, schedule=schedule, steps=1600)
        for j,lr in enumerate(DONORS if dev else RATES)
        for arch in (("gru",) if dev else ARCHS)
        for schedule in ("flat","cosine") for rep in range(2)
    ]


def sources():
    names = ("hybrid_study", "hybrid_fit", "hybrid_collect", "hybrid_engine", "meta_methods",
             "transition_fit", "transition_state", "architecture_collect", "architecture_models",
             "trajectory_collect", "horizon_collect", "horizon_metrics", "branching")
    paths = [f"tdmodel/{n}.py" for n in names] + [
        "scripts/transition_recheck.py", "scripts/transition_results.py",
        "scripts/hybrid_stage.sh", "scripts/hybrid_preflight.py"]
    return {k:file_sha(k) for k in paths}


def methods():
    names = list(CONTROLS) + list(hybrid_fit.METHODS)
    check(len(names) == len(set(names)) and {"recipe_1600","hybrid_primary"} <= set(names),
          "Unexpected hybrid methods")
    return sorted(names)


def legacy_predict(model, visible):
    """Input adapter only. All 800-step weights, units and normalization remain unchanged."""
    check(set(visible) == VISIBLE and visible["architecture"] in ARCHS, "Wrong prefix fields")
    check(len(visible["loss"]) == 5 and len(visible["state"]) == 4, "Wrong observation budget")
    # The older API enforces a GRU tag. Retain the real architecture everywhere else.
    old = {k:visible[k] for k in ("lr","schedule","loss","state")}
    old["cell"] = "gru_large"
    p, base, _ = loss_only(model["centered"], old["lr"], old["schedule"], old["loss"])
    pca = meta_methods.predict(model["extra"], old)["meta_pca_state"]
    return dict(frozen_20=p.tolist(), pca=pca, recipe_800=base.tolist())


def power(prefix):
    """Fit floor + amplitude * step^(-alpha) to the four nonzero-step losses."""
    y = np.asarray(prefix[1:])
    best = (float("inf"), None)
    for alpha in (.125, .25, .5, .75, 1., 1.5):
        basis = np.arange(1.,21.)**-alpha
        x = basis[:4]
        amp = max(0., float(np.dot(x-x.mean(),y-y.mean())/np.dot(x-x.mean(),x-x.mean())))
        floor = float(y.mean()-amp*x.mean())
        if floor < 0:
            amp, floor = float(x@y/(x@x)), 0.
        error = float(np.mean((floor+amp*x-y)**2))
        if error < best[0]:
            best = error, (floor+amp*basis[4:]).tolist()
    return best[1]


def fit(rows):
    clean = []
    for item, r in zip(rows, design("development"), strict=True):
        check(item["status"] == "completed" and all(item[k] == v for k,v in r.items()), "Wrong donor")
        clean.append({k:item[k] for k in sorted(LONG_KEYS)})
    return dict(hybrid=hybrid_fit.fit(clean), means=[
        dict(lr=lr, schedule=s, loss=np.mean([r["loss"] for r in clean
             if r["lr"] == lr and r["schedule"] == s], axis=0).tolist())
        for lr in DONORS for s in ("flat","cosine")])


def predict(model, legacy, x):
    old = legacy_predict(legacy, x)
    out = hybrid_fit.predict(model["hybrid"], x, old)
    check(not set(out).intersection(old), "Duplicate methods")
    out.update(old)
    lr, schedule, last = x["lr"], x["schedule"], x["loss"][-1]
    ref = tf._reference(model["means"], lr, schedule)
    prev = tf._reference(legacy["centered"]["means"], lr, schedule)
    np.testing.assert_allclose(out["recipe_1600"], ref[5:], atol=1e-11, rtol=0)
    np.testing.assert_allclose(out["recipe_800"], prev[5:], atol=1e-11, rtol=0)
    out["persistence"] = [last]*16
    out["prefix_power"] = power(x["loss"])
    out["reference_offset"] = np.maximum(0.,ref[5:]+last-ref[4]).tolist()
    out["reference_decay"] = np.maximum(0.,ref[5:]+(last-ref[4])*320/np.array(GRID[5:])).tolist()
    for key, name in (("frozen_20","legacy_offset"),("pca","legacy_pca_offset")):
        out[name] = np.maximum(0.,np.asarray(old[key])+last-prev[4]).tolist()
    check(sorted(out) == methods(), "Wrong forecast coverage")
    check(all(len(v) == 16 and all(tf.number(p) and p >= 0 for p in v) for v in out.values()),
          "Invalid predictions")
    return out


def prepare(root):
    old = Path("runs")/OLD
    previous = Path("reports")/OLD
    check(file_sha(previous/"lock.json") == OLD_LOCK and
          file_sha(old/"model.json") == read(previous/"lock.json")["model"] == OLD_SHA, "Legacy fit changed")
    code = sources()
    baseline_code = read(previous/"plan.json")["sources"]
    for name in ("tdmodel/transition_fit.py","scripts/transition_recheck.py","tdmodel/meta_methods.py"):
        check(code[name] == baseline_code[name], f"Changed legacy method {name}")
    old_model = read(old/"model.json")
    worst = 0.
    for row in read(previous/"plan.json")["targets"]:
        lock = read(old/"locks"/(row["run_id"]+"-160.json"))
        payload = {**lock["visible"], "architecture":"gru"}
        del payload["cell"]
        forecasts = legacy_predict(old_model, payload)
        for key, alias in (("frozen_20","frozen_20"),("pca","meta_pca_state"),("recipe_800","recipe_mean")):
            worst = max(worst, float(np.abs(np.subtract(forecasts[key],lock["forecasts"][alias])).max()))
    check(worst <= 1e-12, "Original predictions changed")
    from scripts.verify_meta import check_freshness, prior_paths
    fresh = check_freshness([*prior_paths(old.parent), previous/"plan.json"],design("targets"))
    root.mkdir(parents=True)
    shutil.copyfile(old/"model.json", root/"legacy.json")
    write_json(root/"plan.json", dict(
        created=now(), sources=code, legacy_sha256=OLD_SHA, legacy_lock_sha256=OLD_LOCK,
        legacy_replay_max=worst, freshness=fresh, methods=methods(), development=design("development"),
        targets=design("targets"), cutoff=320, prefix_steps=GRID[:5], query_steps=GRID[5:],
        transfer="Original 800-step weights at corresponding fractions of 1600. Map backbone energy to "
                 "recurrent energy. No fit or selection on LSTM or TCN.",
        primary="hybrid_primary versus recipe_1600 on combined unseen architectures, trajectory NLL MAE",
        requested_comparisons=["frozen_20","pca"], late="steps strictly after 800",
        selector="Lowest GRU target trajectory MAE among hybrid_* methods, ties by name. Save before scoring LSTM and TCN.",
        design="Shared rates and seed pairs across architectures and schedules. Unit of uncertainty is rate. "
               "Fixed panel, no removal or substitution of unsuccessful attempts."))
    print(file_sha(root/"plan.json"), len(methods()), worst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root)
