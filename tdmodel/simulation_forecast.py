"""Forecast once, strictly from the through-20% prefix and pre-existing models."""
import argparse
from collections import defaultdict
from pathlib import Path
import math

import numpy as np

from scripts.hybrid_adaptive import adaptive
from scripts.hybrid_progress import project
from scripts.transition_recheck import loss_only
from . import meta_methods, simulation_gain, transition_fit
from .double_collect import frozen
from .horizon_collect import now
from .horizon_metrics import check, read
from .hybrid_study import power
from .simulation_collect import PARENT, HISTORY, design, sources
from .trajectory_collect import file_sha, write_json

PLAN = "c73d66e1e7dc1067d62f8a61d38338b57e18d807648276abb4430549cc986969"
SCREEN = ("adaptive", "gain_ridge", "gain_neighbors", "prefix_power", "persistence")


def pins():
    paths = ["scripts/hybrid_adaptive.py", "scripts/hybrid_shift_sensitivity.py",
             "scripts/hybrid_progress.py", "scripts/hybrid_results.py", "scripts/simulation_frontier.py",
             "tdmodel/double_collect.py", "tdmodel/simulation_gain.py", "tdmodel/simulation_forecast.py",
             "tdmodel/simulation_metrics.py"]
    return {p:file_sha(p) for p in paths}


def bound(root):
    check(file_sha(root/"plan.json") == PLAN, "Plan mismatch")
    plan = read(root/"plan.json")
    check(plan["targets"] == design() and plan["sources"] == sources(), "Collection drift")
    for name, digest in plan["parent"].items():
        check(file_sha(PARENT/name) == digest, "Historical model/report drift")
    for name, digest in plan["adaptive"].items():
        if name.endswith(".py"):
            check(file_sha(Path("scripts")/name) == digest, "Frozen adaptive drift")
    return frozen(PARENT)


def fit_history(root):
    means = bound(root)[0]["means"]
    old = read(PARENT/"adaptive.json")["horizons"]
    historical = root.parent/HISTORY
    manifest, rows, replay = {}, [], 0
    for base, stage, hashes in (
            (historical, "development", read(PARENT/"lock.json")["development"]),
            (historical, "targets", read(PARENT/"metrics.json")["provenance"]["target_sha256"]),
            (historical.with_name(HISTORY+"-double"), "targets", read(PARENT/"double.json")["provenance"]["target_sha256"])):
        for rid, sha in sorted(hashes.items()):
            path = base/stage/(rid+".json")
            check(file_sha(path) == sha, "Changed historical row")
            record = read(path)
            check(record["status"] == "completed" and record["run_id"] == rid, "Wrong historical record")
            manifest[str(path)] = sha
            rows.append({k:record[k] for k in ("architecture","lr","schedule","steps","loss")})
            if stage == "targets":
                result = adaptive(means,record["lr"],record["schedule"],record["loss"][:5])
                expected = old[str(record["steps"])]["issued_offline"][rid]
                check(result == expected, "Adaptive method does not reproduce its previous forecast")
                replay += 1
    check(len(rows) == len(manifest) == 112 and replay == 96, "Wrong history")
    return dict(model=simulation_gain.fit(rows), historical_sha256=manifest, exact_adaptive_replays=replay,
                screen_methods=list(SCREEN), sources=pins(), plan=PLAN)


def forecast(model, legacy, fitted, lr, schedule, steps, loss, state=None):
    """Five values at 0/5/10/15/20%. PCA alone also requires four state measurements."""
    result = simulation_gain.predict(fitted, lr, schedule, steps, loss)
    means = model["means"]
    aligned = adaptive(means, lr, schedule, loss)
    ref = transition_fit._reference(means, lr, schedule)
    old = loss_only(legacy["centered"], lr, schedule, loss)[0]
    result.update(adaptive=aligned["prediction"], persistence=[loss[-1]]*16,
                  frozen_20=old.tolist(), prefix_power=power(loss),
                  reference_decay=np.maximum(0.,ref[5:]+(loss[-1]-ref[4])*4/np.arange(5,21)).tolist())
    if state is not None:
        # Only the legacy feature validator uses the original cell tag. No architecture feature.
        x = dict(lr=lr, schedule=schedule, loss=loss, state=state, cell="gru_large")
        result["pca"] = meta_methods.predict(legacy["extra"], x)["meta_pca_state"]
    result.update(project(means, lr, schedule, loss)[0])
    result["median"] = np.median([result[m] for m in SCREEN], axis=0).tolist()
    check(all(len(v)==16 and all(math.isfinite(x) and x >= 0 for x in v) for v in result.values()),
          "Invalid forecast")
    return result, {k:v for k,v in aligned.items() if k!="prediction"}


def rank(panels, forecasts, k=2):
    return {p: sorted(ids, key=lambda rid:(forecasts[rid][-1],rid))[:k] for p, ids in panels.items()}


def screen(panels, forecasts):
    # Combine ranks, so one badly miscalibrated method cannot dominate the shortlist.
    output = {}
    for panel, ids in panels.items():
        votes = [rank({panel:ids}, forecasts[m], len(ids))[panel] for m in SCREEN]
        output[panel] = sorted(ids, key=lambda rid:(sum(v.index(rid) for v in votes),rid))[:2]
    return output


def issue(root):
    model, legacy = bound(root)
    bundle = read(root/"gain.json")
    check(bundle["sources"] == pins() and bundle["plan"] == PLAN, "Fitted code drift")
    panels, forecasts = defaultdict(list), defaultdict(dict)
    receipts, shifts, inputs = {}, {}, {}
    for row in design():
        rid = row["run_id"]
        path = root/"prefix"/(rid+".json")
        x = read(path)
        check(x["stage"] == "prefix" and x["row"] == row and x["status"] == "completed"
              and x["gate"] == x["plan"] == PLAN and len(x["loss"]) == 5 and len(x["state"]) == 4
              and [v["step"] for v in x["telemetry"]] == [i*row["steps"]//20 for i in range(1,5)],
              "Expected only the five visible measurements")
        receipts[rid] = file_sha(path)
        panels[row["panel"]].append(rid)
        inputs[rid] = dict(lr=row["lr"], schedule=row["schedule"], steps=row["steps"], loss=x["loss"])
        curves, shifts[rid] = forecast(model,legacy,bundle["model"],**inputs[rid],state=x["state"])
        for m, curve in curves.items():
            forecasts[m][rid] = curve
    shortlists = {m:rank(panels,v) for m,v in forecasts.items()}
    shortlists["screen"] = screen(panels,forecasts)
    return dict(plan=PLAN, gain=file_sha(root/"gain.json"), panels=dict(panels), prefix=receipts,
                forecasts=dict(forecasts), shortlists=shortlists, adaptive_details=shifts, inputs=inputs)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("stage", choices=("fit","issue","single"))
    arg.add_argument("--input", type=Path)
    a = arg.parse_args()
    if a.stage == "single":
        import json
        x = read(a.input)
        check(set(x) == {"lr","schedule","steps","loss"}, "Unexpected single-run inputs")
        bundle = read(a.root/"gain.json")
        check(bundle["sources"] == pins() and bundle["plan"] == PLAN, "Wrong bundle")
        result, details = forecast(*bound(a.root),bundle["model"],**x)
        print(json.dumps(dict(forecasts=result, adaptive_details=details),allow_nan=False))
        return
    name, payload = ("gain",fit_history(a.root)) if a.stage == "fit" else ("issued",issue(a.root))
    write_json(a.root/(name+".json"), dict(payload,created=now()))


if __name__ == "__main__":
    main()
