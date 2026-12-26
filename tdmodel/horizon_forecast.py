"""Issue a complete immutable forecast bundle while all target runs are paused."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from . import horizon_anchor, horizon_laws, horizon_state
from .horizon_collect import plans, now
from .trajectory_collect import PLAN_FIELDS, file_sha, observation_steps, write_json


def inputs(root, name, stage):
    plan = json.loads((root / (name+".json")).read_text())
    if plan != plans()[name]:
        raise ValueError("Wrong grid")
    rows, hashes, prefixes = [], {}, {}
    for item in plan:
        rid = item["run_id"]
        path = root / stage / f"{rid}.json"
        r = json.loads(path.read_text())
        if any(r[k] != v for k, v in item.items()) or r["status"] != "completed":
            raise ValueError("Incomplete binding")
        before, after = observation_steps(item["steps"])
        if r["prefix_steps"] != before or len(r["prefix"]) != 4 or len(r["state"]) != 60:
            raise ValueError("Wrong cutoff")
        keys = PLAN_FIELDS | {"prefix", "state"}
        if stage == "prefix":
            if "future" in r:
                raise ValueError("Target has future")
            visible = (r["prefix"], r["state"])
            if prefixes.setdefault(r["seed"], visible) != visible:
                raise ValueError("Warmup mismatch")
        else:
            if r["future_steps"] != after:
                raise ValueError("Unexpected calibration grid")
            keys |= {"future"}
        rows.append({k:r[k] for k in sorted(keys)})
        hashes[rid] = file_sha(path)
    return rows, hashes


def predict(old, extra, targets):
    records, parameters = {}, {}
    for label, history, model, suffix in (
        ("anchor", old+extra, horizon_anchor, ""),
        ("laws", old, horizon_laws, ""),
        ("surfaces", old, horizon_state, ""),
        ("laws600", old+extra, horizon_laws, "_600"),
        ("surfaces600", old+extra, horizon_state, "_600")):
        predictions, parameters[label] = model.forecast(history, targets)
        records.update({k+suffix: v for k,v in predictions.items()})
    combinations = {
        "blend": {"anchor": .5, "law_schedule_power": .5},
        "blend_600": {"anchor_600": .5, "law_schedule_power_600": .5},
        "blend_first": {"calibrated_first": .5, "law_schedule_power_600": .5}}
    parameters["blend_weights"] = combinations
    ids = [r["run_id"] for r in targets]
    for method, weights in combinations.items():
        records[method] = {rid: sum(w*np.asarray(records[m][rid]) for m,w in weights.items()).tolist() for rid in ids}
    for method, values in records.items():
        if set(values) != set(ids):
            raise ValueError("Missing predictions")
        matrix = np.array(list(values.values()))
        if matrix.shape != (len(ids),19) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid predictions for {method}")
    return records, parameters


def issue(root, historical):
    if (root/"outcomes").exists() or list((root/"prefix").glob("*.final.pt")):
        raise ValueError("Target continuation already started")
    extra, extra_hashes = inputs(root, "calibration", "calibration")
    targets, hashes = inputs(root, "plan", "prefix")
    old, old_hashes = [], {}
    for path in sorted((historical/"inputs").glob("*.json")):
        old.append(json.loads(path.read_text()))
        old_hashes[path.stem] = file_sha(path)
    if len(old) != 192 or {r["lr"] for r in old+extra} & {r["lr"] for r in targets}:
        raise ValueError("Historical support changed or target rate overlap")
    folder = root/"forecasts"
    folder.mkdir()
    started = time.perf_counter()
    try:
        records, parameters = predict(old, extra, targets)
        write_json(folder/"parameters.json", parameters)
        with (folder/"predictions.jsonl").open("x") as stream:
            for row in targets:
                rid = row["run_id"]
                for method, by_id in sorted(records.items()):
                    stream.write(json.dumps(dict(run_id=rid,method=method,prediction=by_id[rid]),allow_nan=False)+"\n")
        write_json(folder/"manifest.json", {
            "plan_sha256": file_sha(root/"plan.json"), "primary_law": "law_schedule_power",
            "state_comparison": ["anchor_first","anchor"], "primary_panel": "800-step cohorts",
            "prefix_sha256": hashes, "historical_sha256": old_hashes, "calibration_sha256": extra_hashes,
            "methods": sorted(records), "runs": len(targets), "wall_seconds": time.perf_counter()-started,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "compute": "CPU numerical fitting on GPU host", "created_utc": now(),
            "source_sha256": {f.name:file_sha(f) for f in sorted(Path(__file__).parent.glob("horizon_*.py"))}})
        lock = {k:file_sha(folder/k) for k in ("manifest.json","parameters.json","predictions.jsonl")}
        write_json(folder/"lock.json", {**lock, "locked_utc":now()})
        print("Locked", len(records), "methods", len(targets), "runs", file_sha(folder/"lock.json"))
    except Exception as exc:
        write_json(folder/"failure.json", {"failure": str(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("historical", type=Path)
    args = parser.parse_args()
    issue(args.root, args.historical)
