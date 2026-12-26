"""Prospective continuation study. Save each forecast before executing its suffix."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

from .branching import Engine, _assert_equal, _torch
from .trajectory_collect import (config_for, file_sha, load_data, observation_steps, state_features,
                                 write_json, _core_state, _save_checkpoint)


RATES = (.0003, .0005, .0008, .0012, .0018, .0027)
CELLS = ((400, "cosine"), (800, "flat"), (800, "cosine"), (800, "linear"))


def plans():
    panel, anchors, profiles = [], [], []
    for i, (lower, upper) in enumerate(zip(RATES, RATES[1:])):
        for j, wd in enumerate((.05, .2)):
            group = f"new{2*i+j:02d}"
            for steps, schedule in CELLS:
                cohort = f"{steps}-{schedule}"
                for rep in (0, 1):
                    seed = 828000 + i*100 + j*10 + 2*(steps == 800) + rep
                    panel.append(dict(run_id=f"{group}-{cohort}-{rep}", cohort=cohort,
                                      recipe=group, lr=math.sqrt(lower*upper), wd=wd, steps=steps,
                                      schedule=schedule, seed=seed))
    for i, lr in enumerate(RATES):
        for schedule in ("flat", "cosine"):
            anchors.append(dict(run_id=f"extra{i}-{schedule}", cohort="calibration", recipe=f"extra{i}",
                                lr=lr, wd=.1, steps=600, schedule=schedule, seed=829000+i))
    for schedule in ("cosine", "linear"):
        profiles.append(dict(run_id=f"check-{schedule}", cohort="profile", recipe="check",
                             lr=.0011, wd=.06, steps=200, schedule=schedule, seed=830001))
    return {"plan": panel, "calibration": anchors, "profile": profiles}


class ScheduledEngine(Engine):
    def learning_rate(self):
        if self.config["metadata"]["schedule"] != "linear":
            return super().learning_rate()
        total, warmup = self.config["training"]["steps"], self.config["training"]["warmup_steps"]
        step = self.step + 1
        if step <= warmup:
            return super().learning_rate()
        return self.config["optimizer"]["learning_rate"] * (1. - .9*(step-warmup)/(total-warmup))


def config(row):
    cfg = config_for(row, "cuda")
    if row["schedule"] == "linear":
        cfg["training"]["final_lr_ratio"] = .1
    return cfg


def now():
    return datetime.now(timezone.utc).isoformat()


def save_inputs(row, data, directory):
    engine = ScheduledEngine(config(row), data)
    before, _ = observation_steps(row["steps"])
    for step in before:
        engine.train_to(step)
    path = directory / (row["run_id"] + ".cutoff.pt")
    _save_checkpoint(path, engine.snapshot())
    stamp = time.perf_counter()
    features = state_features(engine)
    return {**row, "prefix": [point["value"] for point in engine.curve], "prefix_steps": before,
            "state": features, "state_seconds": time.perf_counter()-stamp, "cutoff_sha256": file_sha(path)}


def finish(row, info, data, directory, verify=False):
    checkpoint = directory / (row["run_id"] + ".cutoff.pt")
    if file_sha(checkpoint) != info["cutoff_sha256"]:
        raise ValueError("Changed cutoff checkpoint")
    state = _torch().load(checkpoint, map_location="cpu", weights_only=False)
    engine = ScheduledEngine(config(row), data, state)
    if engine.step != row["steps"] // 20 or [p["value"] for p in engine.curve] != info["prefix"]:
        raise ValueError("Wrong visible history")
    _, queries = observation_steps(row["steps"])
    for step in queries:
        engine.train_to(step)
    final = engine.snapshot()
    path = directory / (row["run_id"] + ".final.pt")
    _save_checkpoint(path, final)
    if verify:
        clean = ScheduledEngine(config(row), data)
        clean.train_to(row["steps"])
        _assert_equal(_core_state(final), _core_state(clean.snapshot()), 0.)
        _assert_equal(final["curve"][-1], clean.curve[-1], 0.)
    return {**info, "future": [p["value"] for p in engine.curve[-19:]], "future_steps": queries,
            "final_sha256": file_sha(path), "verified_uninterrupted": verify}


def check_lock(root):
    folder = root / "forecasts"
    receipt = json.loads((folder / "lock.json").read_text())
    for name in ("manifest.json", "predictions.jsonl", "parameters.json"):
        if file_sha(folder / name) != receipt[name]:
            raise ValueError("Changed locked " + name)
    binding = json.loads((folder / "manifest.json").read_text())
    if binding["plan_sha256"] != file_sha(root / "plan.json"):
        raise ValueError("Changed plan")
    return file_sha(folder / "lock.json"), binding["prefix_sha256"]


def run(root, stage, shard, data_dir):
    source = "plan" if stage in ("prefix", "outcomes") else stage
    plan = root / (source + ".json")
    rows = json.loads(plan.read_text())
    if rows != plans()[source]:
        raise ValueError("Unexpected plan")
    out = root / stage
    out.mkdir(exist_ok=True, parents=True)
    data, meta = load_data(data_dir)
    lock, hashes = check_lock(root) if stage == "outcomes" else (None, None)
    for row in rows[shard::2]:
        rid = row["run_id"]
        start = time.perf_counter()
        receipt = {**row, "stage": stage, "shard": shard, "started_utc": now(),
                   "plan_sha256": file_sha(plan), "forecast_lock": lock, "data": meta, "config": config(row),
                   "source_sha256": {name: file_sha(Path(__file__).with_name(name)) for name in
                                     ("branching.py", "trajectory_collect.py", "horizon_collect.py")}}
        write_json(out / f"{rid}.attempt.json", receipt)
        try:
            if stage == "outcomes":
                prefix = root / "prefix" / f"{rid}.json"
                if file_sha(prefix) != hashes[rid]:
                    raise ValueError("Unbound prefix")
                saved = json.loads(prefix.read_text())
                if any(saved[k] != v for k, v in row.items()):
                    raise ValueError("Wrong prefix")
                info = {k: saved[k] for k in (*row, "prefix", "state", "prefix_steps", "cutoff_sha256", "state_seconds")}
                info = finish(row, info, data, root / "prefix")
            else:
                info = save_inputs(row, data, out)
                if stage != "prefix":
                    info = finish(row, info, data, out, verify=stage == "profile")
            result = {**receipt, **info, "status": "completed", "completed_utc": now(),
                      "elapsed_s": time.perf_counter()-start}
            write_json(out / f"{rid}.json", result)
            print(rid, result["completed_utc"], result["elapsed_s"], flush=True)
        except BaseException as e:
            write_json(out / f"{rid}.failed.json", {**receipt, "error": str(e), "elapsed_s": time.perf_counter()-start})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("init", "profile", "calibration", "prefix", "outcomes"))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--data", type=Path, default=Path("data/gpu-poc-text-20261120"))
    args = parser.parse_args()
    if args.stage == "init":
        args.root.mkdir(parents=True, exist_ok=True)
        for name, rows in plans().items():
            write_json(args.root / f"{name}.json", rows)
    elif args.shard is None:
        parser.error("--shard is required")
    else:
        run(args.root, args.stage, args.shard, args.data)
