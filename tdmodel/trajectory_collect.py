"""Small real WikiText-2 trajectories with one 5% full-state observation.

Only pinned train/validation text is opened. No test outcomes or forecasting
models are used. Existing attempts, including incomplete ones, are immutable.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import time

import numpy as np

from .branching import DEFAULT, Engine, _assert_equal, _merge, _torch

TEXT_SHA256 = {
    "train": "57f3eb280cfe78d8cebe3aa76d7416607845416e22464dd9709ccb487f8d7b92",
    "validation": "fbf387067edf87fc0f11e8cc1708be8ff6c944f6eeb98c1e34140c8a95629a00",
}
PLAN_FIELDS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed"}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def validate_plan(plan):
    if not isinstance(plan, list) or not plan:
        raise ValueError("Plan must be a nonempty list")
    ids = set()
    for row in plan:
        if not isinstance(row, dict) or set(row) != PLAN_FIELDS:
            raise ValueError(f"Each plan row needs exactly {sorted(PLAN_FIELDS)}")
        if not isinstance(row["run_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", row["run_id"]):
            raise ValueError("Unsafe run_id")
        if row["run_id"] in ids:
            raise ValueError("Duplicate run_id")
        ids.add(row["run_id"])
        if not isinstance(row["recipe"], str) or not row["recipe"]:
            raise ValueError("recipe must be a nonempty string")
        if type(row["steps"]) is not int or row["steps"] not in (200, 400):
            raise ValueError("steps must be 200 or 400")
        if row["schedule"] not in ("flat", "cosine"):
            raise ValueError("schedule must be flat or cosine")
        if type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32:
            raise ValueError("seed must be an integer in [0,2**32)")
        for key in ("lr", "wd"):
            if type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0 or (key == "lr" and row[key] == 0):
                raise ValueError("lr must be positive and wd nonnegative, both finite")
    return plan


def select_shard(plan, shard, shards):
    validate_plan(plan)
    if type(shards) is not int or shards <= 0 or type(shard) is not int or not 0 <= shard < shards:
        raise ValueError("Need 0 <= shard < shards")
    return [row for index, row in enumerate(plan) if index % shards == shard]


def observation_steps(steps):
    return [0, steps//100, steps//40, steps//20], [steps*i//100 for i in range(10, 101, 5)]


def config_for(row, device):
    return _merge(DEFAULT, {
        "seed": row["seed"], "device": device, "threads": 2,
        "model": {"width": 64, "layers": 2, "heads": 4, "context_length": 64, "dropout": .1},
        "data": {"kind": "text", "name": "wikitext-2-raw-v1"},
        "optimizer": {"learning_rate": row["lr"], "weight_decay": row["wd"], "betas": [.9, .95], "clip_norm": 1.},
        "training": {"steps": row["steps"], "batch_size": 8, "eval_batches": 4,
                     "eval_every": row["steps"], "warmup_steps": row["steps"]//20,
                     "final_lr_ratio": .1 if row["schedule"] == "cosine" else 1.},
        "checkpoints": [.05], "metadata": {"schedule": row["schedule"]},
    })


def load_data(directory):
    """Require exact pinned publisher-derived bytes; deliberately no test path."""
    arrays, metadata = {}, {}
    for split, expected in TEXT_SHA256.items():
        path = Path(directory)/f"{split}.txt"
        blob = path.read_bytes()
        actual = hashlib.sha256(blob).hexdigest()
        if actual != expected:
            raise ValueError(f"{split}.txt does not match pinned WikiText-2 prepared bytes")
        arrays[split] = np.frombuffer(blob, dtype=np.uint8).astype(np.int64)
        metadata[split] = {"path": str(path.resolve()), "sha256": actual, "bytes": len(blob)}
    return arrays, metadata


def validation_token_losses(engine):
    torch = _torch()
    batch = engine.config["training"]["batch_size"]
    count = batch*engine.config["training"]["eval_batches"]
    context = engine.config["model"]["context_length"]
    starts = np.linspace(0, len(engine.data["validation"])-context-1, num=count, dtype=int)
    was_training = engine.model.training
    engine.model.eval()
    values = []
    try:
        with torch.no_grad():
            for offset in range(0, count, batch):
                x, y = engine._batch("validation", starts[offset:offset+batch])
                loss = torch.nn.functional.cross_entropy(engine.model(x).reshape(-1, 256), y.reshape(-1), reduction="none")
                values.append(loss.detach().cpu())
    finally:
        engine.model.train(was_training)
    return torch.cat(values).numpy().astype(float)


def state_features(engine):
    """Read-only cutoff features. Gradients are the last update's clipped grads."""
    before = engine.snapshot()
    features, grouped = {}, {}
    for name, parameter in engine.model.named_parameters():
        layer = "_".join(name.split(".")[:3]) if name.startswith("encoder.layers.") else name.split(".")[0]
        groups = grouped.setdefault(layer, {"grad": [], "adam_m": [], "adam_v": []})
        if parameter.grad is not None:
            groups["grad"].append(parameter.grad.detach().cpu().numpy().reshape(-1).astype(float))
        state = engine.optimizer.state.get(parameter, {})
        for field, channel in (("exp_avg", "adam_m"), ("exp_avg_sq", "adam_v")):
            if field in state:
                groups[channel].append(state[field].detach().cpu().numpy().reshape(-1).astype(float))
    pooled = {key: [] for key in ("grad", "adam_m", "adam_v")}
    for layer, channels in grouped.items():
        for channel, chunks in channels.items():
            if chunks:
                values = np.concatenate(chunks)
                pooled[channel].append(values)
                features[f"{channel}_{layer}_norm"] = float(np.linalg.norm(values))
                features[f"{channel}_{layer}_rms"] = float(np.sqrt(np.mean(values**2)))
    for channel, chunks in pooled.items():
        if not chunks:
            raise ValueError(f"Missing cutoff state: {channel}")
        values = np.concatenate(chunks)
        features.update({f"{channel}_mean": float(values.mean()), f"{channel}_std": float(values.std()),
                         f"{channel}_abs_q50": float(np.quantile(np.abs(values), .5)),
                         f"{channel}_abs_q90": float(np.quantile(np.abs(values), .9))})
    features["grad_preclip_global_norm"] = float(engine.telemetry[-1]["gradient_norm"])
    losses = validation_token_losses(engine)
    features.update(loss_mean=float(losses.mean()), loss_std=float(losses.std()), loss_min=float(losses.min()), loss_max=float(losses.max()))
    for quantile in (.1, .25, .5, .75, .9, .95, .99):
        features[f"loss_q{round(100*quantile):02d}"] = float(np.quantile(losses, quantile))
    if not all(math.isfinite(x) for x in features.values()):
        raise FloatingPointError("Nonfinite cutoff state feature")
    _assert_equal(before, engine.snapshot(), 0.)
    return features


def _synchronize(device):
    if device.startswith("cuda"):
        _torch().cuda.synchronize(device)


def _save_checkpoint(path, state):
    with Path(path).open("xb") as stream:
        _torch().save(state, stream)


def _core_state(state):
    return {k: v for k, v in state.items() if k not in ("curve", "telemetry")}


def collect_one(row, data, data_metadata, output, device, *, verify=False, plan_sha256=None):
    validate_plan([row])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run_id = row["run_id"]
    if any((output/f"{run_id}{suffix}").exists() for suffix in (".json", ".cutoff.pt", ".final.pt", ".failed.json", ".failed.pt")):
        raise FileExistsError(f"Existing artifacts for {run_id}; choose a new run_id/output")
    write_json(output/f"{run_id}.attempt.json", {**row, "status": "started", "plan_sha256": plan_sha256,
                                              "started_at_utc": datetime.now(timezone.utc).isoformat()})
    config, engine = config_for(row, device), None
    start = time.perf_counter()
    try:
        engine = Engine(config, data)
        prefix_steps, future_steps = observation_steps(row["steps"])
        for step in prefix_steps:
            engine.train_to(step)
        prefix = [float(x["value"]) for x in engine.curve]
        cutoff = engine.snapshot()
        cutoff_path = output/f"{run_id}.cutoff.pt"
        _save_checkpoint(cutoff_path, cutoff)
        _synchronize(device)
        feature_start = time.perf_counter()
        state = state_features(engine)
        _synchronize(device)
        feature_seconds = time.perf_counter()-feature_start
        future = []
        for step in future_steps:
            engine.train_to(step)
            future.append(float(engine.curve[-1]["value"]))
        final = engine.snapshot()
        final_path = output/f"{run_id}.final.pt"
        _save_checkpoint(final_path, final)
        verification = {"requested": verify, "cutoff_feature_logging_state_unchanged": True}
        verify_start = time.perf_counter()
        if verify:
            # Only our newly written, trusted local checkpoint is deserialized.
            loaded = _torch().load(cutoff_path, map_location="cpu", weights_only=False)
            replay = Engine(config, data, loaded)
            replay_future = []
            for step in future_steps:
                replay.train_to(step)
                replay_future.append(float(replay.curve[-1]["value"]))
            _assert_equal(future, replay_future, 0.)
            _assert_equal(final, replay.snapshot(), 0.)
            uninstrumented = Engine(config, data)
            uninstrumented.train_to(row["steps"])
            _assert_equal(_core_state(final), _core_state(uninstrumented.snapshot()), 0.)
            verification.update(saved_checkpoint_suffix_exact=True, saved_checkpoint_final_state_exact=True,
                                logging_vs_uninstrumented_final_core_exact=True, absolute_tolerance=0.)
        _synchronize(device)
        result = {**row, "status": "completed", "prefix": prefix, "future": future, "state": state,
                  "prefix_steps": prefix_steps, "future_steps": future_steps, "cutoff_step": prefix_steps[-1],
                  "elapsed_s": time.perf_counter()-start, "state_logging_s": feature_seconds,
                  "verification_s": time.perf_counter()-verify_start if verify else 0., "verification": verification,
                  "optimizer_steps_executed": row["steps"]*(3 if verify else 1)-(prefix_steps[-1] if verify else 0),
                  "plan_sha256": plan_sha256, "data": data_metadata, "config": config,
                  "data_source": {"repository": "Salesforce/wikitext", "config": "wikitext-2-raw-v1",
                                  "revision": "b08601e04326c79dfdd32d625aee71d232d685c3", "tokenizer": "byte256-v1"},
                  "metric": "validation_cross_entropy_nats_per_byte", "evaluation_tokens": 8*4*64,
                  "state_definition": "Post-update 5% state; per-layer clipped last-update gradients, preclip global norm, Adam first/second moments, fixed validation token-loss distribution",
                  "checkpoints": {"cutoff": {"file": cutoff_path.name, "sha256": file_sha(cutoff_path)},
                                  "final": {"file": final_path.name, "sha256": file_sha(final_path)}},
                  "environment": {"python": platform.python_version(), "torch": _torch().__version__,
                                  "cuda": _torch().version.cuda, "device": device,
                                  "device_name": _torch().cuda.get_device_name(device) if device.startswith("cuda") else platform.processor()},
                  "source_sha256": {"trajectory_collect.py": file_sha(__file__),
                                    "branching.py": file_sha(Path(__file__).with_name("branching.py"))}}
        if len(prefix) != 4 or len(future) != 19:
            raise AssertionError("Unexpected observation grid")
        write_json(output/f"{run_id}.json", result)
        return result
    except BaseException as exc:
        failure = {**row, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                   "elapsed_s": time.perf_counter()-start, "completed_steps": engine.step if engine else 0}
        if engine is not None:
            try:
                path = output/f"{run_id}.failed.pt"
                _save_checkpoint(path, engine.snapshot())
                failure["checkpoint"] = path.name
            except Exception as snapshot_error:
                failure["checkpoint_error"] = str(snapshot_error)
        write_json(output/f"{run_id}.failed.json", failure)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    selected = select_shard(json.loads(args.plan.read_text()), args.shard, args.shards)
    if args.verify and len(selected) != 1:
        parser.error("--verify requires exactly one run in the selected shard")
    if args.device != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        parser.error("device must be cpu, cuda or cuda:N")
    data, metadata = load_data(args.data)
    for row in selected:
        result = collect_one(row, data, metadata, args.output, args.device, verify=args.verify, plan_sha256=file_sha(args.plan))
        print(json.dumps({"run_id": row["run_id"], "status": result["status"], "elapsed_s": result["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
