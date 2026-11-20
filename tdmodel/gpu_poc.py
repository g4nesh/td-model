"""Bounded, resumable orchestration of the real-text intervention feasibility study.

Run ``python -m tdmodel.gpu_poc --help``. Planning never requires a GPU.
Completed parent shards are reusable; incomplete shards are retained and block
automatic retry so their cost and failures cannot silently disappear.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import fcntl
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

from .branching import collect, preflight

LR_VALUES = (0.0003, 0.0006, 0.0012, 0.0024)
WD_VALUES = (0.03, 0.1, 0.3)
RECIPES = tuple((lr, wd) for lr in LR_VALUES for wd in WD_VALUES)
VALIDATION_RECIPES = (3, 8)
TEST_RECIPES = (1, 10)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def base_config(data_dir, device="cuda:0"):
    root = Path(data_dir).resolve()
    return {
        "seed": 0, "device": device, "threads": 2, "precision": "float32",
        "model": {"width": 128, "heads": 4, "layers": 4, "context_length": 256, "dropout": 0.1},
        "data": {"kind": "text", "name": "wikitext-2-raw-v1", "license": "CC-BY-SA-3.0; see dataset source card",
                 **{f"{part}_path": str(root / f"{part}.txt") for part in ("train", "validation", "test")}},
        "optimizer": {"learning_rate": 0.0006, "weight_decay": 0.1, "betas": [0.9, 0.95], "clip_norm": 1.0},
        "training": {"steps": 1000, "batch_size": 8, "eval_every": 50, "eval_batches": 16,
                     "warmup_steps": 50, "final_lr_ratio": 0.1},
        "checkpoints": [0.3, 0.6],
        "actions": {"lr_multipliers": [0.5, 1.0, 2.0], "wd_multipliers": [1.0]},
        "verification_atol": 0.0,
    }


def grid(config):
    """Replicated recipe groups, ordered with the complete small cohort first."""
    result = []
    for scale, width in (("small", 128), ("large", 256)):
        for index, (lr, wd) in enumerate(RECIPES):
            for replicate, seed in enumerate((101 + 17 * index, 202 + 17 * index)):
                cfg = copy.deepcopy(config)
                cfg["seed"] = seed
                cfg["model"]["width"] = width
                cfg["optimizer"].update(learning_rate=lr, weight_decay=wd)
                cfg["metadata"] = {"poc_recipe_index": index, "poc_scale": scale, "poc_replicate": replicate}
                result.append((f"{scale}-recipe-{index:02d}-replicate-{replicate}", cfg))
    return result


def choose_checkpoints(profile_seconds, remaining_seconds):
    """Inclusive measured 2.5-equivalent profiles, with 25% safety margin.

    Each profile executes a full parent and all three continuations from 50%.
    Each size in the main grid has 24 parents. Verification/setup overhead in
    profiles is scaled too, making this conservative when such overhead matters.
    """
    if (set(profile_seconds) != {"small", "large"}
            or any(not math.isfinite(v) or v <= 0 for v in profile_seconds.values())
            or not math.isfinite(remaining_seconds)):
        raise ValueError("Both completed, positive-duration profiles are required")
    proposals = []
    for checkpoints in ([0.3, 0.6], [0.5]):
        equivalents = 24 * (1 + 3 * sum(1 - point for point in checkpoints))
        estimate = sum(profile_seconds.values()) * equivalents / 2.5
        guarded = 1.25 * estimate + 60
        proposal = {"checkpoints": checkpoints, "estimated_collection_seconds": estimate,
                    "guarded_estimate_seconds": guarded, "remaining_seconds_at_decision": remaining_seconds}
        proposals.append(proposal)
        if guarded <= remaining_seconds:
            return {"status": "fits", **proposal, "considered": proposals}
    return {"status": "does_not_fit", "considered": proposals}


def _hardware():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run the real GPU study on CPU")
    proc = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv"],
                          capture_output=True, text=True, timeout=15, check=True)
    return {"nvidia_smi": proc.stdout, "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
            "visible_device_count": torch.cuda.device_count()}


def _completed(path, expected_config=None):
    manifest = path / "manifest.json"
    if not manifest.exists():
        if path.exists() and any(path.iterdir()):
            raise RuntimeError(f"Incomplete shard retained at {path}; inspect before an explicitly budgeted retry")
        return None
    value = json.loads(manifest.read_text())
    if value.get("status") != "completed":
        raise RuntimeError(f"Non-completed shard retained at {path}; automatic retry is disabled")
    if value["records_sha256"] != _sha(path / "records.jsonl"):
        raise ValueError(f"Completed shard record hash mismatch: {path}")
    if expected_config is not None:
        saved_config = json.loads((path / "config.json").read_text())
        saved_hash = hashlib.sha256(json.dumps(saved_config, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if value["config_hash"] != saved_hash:
            raise ValueError(f"Completed shard configuration hash mismatch: {path}")
        saved_config.pop("max_wall_seconds", None)
        expected = {k: v for k, v in expected_config.items() if k != "max_wall_seconds"}
        if saved_config != expected:
            raise ValueError(f"Completed shard configuration differs from study plan: {path}")
        if value["implementation_sha256"] != _sha(Path(__file__).with_name("branching.py")):
            raise ValueError(f"Completed shard used a different collector implementation: {path}")
    return value


def signal_summary(records_path):
    """Describe a development checkpoint's paired effects; no significance claim."""
    rows = [json.loads(line) for line in Path(records_path).read_text().splitlines() if line.strip()]
    actions = {}
    for row in rows:
        meta = row["metadata"]
        if row["outcome"]["status"] != "completed" or meta.get("continuation_seed") is None:
            continue
        action = str(meta["action"]["lr_multiplier"])
        actions.setdefault(action, []).append(float(meta["benefit"]))
    return {"status": "descriptive_only", "source_records": len(rows), "actions": {
        action: {"continuation_replicates": len(values), "mean_paired_benefit": statistics.mean(values),
                 "sample_std_paired_benefit": statistics.stdev(values) if len(values) > 1 else None,
                 "paired_benefits": values} for action, values in actions.items()},
        "limitations": ["Three continuation seeds at one development checkpoint do not characterize broad stochastic uncertainty.",
                        "These development outcomes are excluded from fitting and final evaluation."]}


def run(output_dir, data_dir, *, mode="all", device="cuda:0", budget_seconds=14400):
    if not math.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("budget_seconds must be positive")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive OS lock is released on process exit, including abnormal exits.
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(output, data_dir, mode, device, budget_seconds)


def _run_locked(output, data_dir, mode, device, budget_seconds):
    if mode not in ("plan", "profile", "collect", "all"):
        raise ValueError("Unknown study mode")
    config = base_config(data_dir, device)
    package = Path(__file__).parent
    identity = {
        "protocol": "tdmodel-wikitext2-lr-poc-v1", "base_config": config, "budget_seconds": budget_seconds,
        "data_sha256": {p: _sha(config["data"][f"{p}_path"]) for p in ("train", "validation", "test")},
        "implementation_sha256": {p.name: _sha(p) for p in sorted(package.glob("*.py"))},
        "split": {"validation_recipe_indices": list(VALIDATION_RECIPES), "test_recipe_indices": list(TEST_RECIPES),
                  "all_large_models": "test_only", "all_replicates_and_branches_stay_together": True},
    }
    plan_path = output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != identity:
            raise ValueError("Plan/code/data/budget changed; use a fresh output directory")
    else:
        if any(p.name != ".lock" for p in output.iterdir()):
            raise ValueError("Nonempty output has no study plan; refusing to adopt existing artifacts")
        _write(plan_path, identity)
        _write(output / "grid-preflight.json", preflight({**config, "parents": [cfg for _, cfg in grid(config)]}))
    if mode == "plan":
        return {"status": "planned", "output": str(output), "parents": 48, "maximum_branch_outcomes": 288}
    if not device.startswith("cuda"):
        raise ValueError("Actual study execution requires a CUDA device")

    # Historical elapsed time is charged on resume. A hard-killed active session
    # has unknown duration and blocks automatic resume instead of guessing its cost.
    ledger_path = output / "budget.json"
    if not ledger_path.exists() and any(p.name not in (".lock", "plan.json", "grid-preflight.json") for p in output.iterdir()):
        raise RuntimeError("Existing run artifacts have no budget ledger; refusing to reset elapsed compute accounting")
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"charged_seconds": 0.0, "active": False}
    if not math.isfinite(ledger["charged_seconds"]) or ledger["charged_seconds"] < 0:
        raise ValueError("Invalid elapsed time in study budget ledger")
    if ledger["active"]:
        raise RuntimeError("Previous process ended without closing its budget ledger; reconcile elapsed time before resuming")
    remaining = budget_seconds - ledger["charged_seconds"]
    if remaining <= 0:
        raise RuntimeError("Study compute-time budget exhausted")
    started = time.perf_counter()
    deadline = started + remaining
    ledger["active"] = True
    ledger["active_started_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    ledger["active_pid"] = os.getpid()
    _write(ledger_path, ledger)
    try:
        _write(output / "hardware.json", _hardware())
        profile_seconds = {}
        for scale, width in (("small", 128), ("large", 256)):
            path = output / f"profile-{scale}"
            cfg = copy.deepcopy(config)
            cfg["seed"] = 9001
            cfg["model"]["width"] = width
            cfg["checkpoints"] = [0.5]
            cfg["metadata"] = {"poc_phase": "profile", "poc_scale": scale}
            manifest = _completed(path, cfg)
            if manifest is None:
                if mode == "collect":
                    raise RuntimeError("Run profile or all mode before collection")
                cfg["max_wall_seconds"] = min(300, deadline - time.perf_counter())
                if cfg["max_wall_seconds"] <= 0:
                    raise RuntimeError("Budget exhausted before profiling")
                manifest = collect(cfg, path)
                if manifest["status"] != "completed":
                    return {"status": "profile_incomplete", "path": str(path)}
            profile_seconds[scale] = manifest["total_collection_wall_seconds"]
        signal_path = output / "signal-check"
        signal_config = copy.deepcopy(config)
        signal_config["seed"] = 9002
        signal_config["checkpoints"] = [0.5]
        signal_config["continuation_seeds"] = [3101, 3102, 3103]
        signal_config["metadata"] = {"poc_phase": "development_signal", "poc_scale": "small"}
        signal_manifest = _completed(signal_path, signal_config)
        if signal_manifest is None:
            if mode == "collect":
                raise RuntimeError("Complete the development signal check in profile or all mode first")
            signal_config["max_wall_seconds"] = min(300, deadline - time.perf_counter())
            if signal_config["max_wall_seconds"] <= 0:
                raise RuntimeError("Budget exhausted before development signal check")
            signal_manifest = collect(signal_config, signal_path)
            if signal_manifest["status"] != "completed":
                return {"status": "signal_check_incomplete", "path": str(signal_path)}
        _write(output / "signal-summary.json", signal_summary(signal_path / "records.jsonl"))
        decision_path = output / "collection-decision.json"
        if decision_path.exists():
            decision = json.loads(decision_path.read_text())
        else:
            decision = choose_checkpoints(profile_seconds, deadline - time.perf_counter())
            _write(decision_path, decision)
        if decision["status"] != "fits" or mode == "profile":
            return {"status": "profiled", "decision": decision, "output": str(output)}
        config["checkpoints"] = decision["checkpoints"]
        paths = []
        for label, cfg in grid(config):
            path = output / "parents" / label
            manifest = _completed(path, cfg)
            if manifest is None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return {"status": "budget_exhausted", "completed_parent_shards": len(paths)}
                cfg["max_wall_seconds"] = remaining
                print(f"Collecting {label}; {remaining:.0f}s remain", flush=True)
                manifest = collect(cfg, path)
                if manifest["status"] != "completed":
                    return {"status": "collection_incomplete", "path": str(path), "completed_parent_shards": len(paths)}
            paths.append(path)
        # No profiles enter the scientific dataset. Preserve all outcomes,
        # including failed branch records, in the combined immutable artifact.
        records_path = output / "records.jsonl"
        temporary = output / "records.jsonl.tmp"
        with temporary.open("wb") as stream:
            for path in paths:
                stream.write((path / "records.jsonl").read_bytes())
        if records_path.exists():
            if _sha(records_path) != _sha(temporary):
                temporary.unlink()
                raise ValueError("Existing combined records differ from completed parent shards")
            temporary.unlink()
        else:
            temporary.replace(records_path)
        summary = {"status": "collection_completed", "parent_shards": len(paths),
                   "records_sha256": _sha(records_path), "records": sum(1 for _ in records_path.open()),
                   "test_text_used": False, "evaluation_command":
                   f"python -m tdmodel.poc_evaluation --help", "decision": decision}
        _write(output / "collection-summary.json", summary)
        return summary
    finally:
        ledger["charged_seconds"] += time.perf_counter() - started
        ledger["active"] = False
        ledger["closed_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        _write(ledger_path, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "profile", "collect", "all"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/gpu-poc-text"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--budget-seconds", type=float, default=14400)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.data, mode=args.mode, device=args.device,
                         budget_seconds=args.budget_seconds), indent=2))


if __name__ == "__main__":
    main()
