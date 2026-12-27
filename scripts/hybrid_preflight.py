"""Actual-CUDA resume, sibling and measurement checks for all three models.

CUDA_VISIBLE_DEVICES=0 python -m scripts.hybrid_preflight ROOT
Creates env.json and exactly three profile-ARCH.pt/profile-ARCH.json pairs.
Existing outputs are never overwritten. No study outcomes are opened.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from tdmodel import hybrid_engine as hybrid
from tdmodel.branching import _assert_equal, _configure_runtime, _torch
from tdmodel.trajectory_collect import load_data, write_json, file_sha, _save_checkpoint


def now():
    return datetime.now(timezone.utc).isoformat()


def sources():
    names = ("tdmodel/hybrid_engine.py", "scripts/hybrid_preflight.py", "tdmodel/architecture_models.py",
             "tdmodel/architecture_collect.py", "tdmodel/transition_state.py", "tdmodel/trajectory_collect.py",
             "tdmodel/horizon_collect.py", "tdmodel/branching.py")
    repo = Path(__file__).resolve().parents[1]
    return {name: file_sha(repo/name) for name in names}


def profile(cfg, data, checkpoint_path, *, cutoff=80, stop=320):
    """Exercise saved checkpoint bytes and return a receipt; one checkpoint only."""
    torch = _torch()
    start, begun = time.monotonic(), now()
    cuda = cfg["device"].startswith("cuda")
    sync = lambda: torch.cuda.synchronize(cfg["device"]) if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats(cfg["device"])
    sync(); timed = time.monotonic()
    original = hybrid.engine(cfg, data)
    for step in (cutoff//4, cutoff//2, cutoff):
        original.train_to(step)
    sync(); prefix_seconds = time.monotonic()-timed
    before = original.snapshot()
    gradients = [p.grad.detach().clone() for p in original.model.parameters()]
    state_start = time.monotonic()
    features = hybrid.measure(original)
    sync(); state_seconds = time.monotonic()-state_start
    _assert_equal(before, original.snapshot(), 0.)
    for expected, parameter in zip(gradients, original.model.parameters()):
        _assert_equal(expected, parameter.grad, 0.)
    _save_checkpoint(checkpoint_path, before)
    checkpoint_sha = file_sha(checkpoint_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    _assert_equal(before, saved, 0.)
    untouched = copy.deepcopy(saved)
    sync(); timed = time.monotonic()
    original.train_to(stop)
    sync(); suffix_seconds = time.monotonic()-timed
    final = original.snapshot()
    parameters = sum(p.numel() for p in original.model.parameters())
    del original, gradients
    resumed = hybrid.engine(cfg, data, saved)
    resumed.train_to(stop)
    _assert_equal(final, resumed.snapshot(), 0.)
    del resumed
    # A-B-A: A is the unchanged continuation, B changes both action factors.
    sibling = hybrid.engine(cfg, data, saved)
    sibling.action = {"lr_multiplier": .5, "wd_multiplier": 2.}
    sibling.train_to(min(stop, cutoff+40))
    del sibling
    replay = hybrid.engine(cfg, data, saved)
    replay.train_to(stop)
    _assert_equal(final, replay.snapshot(), 0.)
    _assert_equal(untouched, saved, 0.)
    _assert_equal(before, torch.load(checkpoint_path, map_location="cpu", weights_only=False), 0.)
    if file_sha(checkpoint_path) != checkpoint_sha:
        raise ValueError("Saved checkpoint bytes changed")
    sync()
    peak = torch.cuda.max_memory_allocated(cfg["device"]) if cuda else None
    return {"schema_version": 1, "architecture": cfg["metadata"]["architecture"], "config": cfg,
            "checks": "passed", "absolute_tolerance": 0.,
            "verification": {"saved_checkpoint_matches_snapshot": True, "unchanged_resume_equal": True,
                "sibling_order_independent": True, "checkpoint_unmodified": True,
                "measurement_snapshot_unchanged": True, "measurement_gradients_unchanged": True},
            "parameters": parameters, "gradient": features, "curve": final["curve"],
            "checkpoint": {"file": checkpoint_path.name, "sha256": checkpoint_sha, "step": cutoff},
            "profile_stop_step": stop, "started_utc": begun, "completed_utc": now(),
            "elapsed_s": time.monotonic()-start, "prefix_s": prefix_seconds, "suffix_s": suffix_seconds,
            "state_s": state_seconds, "suffix_updates_per_second": (stop-cutoff)/suffix_seconds,
            "peak_allocated_cuda_bytes": peak,
            "state_core_definition": "recurrent stack" if cfg["metadata"]["architecture"] != "tcn" else "causal convolution residual blocks including per-token norms",
            "scope": "Same-device float32 restoration and read-only state check; no predictor accuracy claim"}


def run(root):
    root = Path(root)
    expected = [root/"env.json"] + [root/f"profile-{arch}.{ext}" for arch in hybrid.SPECS for ext in ("pt", "json")]
    if any(path.exists() for path in expected) or (root.exists() and list(root.glob("*.pt"))):
        raise ValueError("Preflight outputs already exist; use a fresh directory")
    root.mkdir(parents=True, exist_ok=True)
    first = hybrid.config(dict(architecture="gru", cell="gru", steps=1600, lr=.001, wd=.075,
                               seed=150000, schedule="cosine", run_id="profile-gru"))
    torch = _configure_runtime(first)
    if not torch.cuda.is_available():
        raise ValueError("This preflight requires CUDA")
    data, metadata = load_data(Path("data/gpu-poc-text-20261120"))
    code = sources()
    environment = dict(schema_version=1, created_utc=now(), python=platform.python_version(),
                       torch=str(torch.__version__), cuda=str(torch.version.cuda), numpy=np.__version__,
                       gpu=torch.cuda.get_device_name(), device="cuda", visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                       cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                       deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                       cudnn_deterministic=torch.backends.cudnn.deterministic,
                       cudnn_benchmark=torch.backends.cudnn.benchmark, data=metadata, source_sha256=code)
    write_json(root/"env.json", environment)
    results = []
    for index, architecture in enumerate(hybrid.SPECS):
        row = dict(architecture=architecture, cell=architecture, steps=1600, lr=.001, wd=.075,
                   seed=150000+index, schedule="cosine", run_id="profile-"+architecture)
        cfg = hybrid.config(row)
        receipt = profile(cfg, data, root/f"profile-{architecture}.pt")
        if receipt["parameters"] != hybrid.SPECS[architecture]["parameters"]:
            raise ValueError("Parameter count differs from matched architecture specification")
        receipt.update(data=metadata, source_sha256=code)
        write_json(root/f"profile-{architecture}.json", receipt)
        result = {key: receipt[key] for key in ("architecture", "parameters", "checks", "elapsed_s", "prefix_s", "suffix_s", "suffix_updates_per_second", "peak_allocated_cuda_bytes")}
        print(json.dumps(result, allow_nan=False), flush=True)
        results.append(result)
        torch.cuda.empty_cache()
    return {"status": "passed", "profiles": results, "checkpoint_files": 3,
            "elapsed_s": sum(row["elapsed_s"] for row in results)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.root), allow_nan=False))
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
