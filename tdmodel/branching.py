"""Measured, full-state checkpoint branching for a small causal language model.

This runner uses float32, one process and AdamW. Synthetic tokens are explicitly
an engineering fixture, never evidence of performance on real language tasks.
Only locally generated checkpoints are deserialized (torch pickle is not a safe
format for untrusted checkpoints).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install the optional training dependency: pip install '.[train]'") from exc
    return torch


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = _merge(result.get(key, {}), value) if isinstance(value, dict) else copy.deepcopy(value)
    return result


DEFAULT = {
    "seed": 0, "device": "cpu", "threads": 1, "precision": "float32",
    "model": {"width": 32, "heads": 4, "layers": 2, "context_length": 32, "dropout": 0.1},
    "data": {"kind": "synthetic", "name": "synthetic-byte-fixture", "length": 4096},
    "optimizer": {"learning_rate": 0.001, "weight_decay": 0.1, "betas": [0.9, 0.95], "clip_norm": 1.0},
    "training": {"steps": 40, "batch_size": 4, "eval_every": 5, "eval_batches": 2,
                 "warmup_steps": 2, "final_lr_ratio": 0.1},
    "checkpoints": [0.25, 0.5, 0.75],
    "actions": {"lr_multipliers": [0.5, 1.0, 2.0], "wd_multipliers": [0.5, 1.0, 2.0]},
    "verification_atol": 0.0,
    "max_wall_seconds": None,
    "continuation_seeds": [],
    "metadata": {},
}


class WallTimeBudgetExceeded(TimeoutError):
    """Cooperative budget termination, not a model divergence."""


def _check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise WallTimeBudgetExceeded("Collection wall-time budget reached")


def _cpu_copy(value):
    """Keep snapshots off the accelerator, including optimizer counters and RNG."""
    torch = _torch()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def _configure_runtime(config):
    # Set this before any cuBLAS handle can be created. A preexisting conflicting
    # setting fails closed rather than silently weakening reproducibility.
    is_cuda = config["device"].startswith("cuda")
    if is_cuda:
        workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if workspace not in (":4096:8", ":16:8"):
            raise ValueError("CUDA determinism requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 before CUDA initialization")
    torch = _torch()
    torch.set_num_threads(config["threads"])
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    if is_cuda:
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        selected = torch.device(config["device"])
        # Bare "cuda" consistently means the first visible device, independent
        # of which parent happened to run immediately before this one.
        torch.cuda.set_device(0 if selected.index is None else selected.index)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Explicit math SDPA avoids fused attention changing kernels between
        # training/evaluation or selecting a nondeterministic backward kernel.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    return torch


def _parents(config):
    if any("max_wall_seconds" in p for p in config.get("parents", [])):
        raise ValueError("max_wall_seconds is a collection-wide limit; set it at the top level")
    common = _merge(DEFAULT, {k: v for k, v in config.items() if k != "parents"})
    return [_merge(common, override) for override in config.get("parents", [{}])]


def _validate(config):
    model, train, opt = (config[k] for k in ("model", "training", "optimizer"))
    if config["precision"] != "float32":
        raise ValueError("This runner supports float32 only; AMP is not silently enabled.")
    device = config["device"]
    if not isinstance(device, str) or not (device == "cpu" or device == "cuda" or
                                           (device.startswith("cuda:") and device[5:].isdigit())):
        raise ValueError("device must be cpu, cuda or cuda:N")
    limit = config.get("max_wall_seconds")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0):
        raise ValueError("max_wall_seconds must be a positive finite number or null")
    continuation_seeds = config.get("continuation_seeds", [])
    if (not isinstance(continuation_seeds, list) or
            any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32 for s in continuation_seeds) or
            len(set(continuation_seeds)) != len(continuation_seeds)):
        raise ValueError("continuation_seeds must contain unique integers in [0, 2**32)")
    if not isinstance(config.get("metadata", {}), dict):
        raise ValueError("metadata must be an object")
    for val in (model["width"], model["heads"], model["layers"], model["context_length"],
                train["steps"], train["batch_size"], train["eval_every"], train["eval_batches"], config["threads"]):
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise ValueError("Model and training dimensions must be positive integers")
    if model["width"] % model["heads"]:
        raise ValueError("width must be divisible by heads")
    if not 0 <= model["dropout"] < 1 or not 0 <= train["final_lr_ratio"] <= 1:
        raise ValueError("Invalid dropout or final_lr_ratio")
    if not 0 <= train["warmup_steps"] < train["steps"]:
        raise ValueError("warmup_steps must be smaller than steps")
    if any(not isinstance(opt[k], (int, float)) or not math.isfinite(opt[k]) or opt[k] <= 0
           for k in ("learning_rate", "weight_decay", "clip_norm")):
        raise ValueError("Learning rate, weight decay and clip norm must be positive")
    if len(opt["betas"]) != 2 or any(not math.isfinite(b) or not 0 <= b < 1 for b in opt["betas"]):
        raise ValueError("Adam betas must be finite in [0, 1)")
    if not isinstance(config["seed"], int) or not 0 <= config["seed"] < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    points = [int(train["steps"] * x) for x in config["checkpoints"]]
    if len(set(points)) != len(points) or not points or any(not 0 < x < train["steps"] for x in points):
        raise ValueError("Checkpoint fractions must yield distinct steps inside the training horizon")
    if not math.isfinite(config["verification_atol"]) or config["verification_atol"] < 0:
        raise ValueError("verification_atol must be nonnegative")
    for name in ("lr_multipliers", "wd_multipliers"):
        values = config["actions"][name]
        if len(values) != len(set(values)) or 1.0 not in values or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Action multipliers must be unique positive finite values including 1")
    if config["data"]["kind"] not in ("synthetic", "text"):
        raise ValueError("data.kind must be text or synthetic")
    return sorted(points)


def preflight(config: dict) -> dict:
    """Validate planned shapes/actions and count work without importing torch."""
    parents = _parents(config)
    if not parents:
        raise ValueError("At least one parent is required")
    rows = []
    fingerprints = set()
    for cfg in parents:
        checkpoints = _validate(cfg)
        fingerprint = _hash(cfg)
        if fingerprint in fingerprints:
            raise ValueError("Duplicate parent configuration, including seed")
        fingerprints.add(fingerprint)
        actions = len(cfg["actions"]["lr_multipliers"]) * len(cfg["actions"]["wd_multipliers"])
        replicas = 1 + len(cfg.get("continuation_seeds", []))
        steps = cfg["training"]["steps"]
        rows.append({"parent_config_hash": fingerprint, "checkpoints": checkpoints,
                     "branch_outcomes": actions * replicas * len(checkpoints), "continuation_replicas": replicas,
                     "parent_steps": steps, "branch_steps": actions * replicas * sum(steps - s for s in checkpoints)})
    return {"parents": len(parents), "branch_outcomes": sum(x["branch_outcomes"] for x in rows),
            "optimizer_steps": sum(x["parent_steps"] + x["branch_steps"] for x in rows),
            "rows": rows, "no_change_reuse": False,
            "limitations": ["Counts include executed no-change branches, but exclude the small verification fixture.",
                            "Counts are optimizer steps, not measured GPU-hours or a dollar estimate."]}


def _data(config):
    spec, ctx = config["data"], config["model"]["context_length"]
    if spec["kind"] == "synthetic":
        rng = np.random.default_rng(42017)
        arrays = {name: rng.integers(0, 32, int(spec["length"]), dtype=np.int64)
                  for name in ("train", "validation", "test")}
        version = _hash({k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()})
    else:
        paths = [Path(spec[f"{name}_path"]).resolve() for name in ("train", "validation", "test")]
        if len(set(paths)) != 3:
            raise ValueError("Provide three distinct, previously partitioned train/validation/test files")
        blobs = [path.read_bytes() for path in paths]
        hashes = [hashlib.sha256(blob).hexdigest() for blob in blobs]
        if len(set(hashes)) != 3:
            raise ValueError("Identical content in different dataset splits")
        arrays = {name: np.frombuffer(blob, dtype=np.uint8).astype(np.int64)
                  for name, blob in zip(("train", "validation", "test"), blobs)}
        version = _hash(hashes)
    if any(len(tokens) <= ctx + 1 for tokens in arrays.values()):
        raise ValueError("Each data partition must have more than context_length+1 byte tokens")
    return arrays, {"name": spec["name"], "version": version, "tokenizer": "byte256-v1"}


def _new_model(config):
    torch = _torch()
    spec = config["model"]

    class CausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Embedding(256, spec["width"])
            self.positions = torch.nn.Embedding(spec["context_length"], spec["width"])
            layer = torch.nn.TransformerEncoderLayer(spec["width"], spec["heads"],
                        dim_feedforward=4 * spec["width"], dropout=spec["dropout"],
                        activation="gelu", batch_first=True, norm_first=True)
            self.encoder = torch.nn.TransformerEncoder(layer, spec["layers"], enable_nested_tensor=False)
            self.norm = torch.nn.LayerNorm(spec["width"])
            self.output = torch.nn.Linear(spec["width"], 256, bias=False)

        def forward(self, x):
            positions = torch.arange(x.shape[1], device=x.device)
            h = self.tokens(x) + self.positions(positions)
            mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), diagonal=1)
            return self.output(self.norm(self.encoder(h, mask=mask)))

    return CausalLM().to(config["device"])


class Engine:
    """Single-process float32 engine with explicit schedule and random cursor."""

    def __init__(self, config, data, checkpoint=None, deadline=None):
        _check_deadline(deadline)
        torch = _configure_runtime(config)
        self.config, self.data = copy.deepcopy(config), data
        self.deadline = deadline
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.random.default_generator.manual_seed(config["seed"])
        if config["device"].startswith("cuda"):
            torch.cuda.manual_seed(config["seed"])
        self.model = _new_model(config)
        opt = config["optimizer"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=opt["learning_rate"],
                           weight_decay=opt["weight_decay"], betas=tuple(opt["betas"]), foreach=False)
        self.step = 0
        self.action = {"lr_multiplier": 1.0, "wd_multiplier": 1.0}
        self.data_rng = torch.Generator().manual_seed(config["seed"] + 781)
        self.samples_consumed = 0
        self.curve, self.telemetry = [], []
        if checkpoint is not None:
            self.restore(checkpoint)

    def snapshot(self):
        torch = _torch()
        return {"format_version": 1, "config_hash": _hash(self.config),
                "model": _cpu_copy(self.model.state_dict()), "optimizer": _cpu_copy(self.optimizer.state_dict()),
                "scheduler": {"step": self.step, "action": copy.deepcopy(self.action)},
                "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state().clone(),
                "rng_cuda": [torch.cuda.get_rng_state(self.config["device"]).cpu().clone()] if self.config["device"].startswith("cuda") else [],
                "rng_cuda_device": self.config["device"] if self.config["device"].startswith("cuda") else None,
                "data_rng": self.data_rng.get_state().clone(), "samples_consumed": self.samples_consumed,
                "scaler": None, "precision": "float32", "curve": copy.deepcopy(self.curve),
                "telemetry": copy.deepcopy(self.telemetry)}

    def restore(self, state):
        torch = _torch()
        if state["config_hash"] != _hash(self.config):
            raise ValueError("Checkpoint configuration hash mismatch")
        self.model.load_state_dict(copy.deepcopy(state["model"]))
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.step, self.action = state["scheduler"]["step"], copy.deepcopy(state["scheduler"]["action"])
        self.data_rng.set_state(state["data_rng"].cpu())
        self.samples_consumed = state["samples_consumed"]
        self.curve, self.telemetry = copy.deepcopy(state["curve"]), copy.deepcopy(state["telemetry"])
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"].cpu())
        if state["rng_cuda"]:
            if len(state["rng_cuda"]) != 1 or state.get("rng_cuda_device") != self.config["device"]:
                raise ValueError("Checkpoint must contain RNG for exactly the configured CUDA device")
            torch.cuda.set_rng_state(state["rng_cuda"][0].cpu(), self.config["device"])

    def learning_rate(self):
        schedule = self.config["training"]
        update = self.step + 1
        warmup = schedule["warmup_steps"]
        if update <= warmup:
            factor = update / max(1, warmup)
        else:
            progress = (update - warmup) / (schedule["steps"] - warmup)
            factor = schedule["final_lr_ratio"] + (1 - schedule["final_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2
        return self.config["optimizer"]["learning_rate"] * factor * self.action["lr_multiplier"]

    def reseed_continuation(self, seed):
        """Change only continuation randomness after full-state restore.

        Each action within a replica receives this same seed. Optimizer moments,
        weights, schedule progress and already observed telemetry stay unchanged.
        These controls are compared with each other, not the original parent.
        """
        torch = _torch()
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if self.config["device"].startswith("cuda"):
            torch.cuda.manual_seed(seed)
        self.data_rng.manual_seed(seed + 781)

    def _batch(self, split, starts):
        torch = _torch()
        ctx = self.config["model"]["context_length"]
        tokens = self.data[split]
        x = np.stack([tokens[i:i + ctx] for i in starts])
        y = np.stack([tokens[i + 1:i + ctx + 1] for i in starts])
        return (torch.tensor(x, device=self.config["device"]), torch.tensor(y, device=self.config["device"]))

    def evaluate(self, split="validation"):
        _check_deadline(self.deadline)
        torch = _torch()
        was_training = self.model.training
        self.model.eval()
        train, ctx = self.config["training"], self.config["model"]["context_length"]
        count = train["batch_size"] * train["eval_batches"]
        starts = np.linspace(0, len(self.data[split]) - ctx - 1, num=count, dtype=int)
        losses = []
        with torch.no_grad():
            for offset in range(0, count, train["batch_size"]):
                _check_deadline(self.deadline)
                x, y = self._batch(split, starts[offset:offset + train["batch_size"]])
                loss = torch.nn.functional.cross_entropy(self.model(x).reshape(-1, 256), y.reshape(-1))
                losses.append(float(loss))
        self.model.train(was_training)
        value = float(np.mean(losses))
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite evaluation loss")
        return value

    def train_to(self, stop, checkpoint_steps=()):
        _check_deadline(self.deadline)
        torch = _torch()
        if not self.step <= stop <= self.config["training"]["steps"]:
            raise ValueError("Invalid continuation endpoint")
        snapshots = {}
        cfg, ctx = self.config["training"], self.config["model"]["context_length"]
        self.model.train()
        if not self.curve:
            self.curve.append({"step": 0.0, "value": self.evaluate()})
        while self.step < stop:
            _check_deadline(self.deadline)
            starts = torch.randint(0, len(self.data["train"]) - ctx, (cfg["batch_size"],), generator=self.data_rng).tolist()
            x, y = self._batch("train", starts)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate()
                group["weight_decay"] = self.config["optimizer"]["weight_decay"] * self.action["wd_multiplier"]
            self.optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(self.model(x).reshape(-1, 256), y.reshape(-1))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["optimizer"]["clip_norm"], error_if_nonfinite=True)
            self.optimizer.step()
            self.step += 1
            self.samples_consumed += cfg["batch_size"]
            _check_deadline(self.deadline)
            if self.step % cfg["eval_every"] == 0 or self.step in checkpoint_steps or self.step == stop:
                val = self.evaluate()
                if not self.curve or self.curve[-1]["step"] != self.step:
                    self.curve.append({"step": float(self.step), "value": val})
                self.telemetry.append({"step": self.step, "train_loss": float(loss.detach()), "gradient_norm": float(grad_norm),
                                       "weight_norm": math.sqrt(sum(float(p.detach().square().sum()) for p in self.model.parameters())),
                                       "learning_rate": self.optimizer.param_groups[0]["lr"]})
            if self.step in checkpoint_steps:
                snapshots[self.step] = self.snapshot()
        return snapshots


def _assert_equal(left, right, atol=0.0, path="state"):
    torch = _torch()
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or not torch.allclose(left, right, atol=atol, rtol=0):
            raise AssertionError(f"Checkpoint restoration mismatch: {path}")
    elif isinstance(left, np.ndarray):
        if not np.array_equal(left, right):
            raise AssertionError(f"Checkpoint restoration mismatch: {path}")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f"Checkpoint keys mismatch: {path}")
        for key in left:
            _assert_equal(left[key], right[key], atol, f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError(f"Checkpoint sequence mismatch: {path}")
        for i, (a, b) in enumerate(zip(left, right)):
            _assert_equal(a, b, atol, f"{path}.{i}")
    elif isinstance(left, float):
        if not math.isclose(left, right, abs_tol=atol, rel_tol=0):
            raise AssertionError(f"Checkpoint numeric mismatch: {path}")
    elif left != right:
        raise AssertionError(f"Checkpoint value mismatch: {path}")


def verify_restoration(config=None, deadline=None):
    """Check stochastic full-state resume and A-B-A isolation before collection."""
    cfg = _merge(DEFAULT, {"model": {"width": 16, "layers": 1, "context_length": 8},
                          "training": {"steps": 8, "batch_size": 2, "eval_every": 2, "eval_batches": 1},
                          "data": {"length": 256}})
    cfg = _merge(cfg, config or {})
    _validate(cfg)
    data, _ = _data(cfg)
    engine = Engine(cfg, data, deadline=deadline)
    checkpoints = [cfg["training"]["steps"] // 2]
    checkpoint = engine.train_to(cfg["training"]["steps"], checkpoints)[checkpoints[0]]
    final = engine.snapshot()
    resumed = Engine(cfg, data, checkpoint, deadline=deadline)
    resumed.train_to(cfg["training"]["steps"])
    _assert_equal(final, resumed.snapshot(), cfg["verification_atol"])
    original = copy.deepcopy(checkpoint)
    a = Engine(cfg, data, checkpoint, deadline=deadline)
    a.action = {"lr_multiplier": 0.5, "wd_multiplier": 2.0}
    a.train_to(cfg["training"]["steps"])
    a_state = a.snapshot()
    b = Engine(cfg, data, checkpoint, deadline=deadline)
    b.action = {"lr_multiplier": 2.0, "wd_multiplier": 0.5}
    b.train_to(cfg["training"]["steps"])
    a_again = Engine(cfg, data, checkpoint, deadline=deadline)
    a_again.action = {"lr_multiplier": 0.5, "wd_multiplier": 2.0}
    a_again.train_to(cfg["training"]["steps"])
    _assert_equal(a_state, a_again.snapshot(), cfg["verification_atol"])
    _assert_equal(original, checkpoint)
    return {"unchanged_resume_equal": True, "sibling_order_independent": True, "checkpoint_unmodified": True,
            "absolute_tolerance": cfg["verification_atol"], "dropout": cfg["model"]["dropout"],
            "precision": "float32", "device": cfg["device"],
            "scope": "single-process deterministic fixture", "fixture_config": cfg}


def _json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _record(cfg, dataset, parent_id, checkpoint, action, branch, status, elapsed, failure=None, continuation_seed=None):
    base_recipe = {"optimizer": "adamw", **cfg["optimizer"],
                   "batch_size": cfg["training"]["batch_size"], "schedule": "linear_warmup_cosine",
                   "warmup_steps": cfg["training"]["warmup_steps"], "final_lr_ratio": cfg["training"]["final_lr_ratio"]}
    group = _hash({"model": cfg["model"], "dataset": dataset, "recipe": base_recipe, "training": cfg["training"]})
    cp_step = checkpoint["scheduler"]["step"]
    payload = {"parent": parent_id, "checkpoint": cp_step, "action": action, "continuation_seed": continuation_seed}
    value = branch.curve[-1]["value"] if status == "completed" else None
    return {"schema_version": 1, "run_id": "branches:" + _hash(payload), "group_id": "branches:" + group,
        "parent_run_id": parent_id,
        "source": {"name": "tdmodel-branches", "url": "urn:tdmodel:generated-branches:v1",
                   "revision": "branch-runner-v1:" + _hash(cfg), "artifact_sha256": _hash(payload),
                   "license": cfg["data"].get("license", "unspecified")},
        "experiment_type": "controlled_intervention",
        "model": {"family": "tdmodel-causal-transformer", "parameter_count": sum(p.numel() for p in branch.model.parameters()), **cfg["model"]},
        "dataset": dataset, "recipe": {**base_recipe, **action, "intervention_step": cp_step}, "recipe_family": "adamw-lr-wd-intervention",
        "metric": {"name": "cross_entropy", "split": "validation", "direction": "min", "unit": "nats_per_byte"},
        "budget": {"axis": "steps", "planned": cfg["training"]["steps"]},
        "curve": branch.curve,
        "outcome": {"status": status, "value": value},
        "provenance": {"kind": "synthetic" if cfg["data"]["kind"] == "synthetic" else "measured",
                       "filtered_failures": False, "checkpoint_state": "complete-single-process-float32"},
        "metadata": {**copy.deepcopy(cfg.get("metadata", {})),
                     "seed": cfg["seed"], "continuation_seed": continuation_seed,
                     "continuation_randomness": "original-restored" if continuation_seed is None else "matched-reseeded-replica",
                     "checkpoint_step": cp_step, "observed_prefix": checkpoint["curve"],
                     "observed_telemetry": checkpoint["telemetry"], "samples_consumed": branch.samples_consumed,
                     "wall_seconds": elapsed, "gpu_seconds": elapsed if cfg["device"].startswith("cuda") else 0,
                     "device": cfg["device"], "failure_reason": failure,
                     "action": action, "target_step": cfg["training"]["steps"],
                     "action_semantics": "Multiply baseline LR schedule and WD for all remaining updates; preserve optimizer moments and schedule progress",
                     "no_change_final_loss": None, "benefit": None}}


def _collect_impl(config: dict, output_dir: Path, deadline=None) -> dict:
    """Run a declared local experiment, fail closed if restoration is not exact."""
    torch = _torch()
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {output_dir}")
    plan = preflight(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "records.jsonl").touch()
    _json(output_dir / "config.json", config)
    _json(output_dir / "preflight.json", plan)
    verifications = []
    for device in sorted({cfg["device"] for cfg in _parents(config)}):
        started = time.perf_counter()
        checked = verify_restoration({"device": device}, deadline=deadline)
        checked["wall_seconds"] = time.perf_counter() - started
        verifications.append(checked)
    verification = verifications[0]
    verification_seconds = sum(v["wall_seconds"] for v in verifications)
    verification_gpu_seconds = sum(v["wall_seconds"] for v in verifications if v["device"].startswith("cuda"))
    _json(output_dir / "verification.json", verification)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir()
    records, parent_times = [], []
    interrupted = False
    interrupted_reason = None
    for cfg in _parents(config):
        _check_deadline(deadline)
        data, dataset = _data(cfg)
        points = _validate(cfg)
        parent_id = "parent:" + _hash({"config": cfg, "dataset": dataset})
        parent_span_start = time.perf_counter()
        setup_start = time.perf_counter()
        parent = Engine(cfg, data, deadline=deadline)
        if cfg["device"].startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(cfg["device"])
        parent_setup_seconds = time.perf_counter() - setup_start
        start = time.perf_counter()
        try:
            checkpoints = parent.train_to(cfg["training"]["steps"], points)
        except (WallTimeBudgetExceeded, KeyboardInterrupt):
            torch.save(parent.snapshot(), checkpoint_dir / "interrupted-parent.pt")
            _json(output_dir / "interrupted_parent.json", {"parent_id": parent_id, "step": parent.step,
                  "planned_steps": cfg["training"]["steps"], "status": "censored", "device": cfg["device"],
                  "allocation_wall_seconds": time.perf_counter() - parent_span_start})
            raise
        if cfg["device"].startswith("cuda"):
            torch.cuda.synchronize(cfg["device"])
        parent_seconds = time.perf_counter() - start
        parent_times.append({"parent_id": parent_id, "wall_seconds": parent_seconds,
                             "setup_seconds": parent_setup_seconds,
                             "device": cfg["device"], "parameter_count": sum(p.numel() for p in parent.model.parameters()),
                             "batch_size": cfg["training"]["batch_size"], "context_length": cfg["model"]["context_length"],
                             "optimizer_steps": cfg["training"]["steps"],
                             "training_eval_gpu_seconds": parent_seconds if cfg["device"].startswith("cuda") else 0})
        if cfg["device"].startswith("cuda"):
            properties = torch.cuda.get_device_properties(cfg["device"])
            parent_times[-1]["accelerator"] = {"name": properties.name, "total_memory_bytes": properties.total_memory,
                                                "compute_capability": [properties.major, properties.minor]}
        _json(output_dir / "parent_compute.json", parent_times)
        baseline_final = parent.snapshot()
        del parent
        parent_records = []
        actions = list(itertools.product(cfg["actions"]["lr_multipliers"], cfg["actions"]["wd_multipliers"]))
        actions.sort(key=lambda a: (a != (1, 1), a))
        checkpoint_io_seconds = 0.0
        for step in points:
            _check_deadline(deadline)
            io_start = time.perf_counter()
            file = checkpoint_dir / f"{parent_id.split(':')[1]}-{step}.pt"
            torch.save(checkpoints[step], file)
            artifact_sha = hashlib.sha256(file.read_bytes()).hexdigest()
            # Locally generated trusted checkpoint only. Deserialize to exercise disk restoration.
            saved = torch.load(file, map_location="cpu", weights_only=False)
            checkpoint_io_seconds += time.perf_counter() - io_start
            control_values = {}
            for continuation_seed, (lr_mult, wd_mult) in itertools.product([None] + cfg.get("continuation_seeds", []), actions):
                branch_span_start = time.perf_counter()
                _check_deadline(deadline)
                branch = Engine(cfg, data, saved, deadline=deadline)
                if continuation_seed is not None:
                    branch.reseed_continuation(continuation_seed)
                branch_setup_seconds = time.perf_counter() - branch_span_start
                action = {"lr_multiplier": lr_mult, "wd_multiplier": wd_mult}
                branch.action = action
                start = time.perf_counter()
                status, error = "completed", None
                try:
                    branch.train_to(cfg["training"]["steps"])
                except WallTimeBudgetExceeded as exc:
                    status, error, interrupted = "censored", str(exc), True
                    interrupted_reason = "wall_time_budget"
                    torch.save(branch.snapshot(), checkpoint_dir / "interrupted-branch.pt")
                except (FloatingPointError, RuntimeError) as exc:
                    status, error = "failed", f"{type(exc).__name__}: {exc}"
                except KeyboardInterrupt:
                    status, error, interrupted = "censored", "KeyboardInterrupt", True
                    interrupted_reason = "keyboard_interrupt"
                    torch.save(branch.snapshot(), checkpoint_dir / "interrupted-branch.pt")
                if cfg["device"].startswith("cuda"):
                    torch.cuda.synchronize(cfg["device"])
                elapsed = time.perf_counter() - start
                if action == {"lr_multiplier": 1, "wd_multiplier": 1} and not interrupted and continuation_seed is None:
                    if status != "completed":
                        raise RuntimeError("Unchanged continuation failed; stop collection")
                    # Extra checkpoint evaluations in the parent do not change weights or RNG.
                    a, b = baseline_final.copy(), branch.snapshot()
                    for key in ("curve", "telemetry"):
                        a.pop(key); b.pop(key)
                    _assert_equal(a, b, cfg["verification_atol"])
                if action == {"lr_multiplier": 1, "wd_multiplier": 1} and status == "completed":
                    control_values[continuation_seed] = branch.curve[-1]["value"]
                row = _record(cfg, dataset, parent_id, saved, action, branch, status, elapsed, error, continuation_seed)
                row["metadata"]["setup_restore_seconds"] = branch_setup_seconds
                row["metadata"]["training_eval_seconds"] = elapsed
                row["source"]["artifact_sha256"] = artifact_sha
                row["metadata"]["checkpoint_file"] = str(file.relative_to(output_dir))
                if status == "completed" and continuation_seed in control_values:
                    row["metadata"]["no_change_final_loss"] = control_values[continuation_seed]
                    row["metadata"]["benefit"] = control_values[continuation_seed] - row["outcome"]["value"]
                parent_records.append(row)
                with (output_dir / "records.jsonl").open("a") as out:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                del branch
                if interrupted:
                    break
            if interrupted:
                break
        records.extend(parent_records)
        allocation_seconds = time.perf_counter() - parent_span_start
        parent_times[-1]["allocation_wall_seconds"] = allocation_seconds
        parent_times[-1]["checkpoint_io_seconds"] = checkpoint_io_seconds
        parent_times[-1]["allocated_gpu_seconds"] = allocation_seconds if cfg["device"].startswith("cuda") else 0
        parent_times[-1]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(cfg["device"]) if cfg["device"].startswith("cuda") else None
        parent_times[-1]["tokens_per_second_parent_training_eval"] = (
            cfg["training"]["steps"] * cfg["training"]["batch_size"] * cfg["model"]["context_length"] / parent_seconds)
        _json(output_dir / "parent_compute.json", parent_times)
        if interrupted:
            break
    manifest = {"schema_version": 1, "status": "censored" if interrupted else "completed",
                "stop_reason": interrupted_reason,
                "records": len(records), "parents": len(parent_times), "preflight": plan,
                "verification": verification, "verifications_by_device": verifications,
                "verification_wall_seconds": verification_seconds,
                "parent_compute": parent_times,
                "branch_wall_seconds": sum(r["metadata"]["wall_seconds"] for r in records),
                "gpu_seconds": sum(p["allocated_gpu_seconds"] for p in parent_times) + verification_gpu_seconds,
                "verification_gpu_seconds": verification_gpu_seconds,
                "compute_accounting": "gpu_seconds includes same-device verification and single-device allocation elapsed time per parent and all branches, including initialization, restoration and checkpoint I/O; it is not kernel time. Per-branch wall_seconds is training plus evaluation only.",
                "determinism": {"algorithms": True, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                                "cuda_attention_backend": "math", "cuda_tf32": False},
                "wall_time_budget": {"max_wall_seconds": config.get("max_wall_seconds"),
                                     "enforcement": "cooperative checks between updates and validation batches; a kernel, file operation or cleanup can exceed the deadline"},
                "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
                "numpy_version": np.__version__, "python": platform.python_version(),
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "records_sha256": hashlib.sha256((output_dir / "records.jsonl").read_bytes()).hexdigest(),
                "config_hash": _hash(config), "test_partition_used": False,
                "limitations": ["Synthetic-token runs are engineering fixtures, not language-training evidence.",
                                "Test partition is reserved; branches are compared using validation only.",
                                "Single-process float32 only; distributed and AMP restoration are not implemented."]}
    _json(output_dir / "manifest.json", manifest)
    return manifest


def collect(config: dict, output_dir: Path) -> dict:
    """Preserve partial records and failure/censoring status when a run aborts."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {output_dir}")
    preflight(config)
    started = time.perf_counter()
    limit = config.get("max_wall_seconds")
    deadline = None if limit is None else started + limit
    try:
        manifest = _collect_impl(config, output_dir, deadline=deadline)
        manifest["total_collection_wall_seconds"] = time.perf_counter() - started
        _json(output_dir / "manifest.json", manifest)
        return manifest
    except BaseException as exc:
        if output_dir.exists():
            records = output_dir / "records.jsonl"
            audit = {
                "status": "censored" if isinstance(exc, (KeyboardInterrupt, WallTimeBudgetExceeded)) else "failed",
                "reason": f"{type(exc).__name__}: {exc}",
                "elapsed_wall_seconds": time.perf_counter() - started,
                "records_retained": sum(1 for _ in records.open()) if records.exists() else 0,
                "config_hash": _hash(config),
                "limitation": "A failed parent or failed verification has no valid intervention labels; partial completed records remain on disk."
            }
            _json(output_dir / "aborted.json", audit)
            if isinstance(exc, WallTimeBudgetExceeded):
                manifest = {"schema_version": 1, "status": "censored", "stop_reason": "wall_time_budget",
                            "records": audit["records_retained"], "config_hash": _hash(config),
                            "total_collection_wall_seconds": audit["elapsed_wall_seconds"],
                            "max_wall_seconds": limit, "gpu_seconds": None,
                            "compute_accounting": "Incomplete collection; total elapsed wall time is recorded, exact GPU allocation accounting is unavailable for the interrupted phase.",
                            "records_sha256": hashlib.sha256(records.read_bytes()).hexdigest() if records.exists() else None,
                            "limitation": "Cooperative deadline; a kernel, file operation or checkpoint cleanup may overrun it. No completed result is inferred for unfinished work."}
                _json(output_dir / "manifest.json", manifest)
                return manifest
        raise


def run_smoke(output_dir: Path) -> dict:
    cfg = {"model": {"width": 16, "layers": 1, "context_length": 8},
           "training": {"steps": 8, "batch_size": 2, "eval_every": 2, "eval_batches": 1},
           "data": {"length": 256}, "checkpoints": [0.5],
           "actions": {"lr_multipliers": [0.5, 1.0, 2.0], "wd_multipliers": [1.0]}}
    return collect(cfg, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke"); smoke.add_argument("--output", type=Path, required=True)
    for name in ("collect", "preflight"):
        cmd = sub.add_parser(name); cmd.add_argument("--config", type=Path, required=True)
        if name == "collect":
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "smoke":
        result = run_smoke(args.output)
    else:
        cfg = json.loads(args.config.read_text())
        result = preflight(cfg) if args.command == "preflight" else collect(cfg, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
