"""Architecture-only substitutions for the existing deterministic byte trainer.

Transformer configurations use ScheduledEngine unchanged. GRU configurations use
the same batches, objective, optimizer, schedule and full-state checkpoint format.
CUDA restoration must be verified on the actual GPU before collecting outcomes.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np

from .branching import DEFAULT, _assert_equal, _configure_runtime, _data, _merge, _new_model, _torch
from .horizon_collect import ScheduledEngine


def _architecture(config):
    architecture = config.get("metadata", {}).get("architecture")
    if architecture not in ("transformer", "gru"):
        raise ValueError("metadata.architecture must be transformer or gru")
    spec = config["model"]
    for key in ("width", "layers", "context_length"):
        if type(spec[key]) is not int or spec[key] <= 0:
            raise ValueError(f"model.{key} must be a positive integer")
    p = spec["dropout"]
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError("model.dropout must be finite and in [0, 1)")
    return architecture


def _new_gru(config):
    torch = _torch()
    spec = config["model"]

    class GRULM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Embedding(256, spec["width"])
            # One fused recurrent stack. Dropout is explicit before the head;
            # recurrent/inter-layer dropout is zero, avoiding hidden RNG state.
            self.recurrent = torch.nn.GRU(spec["width"], spec["width"], spec["layers"],
                                          batch_first=True, dropout=0.)
            self.dropout = torch.nn.Dropout(spec["dropout"])
            self.output = torch.nn.Linear(spec["width"], 256, bias=False)

        def forward(self, x):
            hidden, _ = self.recurrent(self.tokens(x))
            return self.output(self.dropout(hidden))

    return GRULM().to(config["device"])


class GRUEngine(ScheduledEngine):
    """Use ScheduledEngine operations with an independently initialized GRU."""

    def __init__(self, config, data, checkpoint=None):
        _architecture(config)
        torch = _configure_runtime(config)
        self.config, self.data = copy.deepcopy(config), data
        self.deadline = None
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.random.default_generator.manual_seed(config["seed"])
        if config["device"].startswith("cuda"):
            torch.cuda.manual_seed(config["seed"])
        self.model = _new_gru(config)
        opt = config["optimizer"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=opt["learning_rate"],
                                           weight_decay=opt["weight_decay"], betas=tuple(opt["betas"]),
                                           foreach=False)
        self.step = 0
        self.action = {"lr_multiplier": 1., "wd_multiplier": 1.}
        self.data_rng = torch.Generator().manual_seed(config["seed"] + 781)
        self.samples_consumed = 0
        self.curve, self.telemetry = [], []
        if checkpoint is not None:
            self.restore(checkpoint)


def engine(config, data, checkpoint=None):
    """Construct the unchanged transformer engine or the fused GRU engine."""
    if _architecture(config) == "transformer":
        return ScheduledEngine(config, data, checkpoint)
    return GRUEngine(config, data, checkpoint)


def count(config):
    """Exact parameter count via a CPU-only model, preserving the CPU RNG."""
    architecture = _architecture(config)
    torch = _torch()
    cpu = copy.deepcopy(config)
    cpu["device"] = "cpu"
    with torch.random.fork_rng(devices=[]):
        model = _new_model(cpu) if architecture == "transformer" else _new_gru(cpu)
        return sum(parameter.numel() for parameter in model.parameters())


def verify_restoration(config=None):
    """Actual-device unchanged resume and A-B-A sibling test on a tiny fixture.

Pass device='cuda' and the intended model settings for the GPU preflight. This
does not establish equality between different architectures or distinct GPUs.
"""
    cfg = _merge(DEFAULT, {"model": {"width": 16, "layers": 1, "context_length": 8},
                          "training": {"steps": 8, "batch_size": 2, "eval_every": 2, "eval_batches": 1},
                          "data": {"length": 256},
                          "metadata": {"architecture": "gru", "schedule": "cosine"}})
    cfg = _merge(cfg, config or {})
    data, _ = _data(cfg)
    original = engine(cfg, data)
    midpoint = cfg["training"]["steps"] // 2
    checkpoint = original.train_to(cfg["training"]["steps"], [midpoint])[midpoint]
    final = original.snapshot()
    resumed = engine(cfg, data, checkpoint)
    resumed.train_to(cfg["training"]["steps"])
    _assert_equal(final, resumed.snapshot(), cfg["verification_atol"])
    untouched = copy.deepcopy(checkpoint)
    a = engine(cfg, data, checkpoint)
    a.action = {"lr_multiplier": .5, "wd_multiplier": 2.}
    a.train_to(cfg["training"]["steps"])
    a_state = a.snapshot()
    b = engine(cfg, data, checkpoint)
    b.action = {"lr_multiplier": 2., "wd_multiplier": .5}
    b.train_to(cfg["training"]["steps"])
    a_again = engine(cfg, data, checkpoint)
    a_again.action = {"lr_multiplier": .5, "wd_multiplier": 2.}
    a_again.train_to(cfg["training"]["steps"])
    _assert_equal(a_state, a_again.snapshot(), cfg["verification_atol"])
    _assert_equal(untouched, checkpoint)
    return {"unchanged_resume_equal": True, "sibling_order_independent": True,
            "checkpoint_unmodified": True, "absolute_tolerance": cfg["verification_atol"],
            "architecture": cfg["metadata"]["architecture"], "device": cfg["device"],
            "parameters": count(cfg), "fixture_config": cfg,
            "scope": "single-process deterministic architecture fixture"}
