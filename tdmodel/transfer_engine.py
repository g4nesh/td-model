"""Causal mixer and fixed-trace state-space byte language models.

Both use three residual blocks, untied byte embeddings/heads, context 64 and
batch 8. The mixer applies two learned lower-triangular time maps independently
to every channel; temporal weights are shared across channels. The EMA model
projects learned features through eight fixed exponential trace banks, one per
head, then gates and mixes the result. Its zero-initialized recurrence is
evaluated by precomputed triangular matrices, without a recurrent Python loop.
Neither architecture uses attention or temporal convolutions. LayerNorm acts
only over channels. Float32 training/checkpoint semantics are inherited from
ScheduledEngine. Actual-device CUDA restoration must precede collection.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np

from .architecture_collect import config as original_config
from .branching import _configure_runtime, _torch
from .horizon_collect import ScheduledEngine


SPECS = {
    "causal_mixer": {"width": 448, "layers": 3, "ff_hidden": 1792, "parameters": 5084224},
    "ema_ssm": {"width": 384, "layers": 3, "heads": 8, "ff_hidden": 1536, "parameters": 5077248},
}


def config(row, *, device="cuda"):
    """Row: architecture=cell, dataset, steps, lr, wd, seed, schedule, run_id."""
    architecture = row.get("architecture")
    if architecture not in SPECS or row.get("cell") != architecture:
        raise ValueError("architecture and cell must match causal_mixer or ema_ssm")
    if not isinstance(row.get("dataset"), str) or not row["dataset"].strip():
        raise ValueError("A nonempty dataset name is required")
    for name in ("lr", "wd"):
        value = row[name]
        if type(value) not in (int, float) or not math.isfinite(value) or (value <= 0 if name == "lr" else value < 0):
            raise ValueError(f"Invalid {name}")
    if type(row["steps"]) is not int or row["steps"] < 20:
        raise ValueError("steps must be an integer of at least 20")
    if type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if row["schedule"] not in ("flat", "cosine"):
        raise ValueError("Unsupported schedule")
    spec = SPECS[architecture]
    cfg = original_config({**row, "width": spec["width"], "layers": spec["layers"]})
    cfg["device"] = device
    cfg["data"]["name"] = row["dataset"]
    cfg["model"].update({key: value for key, value in spec.items() if key != "parameters"})
    _validate(cfg)
    return cfg


def _validate(cfg):
    architecture = cfg.get("metadata", {}).get("architecture")
    if architecture not in SPECS:
        raise ValueError("Unsupported transfer architecture")
    device = cfg["device"]
    if not isinstance(device, str) or not (device in ("cpu", "cuda") or
            (device.startswith("cuda:") and device[5:].isdigit())):
        raise ValueError("Only CPU and CUDA devices are supported")
    spec = cfg["model"]
    if any(type(spec[key]) is not int or spec[key] <= 0 for key in ("width", "layers", "context_length", "ff_hidden")):
        raise ValueError("Model dimensions must be positive integers")
    if architecture == "ema_ssm" and (type(spec["heads"]) is not int or spec["heads"] <= 0 or spec["width"] % spec["heads"]):
        raise ValueError("Width must divide evenly into trace heads")
    p = spec["dropout"]
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError("Invalid dropout")
    return architecture


def _new_model(cfg):
    torch = _torch()
    architecture = _validate(cfg)
    spec = cfg["model"]
    width, context = spec["width"], spec["context_length"]
    functional = torch.nn.functional

    class TimeMixer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(context, context)
            self.second = torch.nn.Linear(context, context)
            self.register_buffer("causal_mask", torch.ones(context, context).tril())

        def forward(self, value):
            length = value.shape[1]
            mask = self.causal_mask[:length, :length]
            hidden = functional.linear(value.transpose(1, 2), self.first.weight[:length, :length]*mask,
                                       self.first.bias[:length])
            hidden = functional.gelu(hidden)
            return functional.linear(hidden, self.second.weight[:length, :length]*mask,
                                     self.second.bias[:length]).transpose(1, 2)

    class ExponentialTraces(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = spec["heads"]
            self.features_gate = torch.nn.Linear(width, 2*width)
            self.output = torch.nn.Linear(width, width)
            # h_t = decay*h_(t-1) + (1-decay)*feature_t; h_-1 = 0.
            tau = torch.exp(torch.linspace(0., math.log(float(context)), self.heads))
            decay = torch.exp(-1./tau)
            lag = torch.arange(context)[:, None]-torch.arange(context)[None, :]
            bank = (1.-decay[:, None, None])*decay[:, None, None]**lag.clamp_min(0)
            self.register_buffer("trace_bank", bank*(lag >= 0))

        def forward(self, value):
            batch, length, _ = value.shape
            features, gates = self.features_gate(value).chunk(2, dim=-1)
            features = functional.silu(features).view(batch, length, self.heads, width//self.heads).transpose(1, 2)
            traces = self.trace_bank[None, :, :length, :length] @ features
            hidden = traces.transpose(1, 2).reshape(batch, length, width)*torch.sigmoid(gates)
            return self.output(hidden)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.time_norm = torch.nn.LayerNorm(width)
            self.temporal = TimeMixer() if architecture == "causal_mixer" else ExponentialTraces()
            self.channel_norm = torch.nn.LayerNorm(width)
            self.channel = torch.nn.Sequential(torch.nn.Linear(width, spec["ff_hidden"]), torch.nn.GELU(),
                                               torch.nn.Linear(spec["ff_hidden"], width))

        def forward(self, value):
            value = value+self.temporal(self.time_norm(value))
            return value+self.channel(self.channel_norm(value))

    class LanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Embedding(256, width)
            self.recurrent = torch.nn.Sequential(*(Block() for _ in range(spec["layers"])))
            self.norm = torch.nn.LayerNorm(width)
            self.dropout = torch.nn.Dropout(spec["dropout"])
            self.output = torch.nn.Linear(width, 256, bias=False)

        def forward(self, tokens):
            if tokens.ndim != 2 or not 0 < tokens.shape[1] <= context:
                raise ValueError("Expected a nonempty token batch within context_length")
            return self.output(self.dropout(self.norm(self.recurrent(self.tokens(tokens)))))

    return LanguageModel().to(cfg["device"])


class TransferEngine(ScheduledEngine):
    def __init__(self, cfg, data, checkpoint=None):
        _validate(cfg)
        torch = _configure_runtime(cfg)
        self.config, self.data = copy.deepcopy(cfg), data
        self.deadline = None
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.random.default_generator.manual_seed(cfg["seed"])
        if cfg["device"].startswith("cuda"):
            torch.cuda.manual_seed(cfg["seed"])
        self.model = _new_model(cfg)
        opt = cfg["optimizer"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=opt["learning_rate"],
                                           weight_decay=opt["weight_decay"], betas=tuple(opt["betas"]), foreach=False)
        self.step = 0
        self.action = {"lr_multiplier": 1., "wd_multiplier": 1.}
        self.data_rng = torch.Generator().manual_seed(cfg["seed"]+781)
        self.samples_consumed = 0
        self.curve, self.telemetry = [], []
        if checkpoint is not None:
            self.restore(checkpoint)


def engine(cfg, data, checkpoint=None):
    return TransferEngine(cfg, data, checkpoint)


def count(cfg):
    """Exact CPU count without CUDA allocation or changing the CPU RNG."""
    _validate(cfg)
    torch = _torch()
    cpu = copy.deepcopy(cfg); cpu["device"] = "cpu"
    with torch.random.fork_rng(devices=[]):
        return sum(parameter.numel() for parameter in _new_model(cpu).parameters())
