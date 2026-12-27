"""Larger byte LMs for prospective 6,400/12,800-step forecasting studies.

Both architectures use an untied byte embedding/head, context 64, batch 8,
float32 AdamW and the existing full-state ScheduledEngine checkpoint contract.
The gated CNN has four LayerNorm/causal kernel-5 GLU/pointwise residual blocks
with dilations 1/2/4/8 (61-token receptive field). The rotary decoder has four
pre-norm blocks, five 64-dimensional attention heads and SwiGLU width 768.
Attention is explicit matmul/causal-mask/softmax/matmul, never flash attention.
Dropout is applied before the output head. Counts differ by 1.74%.
The core is named ``recurrent`` for unchanged transition_state.measure support;
its gradient-energy fraction refers to convolution/decoder blocks, respectively.

CUDA uses the existing deterministic runtime; actual-device backward/resume
tests are still required. These are architecture implementations, not evidence
of forecasting accuracy, compute savings or training stability at every LR.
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
    "gated_cnn": {"width": 320, "layers": 4, "kernel_size": 5, "parameters": 4675840},
    "rope_decoder": {"width": 320, "layers": 4, "heads": 5, "ff_hidden": 768, "parameters": 4757120},
}


def config(row, *, device="cuda"):
    """Accept architecture, cell, steps, lr, wd, seed, schedule and run_id.

    Cell must equal architecture. CPU is available through device='cpu' or by
    changing the returned config before constructing an engine.
    """
    architecture = row.get("architecture")
    if architecture not in SPECS or row.get("cell") != architecture:
        raise ValueError("architecture and cell must match gated_cnn or rope_decoder")
    for key in ("lr", "wd"):
        value = row[key]
        if type(value) not in (int, float) or not math.isfinite(value) or (value <= 0 if key == "lr" else value < 0):
            raise ValueError(f"Invalid {key}")
    if type(row["steps"]) is not int or row["steps"] < 20:
        raise ValueError("steps must be an integer of at least 20")
    if type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if row["schedule"] not in ("flat", "cosine"):
        raise ValueError("Unsupported schedule")
    spec = SPECS[architecture]
    cfg = original_config({**row, "width": spec["width"], "layers": spec["layers"]})
    cfg["device"] = device
    cfg["model"].update({key: value for key, value in spec.items() if key != "parameters"})
    _validate(cfg)
    return cfg


def _validate(cfg):
    architecture = cfg.get("metadata", {}).get("architecture")
    if architecture not in SPECS:
        raise ValueError("Unsupported simulation architecture")
    device = cfg["device"]
    if not isinstance(device, str) or not (device == "cpu" or device == "cuda" or
            (device.startswith("cuda:") and device[5:].isdigit())):
        raise ValueError("Only CPU and CUDA devices are supported")
    spec = cfg["model"]
    if any(type(spec[key]) is not int or spec[key] <= 0 for key in ("width", "layers", "context_length")):
        raise ValueError("Model dimensions must be positive integers")
    p = spec["dropout"]
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError("Invalid dropout")
    if architecture == "rope_decoder":
        if type(spec["heads"]) is not int or spec["heads"] <= 0 or spec["width"] % spec["heads"]:
            raise ValueError("Width must divide evenly into attention heads")
        if (spec["width"]//spec["heads"]) % 2:
            raise ValueError("Rotary head dimension must be even")
        if type(spec["ff_hidden"]) is not int or spec["ff_hidden"] <= 0:
            raise ValueError("Invalid feedforward width")
    elif type(spec["kernel_size"]) is not int or spec["kernel_size"] < 2:
        raise ValueError("Invalid causal convolution kernel")
    return architecture


def _new_model(cfg):
    torch = _torch()
    architecture = _validate(cfg)
    spec = cfg["model"]
    width, layers, context = spec["width"], spec["layers"], spec["context_length"]
    functional = torch.nn.functional

    class GatedBlock(torch.nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.norm = torch.nn.LayerNorm(width)
            self.gates = torch.nn.Conv1d(width, 2*width, spec["kernel_size"], dilation=dilation,
                                         padding=(spec["kernel_size"]-1)*dilation)
            self.mix = torch.nn.Conv1d(width, width, 1)

        def forward(self, value):
            length = value.shape[1]
            hidden = self.norm(value).transpose(1, 2).contiguous()
            # Internal symmetric convolution padding, then discard future outputs.
            # No separate CUDA padding backward or normalization over time.
            hidden = functional.glu(self.gates(hidden)[..., :length], dim=1)
            return value + self.mix(hidden).transpose(1, 2)

    class RotaryAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = spec["heads"]
            self.head_dim = width//self.heads
            self.qkv = torch.nn.Linear(width, 3*width, bias=False)
            self.output = torch.nn.Linear(width, width, bias=False)
            inv_frequency = torch.exp(-math.log(10000.)*torch.arange(0, self.head_dim, 2, dtype=torch.float32)/self.head_dim)
            angles = torch.arange(context, dtype=torch.float32)[:, None]*inv_frequency[None, :]
            self.register_buffer("rope_cos", angles.cos()[None, None, :, :])
            self.register_buffer("rope_sin", angles.sin()[None, None, :, :])
            self.register_buffer("future_mask", torch.ones(context, context, dtype=torch.bool).triu(1))

        def rotate(self, value):
            length = value.shape[-2]
            cosine, sine = self.rope_cos[:, :, :length], self.rope_sin[:, :, :length]
            even, odd = value[..., 0::2], value[..., 1::2]
            return torch.stack((even*cosine-odd*sine, even*sine+odd*cosine), dim=-1).flatten(-2)

        def forward(self, value):
            batch, length, _ = value.shape
            query, key, val = self.qkv(value).view(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            query, key = self.rotate(query), self.rotate(key)
            logits = (query @ key.transpose(-2, -1))*(self.head_dim**-.5)
            logits = logits.masked_fill(self.future_mask[:length, :length], float("-inf"))
            hidden = torch.softmax(logits, dim=-1) @ val
            return self.output(hidden.transpose(1, 2).reshape(batch, length, width))

    class DecoderBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_norm = torch.nn.LayerNorm(width)
            self.attention = RotaryAttention()
            self.ff_norm = torch.nn.LayerNorm(width)
            self.gate_up = torch.nn.Linear(width, 2*spec["ff_hidden"], bias=False)
            self.down = torch.nn.Linear(spec["ff_hidden"], width, bias=False)

        def forward(self, value):
            value = value + self.attention(self.attention_norm(value))
            gate, up = self.gate_up(self.ff_norm(value)).chunk(2, dim=-1)
            return value + self.down(functional.silu(gate)*up)

    class LanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Embedding(256, width)
            self.recurrent = torch.nn.Sequential(*(GatedBlock(2**i) if architecture == "gated_cnn" else DecoderBlock()
                                                   for i in range(layers)))
            self.norm = torch.nn.LayerNorm(width) if architecture == "rope_decoder" else torch.nn.Identity()
            self.dropout = torch.nn.Dropout(spec["dropout"])
            self.output = torch.nn.Linear(width, 256, bias=False)

        def forward(self, tokens):
            if tokens.ndim != 2 or not 0 < tokens.shape[1] <= context:
                raise ValueError("Expected a nonempty token batch within context_length")
            return self.output(self.dropout(self.norm(self.recurrent(self.tokens(tokens)))))

    return LanguageModel().to(cfg["device"])


class SimulationEngine(ScheduledEngine):
    """Original training, batches, evaluation and complete checkpoint operations."""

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
    return SimulationEngine(cfg, data, checkpoint)


def count(cfg):
    """Exact CPU-only count, preserving CPU RNG and avoiding CUDA allocation."""
    _validate(cfg)
    torch = _torch()
    cpu = copy.deepcopy(cfg); cpu["device"] = "cpu"
    with torch.random.fork_rng(devices=[]):
        return sum(parameter.numel() for parameter in _new_model(cpu).parameters())
