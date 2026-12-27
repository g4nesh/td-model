"""Matched GRU, LSTM and causal-convolution byte language models.

GRU dispatch and its state measurements are unchanged. LSTM uses a fused,
four-layer recurrent stack. TCN has four residual blocks with two causal
kernel-3 convolutions each, dilations 1/2/4/8, and per-token LayerNorm. Its
61-token receptive field fits the common 64-token context. No normalization
aggregates across time. All models use explicit dropout before an untied head.

The shared ``recurrent`` module name means grad_recurrent_energy_fraction is
the recurrent-stack gradient-energy share for GRU/LSTM and the convolutional
blocks (including their norms) share for TCN. Other measurement formulas are
identical, but equivalent feature names do not establish cross-architecture
predictor transfer. Actual-device deterministic preflight remains required.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np

from . import architecture_models
from .architecture_collect import config as original_config
from .branching import _configure_runtime, _torch
from .horizon_collect import ScheduledEngine
from .transition_state import measure as _measure


SPECS = {
    "gru": {"width": 270, "layers": 4, "parameters": 1894320},
    "lstm": {"width": 235, "layers": 4, "parameters": 1895040},
    "tcn": {"width": 270, "layers": 4, "parameters": 1892160},
}


def config(row):
    """Use the existing training recipe with a fixed matched-size architecture."""
    architecture = row.get("architecture")
    if architecture not in SPECS or row.get("cell") != architecture:
        raise ValueError("architecture and cell must be the same: gru, lstm or tcn")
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
    return original_config({**row, "width": spec["width"], "layers": spec["layers"]})


def _architecture(cfg):
    architecture = cfg.get("metadata", {}).get("architecture")
    if architecture not in SPECS:
        raise ValueError("Unsupported hybrid architecture")
    spec = cfg["model"]
    if any(type(spec[key]) is not int or spec[key] <= 0 for key in ("width", "layers", "context_length")):
        raise ValueError("Model dimensions must be positive integers")
    p = spec["dropout"]
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError("Invalid dropout")
    return architecture


def _new_model(cfg):
    torch = _torch()
    architecture = _architecture(cfg)
    width, layers = cfg["model"]["width"], cfg["model"]["layers"]

    class CausalBlock(torch.nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.norm = torch.nn.LayerNorm(width)
            # Symmetric internal convolution padding followed by a right crop
            # implements left-only context without a separate CUDA pad backward.
            self.first = torch.nn.Conv1d(width, width, 3, dilation=dilation, padding=2*dilation)
            self.second = torch.nn.Conv1d(width, width, 3, dilation=dilation, padding=2*dilation)
            self.activation = torch.nn.GELU()

        def forward(self, value):
            length = value.shape[1]
            hidden = self.norm(value).transpose(1, 2).contiguous()
            hidden = self.activation(self.first(hidden)[..., :length])
            hidden = self.activation(self.second(hidden)[..., :length])
            return value + hidden.transpose(1, 2)

    class LanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Embedding(256, width)
            if architecture == "lstm":
                self.recurrent = torch.nn.LSTM(width, width, layers, batch_first=True, dropout=0.)
            elif architecture == "tcn":
                self.recurrent = torch.nn.Sequential(*(CausalBlock(2**i) for i in range(layers)))
            else:
                raise ValueError("GRU construction must use the original factory")
            self.dropout = torch.nn.Dropout(cfg["model"]["dropout"])
            self.output = torch.nn.Linear(width, 256, bias=False)

        def forward(self, tokens):
            hidden = self.recurrent(self.tokens(tokens))
            if architecture == "lstm":
                hidden = hidden[0]
            return self.output(self.dropout(hidden))

    return LanguageModel().to(cfg["device"])


class HybridEngine(ScheduledEngine):
    """Keep the original engine operations and full-state checkpoint contract."""

    def __init__(self, cfg, data, checkpoint=None):
        _architecture(cfg)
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
    """Return the unchanged GRU engine, or the matched LSTM/TCN engine."""
    if _architecture(cfg) == "gru":
        return architecture_models.engine(cfg, data, checkpoint)
    return HybridEngine(cfg, data, checkpoint)


def count(cfg):
    """Construct only on CPU and preserve CPU RNG while counting parameters."""
    if _architecture(cfg) == "gru":
        return architecture_models.count(cfg)
    torch = _torch()
    cpu = copy.deepcopy(cfg)
    cpu["device"] = "cpu"
    with torch.random.fork_rng(devices=[]):
        return sum(parameter.numel() for parameter in _new_model(cpu).parameters())


def measure(obj):
    """Unchanged twelve formulas; recurrent means architecture-specific core."""
    _architecture(obj.config)
    return _measure(obj)
