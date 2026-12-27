"""Two matched byte LMs for held-out architecture tests of the rate selectors.

Both use two pre-norm residual blocks, an untied 256-byte embedding and head,
and a final dropout. The attention LM shares a key and value among each group
of four query heads, with a fixed head-specific linear distance penalty. The
convolutional LM uses depthwise 8-tap filters at dilations 1 and 8. Its two
blocks together can reach every byte in a 64-byte window.

Training uses the existing float32 AdamW, sampling, checkpoint and deterministic
runtime contract. Test exact restoration on each actual CUDA device before use.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np

from .branching import _configure_runtime, _torch
from .horizon_collect import ScheduledEngine
from .trajectory_collect import config_for


ARCH = ("alibi_gqa", "depthwise_tcn")
WIDTHS = (128,)
LAYERS = 2
CONTEXT = 64
EVAL_BATCHES = 16
HEADS = 8
KV_HEADS = 2
KERNEL = 8
DILATIONS = (1, 8)
CONV_CHANNELS = 160


def parameters(arch, width):
    """All learned tensor entries. Distance slopes and masks are fixed buffers."""
    if arch not in ARCH:
        raise ValueError("Unsupported portfolio architecture")
    if type(width) is not int or width not in WIDTHS:
        raise ValueError("Portfolio width must be 128")
    if arch == "alibi_gqa":
        qkv = width + 2*KV_HEADS*(width//HEADS)
        temporal = (width+1)*qkv + (width+1)*width
    else:
        temporal = (width+1)*CONV_CHANNELS + (KERNEL+1)*CONV_CHANNELS + (CONV_CHANNELS+1)*width
    # Input/output tables, final LayerNorm, two block norms and the channel MLP.
    channel = (width+1)*4*width + (4*width+1)*width
    return 514*width + LAYERS*(4*width + temporal + channel)


def _model_spec(arch, width):
    count = parameters(arch, width)
    spec = dict(width=width, layers=LAYERS, context_length=CONTEXT, ff_hidden=4*width,
                dropout=0.1, parameters=count)
    if arch == "alibi_gqa":
        spec.update(heads=HEADS, kv_heads=KV_HEADS, position_bias="alibi")
    else:
        spec.update(kernel_size=KERNEL, dilations=list(DILATIONS), conv_channels=CONV_CHANNELS)
    return spec


def config(row, *, device="cuda"):
    """Use the same recipe and probe budget as gap_engine for the new models."""
    arch = row.get("architecture")
    spec = _model_spec(arch, row.get("width"))
    if row.get("cell") != arch:
        raise ValueError("Architecture and cell must match")
    if type(row.get("parameters")) is not int or row["parameters"] != spec["parameters"]:
        raise ValueError("Declared parameters do not match architecture and width")
    if not isinstance(row.get("dataset"), str) or not row["dataset"].strip():
        raise ValueError("A nonempty dataset name is required")
    for key in ("lr", "wd"):
        value = row.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (key == "lr" and value == 0):
            raise ValueError(f"Invalid {key}")
    if type(row.get("steps")) is not int or row["steps"] < 20:
        raise ValueError("steps must be an integer of at least 20")
    if type(row.get("seed")) is not int or not 0 <= row["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if row.get("schedule") not in ("flat", "cosine"):
        raise ValueError("Unsupported schedule")
    cfg = config_for(row, device)
    cfg["metadata"]["architecture"] = arch
    cfg["model"] = spec
    cfg["data"].update(name=row["dataset"], train_bytes=row.get("train_bytes"))
    cfg["training"]["eval_batches"] = EVAL_BATCHES
    _validate(cfg)
    return cfg


def _validate(cfg):
    arch = cfg.get("metadata", {}).get("architecture")
    spec = cfg["model"]
    expected = _model_spec(arch, spec.get("width"))
    if (spec != expected or any(type(spec[k]) is not type(v) for k, v in expected.items())
            or any(type(d) is not int for d in spec.get("dilations", []))):
        raise ValueError("Portfolio model binding changed")
    if cfg["precision"] != "float32":
        raise ValueError("Only float32 is supported")
    device = cfg["device"]
    if not isinstance(device, str) or not (device in ("cpu", "cuda") or
                                          (device.startswith("cuda:") and device[5:].isdigit())):
        raise ValueError("Only CPU and CUDA devices are supported")
    size = cfg["data"].get("train_bytes")
    if type(size) is not int or size <= CONTEXT + 1:
        raise ValueError("Invalid train_bytes binding")
    for key, expected_value in (("batch_size", 8), ("eval_batches", EVAL_BATCHES)):
        if type(cfg["training"].get(key)) is not int or cfg["training"][key] != expected_value:
            raise ValueError("Evaluation must score 8192 byte targets")
    return arch


def _new_model(cfg):
    arch = _validate(cfg)
    torch = _torch()
    nn = torch.nn
    spec = cfg["model"]
    width = spec["width"]

    class GroupedAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = width//HEADS
            self.kv_size = KV_HEADS*self.head_dim
            self.qkv = nn.Linear(width, width + 2*self.kv_size)
            self.output = nn.Linear(width, width)
            positions = torch.arange(CONTEXT, dtype=torch.float32)
            lag = positions[:, None] - positions[None, :]
            slopes = 2.0 ** -torch.arange(1, HEADS+1, dtype=torch.float32)
            self.register_buffer("future", lag < 0)
            self.register_buffer("bias", -slopes.view(KV_HEADS, HEADS//KV_HEADS, 1, 1)*lag)

        def forward(self, value):
            b, t, _ = value.shape
            q, k, v = self.qkv(value).split((width, self.kv_size, self.kv_size), dim=-1)
            # [batch, KV head, queries per KV head, time, channel].
            # K and V broadcast over query groups. Explicit matmuls avoid fused SDPA.
            def heads(x):
                return x.reshape(b, t, KV_HEADS, -1, self.head_dim).permute(0, 2, 3, 1, 4)

            scores = (heads(q) @ heads(k).transpose(-1, -2)) * (self.head_dim**-0.5)
            scores = scores + self.bias[:, :, :t, :t]
            scores = scores.masked_fill(self.future[:t, :t], float("-inf"))
            mixed = scores.softmax(dim=-1) @ heads(v)
            return self.output(mixed.permute(0, 3, 1, 2, 4).reshape(b, t, width))

    class SeparableConv(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.expand = nn.Linear(width, CONV_CHANNELS)
            self.depthwise = nn.Conv1d(CONV_CHANNELS, CONV_CHANNELS, KERNEL, groups=CONV_CHANNELS,
                                       dilation=dilation, padding=(KERNEL-1)*dilation)
            self.output = nn.Linear(CONV_CHANNELS, width)

        def forward(self, value):
            x = self.expand(value).transpose(1, 2).contiguous()
            # A right crop keeps only outputs t whose most recent input is t.
            # Internal convolution padding avoids a separate CUDA pad backward.
            x = self.depthwise(x)[..., :value.shape[1]].transpose(1, 2)
            return self.output(nn.functional.silu(x))

    class Block(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.time_norm = nn.LayerNorm(width)
            self.temporal = GroupedAttention() if arch == "alibi_gqa" else SeparableConv(DILATIONS[layer])
            self.channel_norm = nn.LayerNorm(width)
            self.channel = nn.Sequential(nn.Linear(width, spec["ff_hidden"]), nn.GELU(),
                                         nn.Linear(spec["ff_hidden"], width))

        def forward(self, x):
            x = x + self.temporal(self.time_norm(x))
            return x + self.channel(self.channel_norm(x))

    class ByteLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = nn.Embedding(256, width)
            self.recurrent = nn.Sequential(*(Block(i) for i in range(LAYERS)))
            self.norm = nn.LayerNorm(width)
            self.dropout = nn.Dropout(spec["dropout"])
            self.output = nn.Linear(width, 256, bias=False)

        def forward(self, tokens):
            if tokens.ndim != 2 or tokens.shape[0] == 0 or not 0 < tokens.shape[1] <= CONTEXT:
                raise ValueError("Expected a nonempty token batch within context_length")
            return self.output(self.dropout(self.norm(self.recurrent(self.tokens(tokens)))))

    return ByteLM().to(cfg["device"])


class PortfolioEngine(ScheduledEngine):
    def __init__(self, cfg, data, checkpoint=None):
        _validate(cfg)
        if len(data["train"]) != cfg["data"]["train_bytes"]:
            raise ValueError("Supplied training length does not match train_bytes")
        if len(data["validation"]) <= CONTEXT+1:
            raise ValueError("Validation must exceed context_length+1")
        # Runtime sets CUBLAS_WORKSPACE_CONFIG before CUDA initialization, requires
        # deterministic algorithms and disables TF32. Use the gap-engine RNG order.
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
                                           weight_decay=opt["weight_decay"], betas=tuple(opt["betas"]),
                                           foreach=False)
        self.step = 0
        self.action = {"lr_multiplier": 1., "wd_multiplier": 1.}
        self.data_rng = torch.Generator().manual_seed(cfg["seed"]+781)
        self.samples_consumed = 0
        self.curve, self.telemetry = [], []
        if checkpoint is not None:
            self.restore(checkpoint)

    def evaluate(self, split="validation"):
        if split not in ("train", "validation"):
            raise ValueError("Portfolio evaluation supports train and validation only")
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            return super().evaluate(split)
        finally:
            for module, was_training in modes:
                module.training = was_training


def engine(cfg, data, checkpoint=None):
    return PortfolioEngine(cfg, data, checkpoint)
