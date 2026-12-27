"""Small fixed-size variants of the frozen transfer language-model engine.

The caller supplies already-sliced training bytes. Their count, architecture,
width and analytic parameter count are bound into the full checkpoint config.
Each train/validation evaluation uses 128 fixed windows of 64 next-byte targets
(8,192 scored targets, potentially overlapping in a small corpus). Training,
float32 AdamW, data sampling, scheduling and complete restoration are inherited
unchanged. No fused optimizer or CUDA graph changes are introduced.
"""
from __future__ import annotations

from . import transfer_engine as transfer


WIDTHS = (128, 192)
LAYERS = 2
CONTEXT = 64
HEADS = 8
EVAL_BATCHES = 16


def parameters(arch, width):
    """Exact registered parameter tensor count, including masked mixer entries."""
    if not isinstance(arch, str) or arch not in transfer.SPECS:
        raise ValueError("Unsupported gap architecture")
    if type(width) is not int or width not in WIDTHS:
        raise ValueError("width must be 128 or 192")
    # Embedding + untied head + final LayerNorm, then two residual blocks.
    temporal = 2*CONTEXT*CONTEXT+2*CONTEXT if arch == "causal_mixer" else 3*width*width+3*width
    channel = 8*width*width+5*width
    return 514*width+LAYERS*(4*width+temporal+channel)


def config(row, *, device="cuda"):
    """Row: architecture=cell, width, lr, wd, schedule, dataset, steps, seed,
    run_id, train_bytes and exact parameters. No files are read or data sliced.
    """
    count = parameters(row.get("architecture"), row.get("width"))
    if type(row.get("parameters")) is not int or row["parameters"] != count:
        raise ValueError("Declared parameters do not match architecture and width")
    if type(row.get("train_bytes")) is not int or row["train_bytes"] <= CONTEXT+1:
        raise ValueError("train_bytes must exceed context_length+1")
    cfg = transfer.config(row, device=device)
    cfg["model"].update(width=row["width"], layers=LAYERS, heads=HEADS,
                        ff_hidden=4*row["width"], context_length=CONTEXT, parameters=count)
    cfg["data"]["train_bytes"] = row["train_bytes"]
    cfg["training"]["eval_batches"] = EVAL_BATCHES
    _validate(cfg)
    return cfg


def _validate(cfg):
    arch = transfer._validate(cfg)
    model = cfg["model"]
    count = parameters(arch, model["width"])
    expected = dict(layers=LAYERS, heads=HEADS, ff_hidden=4*model["width"],
                    context_length=CONTEXT, parameters=count)
    if any(type(model.get(key)) is not int or model[key] != value for key, value in expected.items()):
        raise ValueError("Gap model dimensions or parameter binding changed")
    size = cfg["data"].get("train_bytes")
    if type(size) is not int or size <= CONTEXT+1:
        raise ValueError("Invalid train_bytes binding")
    if (type(cfg["training"].get("eval_batches")) is not int or cfg["training"]["eval_batches"] != EVAL_BATCHES
            or type(cfg["training"].get("batch_size")) is not int or cfg["training"]["batch_size"] != 8):
        raise ValueError("Evaluation must score 8192 byte targets")


class GapEngine(transfer.TransferEngine):
    """Frozen model/optimizer construction and checkpoint implementation."""

    def __init__(self, cfg, data, checkpoint=None):
        _validate(cfg)
        if len(data["train"]) != cfg["data"]["train_bytes"]:
            raise ValueError("Supplied training length does not match train_bytes")
        if len(data["validation"]) <= CONTEXT+1:
            raise ValueError("Validation must exceed context_length+1")
        super().__init__(cfg, data, checkpoint)

    def evaluate(self, split="validation"):
        if split not in ("train", "validation"):
            raise ValueError("Gap evaluation supports train and validation only")
        # Preserve individual module modes, including on evaluation failures.
        # The inherited eval path performs no stochastic draws or updates.
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            return super().evaluate(split)
        finally:
            for module, was_training in modes:
                module.training = was_training


def engine(cfg, data, checkpoint=None):
    return GapEngine(cfg, data, checkpoint)
