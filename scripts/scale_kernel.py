"""Single-process, single-device byte mixer for the scale search.

A fit streams a whole curve. No probe is a branch or a checkpoint file.
The receipt identifies the full replay state by canonical SHA-256. Pass
state_path for an exclusive-write full terminal checkpoint as well. Never
run threaded fits: the legacy engine reads BATCH from its module and uses
process-global RNGs. Use one process per visible GPU as in retrieval_fast.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from scripts import agent_train as train, retrieval_fast as fast
from tdmodel.branching import _torch
from tdmodel.horizon_metrics import check
from tdmodel.trajectory_collect import file_sha


def parameters(width):
    check(type(width) is int and 16 <= width <= 4096 and width % 8 == 0, "Invalid mixer width")
    t = train.CONTEXT
    return 514 * width + 2 * (2 * t * (t + 1) + 8 * width * width + 9 * width)


@contextmanager
def _binding(row):
    batch = row["batch"]
    check(type(batch) is int and batch in (8, 16), "Unsupported mixer batch")
    check(row["optimizer"] in ("adamw", "adam"), "Unsupported optimizer")
    check(train.parameters is not parameters, "Nested kernel binding")
    with patch.multiple(train, parameters=parameters, BATCH=batch, TARGETS=batch * train.CONTEXT):
        yield


def _prepare(row, data, device):
    cfg, arrays = train._prepare(row, data, device)
    check(len(set(cfg["data"]["sha256"].values())) == 2, "Repeated train/validation bytes")
    cfg["optimizer"]["name"] = row["optimizer"]
    cfg["metadata"]["forward"] = "bf16" if device.startswith("cuda") else "float32"
    cfg["training"]["eval_every"] = row["steps"] // 20
    cfg["checkpoints"] = [1.]
    return cfg, arrays


class _Scale:
    """Static CUDA gradient graph and FP32 masters. Optimizer stays outside."""

    def __init__(self, cfg, arrays, state=None):
        # Graph capture only touches gradients. Loading weights in-place after
        # capture preserves parameter pointers and restores the exact RNG.
        super().__init__(cfg, arrays)
        opt = cfg["optimizer"]
        if opt["name"] == "adam":
            self.optimizer = _torch().optim.Adam(
                self.model.parameters(), lr=opt["learning_rate"], betas=tuple(opt["betas"]),
                weight_decay=opt["weight_decay"], fused=opt["fused"], foreach=False)
        if state is not None:
            self.restore(state)

    def _backward(self, ids):
        if not self.device.startswith("cuda"):
            return super()._backward(ids)
        torch = _torch()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss = torch.nn.functional.cross_entropy(
                self.model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                              self.config["optimizer"]["clip_norm"])
        return loss.detach(), norm, torch.isfinite(loss.detach()) & torch.isfinite(norm)


class _Graph(_Scale, fast._Graph):
    pass


class _Reference(_Scale, fast._Resident):
    pass


def _digest(state):
    """Compare content independently of devices, storage IDs and zip metadata."""
    torch = _torch()
    h = hashlib.sha256()

    def encode(x):
        if isinstance(x, torch.Tensor):
            h.update(b"T")
            encode(x.detach().cpu().numpy())
        elif isinstance(x, np.ndarray):
            h.update(b"A")
            encode((x.dtype.str, x.shape))
            h.update(memoryview(np.ascontiguousarray(x)).cast("B"))
        elif isinstance(x, dict):
            h.update(b"{")
            for key in sorted(x):
                encode(key)
                encode(x[key])
            h.update(b"}")
        elif isinstance(x, (list, tuple)):
            h.update(b"[" if isinstance(x, list) else b"(")
            for item in x:
                encode(item)
            h.update(b"]" if isinstance(x, list) else b")")
        else:
            h.update(json.dumps(x, allow_nan=False).encode() + b";")

    encode(state)
    return h.hexdigest()


def _account(obj, stop):
    states = obj.optimizer.state
    check(obj.step == stop and obj.samples_consumed == stop * train.BATCH
          and len(states) == len(list(obj.model.parameters()))
          and all(float(s["step"]) == stop for s in states.values()),
          "Optimizer and sampling counters disagree")


def _engine(device):
    return _Graph if device.startswith("cuda") else _Reference


def _runtime(device):
    r = train._runtime(device)
    if device.startswith("cuda"):
        check(_torch().cuda.is_bf16_supported(), "BF16 hardware required")
    # The original runtime's fused flag names a specific optimizer.
    r["fused_optimizer"] = r.pop("fused_adamw")
    r["training_forward"] = "bf16" if device.startswith("cuda") else "float32"
    return r


def fit(row, data, test=None, device="cuda", state_path=None):
    """Train one fixed recipe. seconds[p//5] includes all observations through p%."""
    with _binding(row):
        runtime = _runtime(device)
        train._sync(device)
        start = time.monotonic()
        cfg, arrays = _prepare(row, data, device)
        obj = _engine(device)(cfg, arrays)
        grid = [row["steps"] * j // 20 for j in range(21)]
        losses, seconds = [], []
        for stop in grid:
            obj.train_to(stop)
            losses.append(obj.evaluate("train"))
            train._sync(device)
            seconds.append(time.monotonic() - start)
        _account(obj, row["steps"])
        check([p["step"] for p in obj.curve] == grid and len(obj.telemetry) == 20,
              "Incomplete probe grid")
        receipt = dict(status="completed", config=cfg, runtime=runtime, grid=grid, train=losses,
                       validation=[p["value"] for p in obj.curve], seconds=seconds,
                       updates=obj.step, targets=obj.samples_consumed * train.CONTEXT,
                       telemetry=obj.telemetry, eval_targets=42 * train.PROBES * train.CONTEXT,
                       test_s=0.)
        before = time.monotonic()
        state = obj.snapshot()
        receipt["state_sha256"] = _digest(state)
        if state_path is not None:
            path = Path(state_path)
            with path.open("xb") as out:
                _torch().save(dict(state=state, row=row, config=cfg, train=losses,
                                   runtime=runtime, state_sha256=receipt["state_sha256"]), out)
                out.flush()
                os.fsync(out.fileno())
            receipt.update(checkpoint_bytes=path.stat().st_size, checkpoint_sha256=file_sha(path))
        receipt["audit_s"] = time.monotonic() - before
        if test is not None:
            before = time.monotonic()
            a = train._array(test)
            digest = train._bytes_sha(a)
            check(digest not in cfg["data"]["sha256"].values(), "Repeated test bytes")
            windows = np.lib.stride_tricks.sliding_window_view(a, train.CONTEXT+1)[::train.CONTEXT].copy()
            total = obj.score(windows)
            count = len(windows) * train.CONTEXT
            receipt.update(test=total/count, test_sum=total, test_targets=count, test_sha256=digest,
                           test_s=time.monotonic()-before)
        receipt["elapsed_s"] = time.monotonic() - start
        return receipt


def preflight(row, device="cuda"):
    """Check stochastic 20% restart and sibling isolation, then time 100 updates.

    The synthetic periodic fixture never participates in search. The forecast
    of full-fit seconds excludes digesting, archiving and fresh test evaluation.
    """
    begin = time.monotonic()
    with _binding(row):
        runtime = _runtime(device)
        if device.startswith("cuda"):
            _torch().cuda.reset_peak_memory_stats()
        fixture, data = train._fixture(row["width"], 20)
        fixture.update({k: row[k] for k in ("batch", "optimizer", "lr", "wd", "schedule")})
        cfg, arrays = _prepare(fixture, data, device)
        engine = _engine(device)

        def finish(obj):
            obj.train_to(20)
            _account(obj, 20)
            return _digest(obj.snapshot())

        # The uncaptured implementation is the independent reference.
        expected = finish(_Reference(cfg, arrays))
        parent = engine(cfg, arrays)
        parent.train_to(4)
        _account(parent, 4)
        state = parent.snapshot()
        cutoff = _digest(state)
        parent.evaluate("train")
        parent.evaluate()
        check(_digest(parent.snapshot()) == cutoff, "Evaluation altered state")
        check(finish(parent) == expected, "Captured execution differs from reference")
        del parent
        check(finish(engine(cfg, arrays, state)) == expected, "Restoration drift")
        sibling = engine(cfg, arrays, state)
        sibling.action["lr_multiplier"] = .5
        sibling.train_to(20)
        _account(sibling, 20)
        changed = _digest(sibling.model.state_dict())
        del sibling
        repeat = engine(cfg, arrays, state)
        check(_digest(repeat.snapshot()) == cutoff, "Restored state differs from prefix")
        check(finish(repeat) == expected and _digest(state) == cutoff, "Sibling contamination")
        check(_digest(repeat.model.state_dict()) != changed, "Changed LR had no effect")
        del repeat, state

        profile = dict(fixture, steps=100)
        prof_cfg, arrays = _prepare(profile, data, device)
        train._sync(device)
        start = time.monotonic()
        obj = engine(prof_cfg, arrays)
        obj.train_to(0)
        obj.evaluate("train")
        setup = time.monotonic() - start
        obj._advance(profile["steps"])
        train._sync(device)
        update_s = time.monotonic() - start - setup
        _account(obj, profile["steps"])
        tick = time.monotonic()
        values = [obj.evaluate(), obj.evaluate("train")]
        probe = time.monotonic() - tick
        return dict(status="passed", runtime=runtime, fixture=fixture, atol=0, rtol=0,
                    checks=["eager equality", "probe purity", "unchanged restart",
                            "A-B-A isolation", "sampler and optimizer counters"],
                    cutoff_sha256=cutoff, state_sha256=expected, sibling_model_sha256=changed,
                    profile_updates=profile["steps"], profile_seconds=update_s, setup_s=setup,
                    probe_s=probe, profile_validation=values[0], profile_train=values[1],
                    targets_per_s=profile["steps"]*train.TARGETS/update_s,
                    projected_fit_s=setup + update_s*row["steps"]/profile["steps"] + 20*probe,
                    peak_allocated_bytes=(_torch().cuda.max_memory_allocated()
                                          if device.startswith("cuda") else None),
                    elapsed_s=time.monotonic()-begin)
