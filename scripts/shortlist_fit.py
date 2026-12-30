"""Interleaved, live training of shortlisted byte mixers.

Create one Live instance per candidate. Call advance serially on a single
visible device. A promotion continues the same model, optimizer, sampler,
schedule and CUDA graph in memory, restoring its private dropout RNG. No
other candidate's elapsed time or outcomes enter the returned prefix.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import random
import time

import numpy as np

from scripts import agent_train as train, scale_kernel as kernel
from tdmodel.branching import _torch
from tdmodel.horizon_metrics import check
from tdmodel.trajectory_collect import file_sha


@contextmanager
def _streams(device, saved):
    """Keep host selection RNGs independent of all training streams."""
    torch = _torch()
    cpu, numpy = random.getstate(), np.random.get_state()
    try:
        devices = [torch.cuda.current_device()] if device.startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            if saved:
                random.setstate(saved["rng_python"])
                np.random.set_state(saved["rng_numpy"])
                torch.set_rng_state(saved["rng_torch"])
                if saved["rng_cuda"]:
                    torch.cuda.set_rng_state(saved["rng_cuda"][0], device)
            yield
    finally:
        random.setstate(cpu)
        np.random.set_state(numpy)


def _score(obj, test):
    a = train._array(test)
    digest = train._bytes_sha(a)
    check(digest not in obj.config["data"]["sha256"].values(), "Repeated test bytes")
    windows = np.lib.stride_tricks.sliding_window_view(a, train.CONTEXT + 1)[::train.CONTEXT].copy()
    total = obj.score(windows)
    count = len(windows) * train.CONTEXT
    return dict(test=total/count, test_sum=total, test_targets=count, test_sha256=digest)


class Live:
    """One candidate. All returned observations, timing and counters are cumulative."""

    def __init__(self, row, data, device="cuda"):
        check(set(data) == {"train", "validation"}, "Only train and validation are admissible")
        self.row, self._data, self.device = dict(row), data, device
        self._obj = self._rng = None
        self._pct = 0
        self._closed = False
        self._train, self._seconds, self._segments = [], [], []

    def close(self):
        self._obj = self._data = self._rng = None
        self._closed = True

    def advance(self, pct, *, test=None, state_path=None, audit=False):
        """Advance to an absolute percentage. Use test only on sealed fresh fits.

        Full states are hashed at completion, on explicit save or in audits.
        Intermediate states never leave device memory during ordinary pruning.
        """
        check(not self._closed, "Closed candidate")
        check(type(pct) is int and pct in (20, 60, 100) and self._pct < pct,
              "Expected a strictly later 20, 60 or 100 percent cutoff")
        check(test is None or (self._pct == 0 and pct == 100), "Test only a fresh full fit")
        try:
            return self._advance(pct, test, state_path, audit)
        except BaseException:
            # A failed segment is never eligible to retry in place.
            self.close()
            raise

    def _advance(self, pct, test, state_path, audit):
        t0 = time.perf_counter()
        row, device = self.row, self.device
        cuda = device.startswith("cuda")
        with kernel._binding(row):
            if not self._pct:
                self._runtime = kernel._runtime(device)
            train._sync(device)
            if cuda:
                start, end = (_torch().cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
            with _streams(device, self._rng):
                if not self._pct:
                    cfg, arrays = kernel._prepare(row, self._data, device)
                    self._obj = kernel._engine(device)(cfg, arrays)
                    self._data = None
                obj = self._obj
                prior = obj.step
                check(prior * 100 == self._pct * row["steps"], "Continuation cursor drift")
                train._sync(device)
                init = time.perf_counter() - t0
                grid = [row["steps"] * j // 20 for j in range(pct//5 + 1)]
                offset = self._seconds[-1] if self._seconds else 0.
                for step in grid[len(self._train):]:
                    obj.train_to(step)
                    self._train.append(obj.evaluate("train"))
                    train._sync(device)
                    self._seconds.append(offset + (time.perf_counter() - t0))
                if pct < 100:
                    torch = _torch()
                    self._rng = dict(rng_python=random.getstate(), rng_numpy=np.random.get_state(),
                                     rng_torch=torch.get_rng_state(),
                                     rng_cuda=[torch.cuda.get_rng_state(device)] if cuda else [])
                if cuda:
                    end.record()
                    end.synchronize()
                kernel._account(obj, grid[-1])
                check([p["step"] for p in obj.curve] == grid and len(obj.telemetry) == len(grid)-1,
                      "Incomplete live observations")
                before = time.perf_counter()
                digest = None
                if pct == 100 or state_path is not None or audit:
                    state = obj.snapshot()
                    digest = kernel._digest(state)
                extras = {}
                if state_path is not None:
                    path = Path(state_path)
                    with path.open("xb") as out:
                        _torch().save(dict(state=state, row=row, config=obj.config, train=self._train,
                                           runtime=self._runtime, state_sha256=digest), out)
                        out.flush()
                        os.fsync(out.fileno())
                    extras.update(checkpoint_bytes=path.stat().st_size, checkpoint_sha256=file_sha(path))
                audit_s = time.perf_counter() - before
                test_s = 0.
                if test is not None:
                    before = time.perf_counter()
                    extras.update(_score(obj, test))
                    train._sync(device)
                    test_s = time.perf_counter() - before
            segment = dict(start=self._pct, stop=pct, updates=obj.step-prior,
                           targets=(obj.step-prior)*train.TARGETS, state_sha256=digest,
                           setup_s=init if prior == 0 else 0., resume_s=init if prior else 0.,
                           train_eval_s=self._seconds[-1]-offset, test_s=test_s, audit_s=audit_s,
                           cuda_s=start.elapsed_time(end)/1000 if cuda else None,
                           wall_s=time.perf_counter()-t0)
            self._segments.append(segment)
            self._pct = pct
            # Detached receipts remain immutable when the engine later advances.
            return deepcopy(dict(
                status="completed" if pct == 100 else "paused", row=row, config=obj.config,
                runtime=self._runtime, grid=grid, train=self._train, seconds=self._seconds,
                validation=[p["value"] for p in obj.curve], updates=obj.step,
                targets=obj.samples_consumed * train.CONTEXT, telemetry=obj.telemetry,
                eval_targets=len(grid) * 2 * train.PROBES * train.CONTEXT, state_sha256=digest,
                segments=self._segments, setup_s=self._segments[0]["setup_s"],
                resume_s=sum(s["resume_s"] for s in self._segments),
                audit_s=sum(s["audit_s"] for s in self._segments), test_s=test_s,
                cuda_s=sum(s["cuda_s"] for s in self._segments) if cuda else None,
                elapsed_s=sum(s["wall_s"] for s in self._segments), **extras))


def fit(row, data, test=None, device="cuda", state_path=None):
    obj = Live(row, data, device)
    try:
        return obj.advance(100, test=test, state_path=state_path)
    finally:
        obj.close()


def preflight(row, device="cuda"):
    """Verify the original kernel, then interleave six separate live candidates."""
    t0 = time.perf_counter()
    report = kernel.preflight(row, device)
    fixture = report["fixture"]
    _, data = train._fixture(16, 20)
    rows = [dict(fixture, seed=fixture["seed"]+i) for i in range(6)]
    runs = [Live(r, data, device) for r in rows]
    try:
        prefixes = [run.advance(20, audit=i == 0) for i, run in enumerate(runs)]
        partial = [run.advance(60) for run in reversed(runs)]
        finals = [run.advance(100) for run in runs]
        check(prefixes[0]["state_sha256"] == report["cutoff_sha256"], "Changed prefix")
        check(finals[0]["state_sha256"] == report["state_sha256"], "Interleaved state drift")
        for prefix, mid, final in zip(prefixes, reversed(partial), finals, strict=True):
            check(prefix["validation"] == final["validation"][:5]
                  and mid["train"] == final["train"][:13]
                  and final["segments"][:2] == mid["segments"]
                  and sum(s["targets"] for s in final["segments"]) == final["targets"]
                  and final["targets"] == 20 * row["batch"] * train.CONTEXT,
                  "Invalid live receipt")
        check(len({f["state_sha256"] for f in finals}) == 6, "Expected distinct seeds")
        if device.startswith("cuda"):
            report["peak_allocated_bytes"] = _torch().cuda.max_memory_allocated()
    finally:
        for run in runs:
            run.close()
    ref = kernel.fit(rows[-1], data, device=device)
    check(ref["state_sha256"] == finals[-1]["state_sha256"], "Reverse-order replay drift")
    report.update(live_digests=[f["state_sha256"] for f in finals],
                  live_segments=finals[0]["segments"], elapsed_s=time.perf_counter()-t0)
    report["checks"].extend(["six interleaved fits", "20% and 60% live promotion",
                             "forward and reverse order replay"])
    return report
