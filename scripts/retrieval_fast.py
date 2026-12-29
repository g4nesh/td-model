"""Accelerated paired byte-mixer training for the retrieval/split experiment.

One isolated process per GPU, including the preflight. Run on *both* GPUs:

    CUDA_VISIBLE_DEVICES=0 python -m scripts.retrieval_fast ROOT/profile0 --steps 6400

Check both receipts with check_profiles(ROOT, mode) before entering
`with binding(mode): ...` around the bank. The stock Worker retains responsibility
for evaluation, immutable attempts, checkpoint I/O and segment timing.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from unittest.mock import patch

import numpy as np

from scripts import agent_train as train
from tdmodel.branching import _assert_equal, _check_deadline, _hash, _torch
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


SOURCE = "scripts/retrieval_fast.py"
MODES = ("graph", "resident", "eager")
_REFERENCE = train._Engine


def _draw(generator, limit, updates):
    # Keep the original call shape and CPU generator across PyTorch versions.
    torch = _torch()
    return torch.stack([torch.randint(0, limit, (train.BATCH,), generator=generator)
                        for _ in range(updates)])


class _Resident(_REFERENCE):
    """Transfer the training bytes once. Stage no further than the next probe."""

    def __init__(self, cfg, arrays, state=None):
        super().__init__(cfg, arrays, state)
        self.device = cfg["device"]
        if self.step < cfg["training"]["steps"]:
            self._views = _torch().as_tensor(arrays["train"], device=self.device).unfold(
                0, train.CONTEXT + 1, 1)

    def _backward(self, ids):
        torch = _torch()
        loss = torch.nn.functional.cross_entropy(
            self.model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()
        # Keep the original norm and clipping operations. Combine the loss and
        # gradient finite checks into one synchronization *before* AdamW.
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config["optimizer"]["clip_norm"],
            error_if_nonfinite=False)
        return loss.detach(), norm, torch.isfinite(loss.detach()) & torch.isfinite(norm)

    def _gradients(self, ids):
        self.optimizer.zero_grad(set_to_none=True)
        return self._backward(ids)

    def _advance(self, stop):
        torch = _torch()
        begin = self.step
        rng = torch.Generator().set_state(self.data_rng.get_state())
        starts = _draw(rng, len(self._views), stop - begin)
        ids = self._views.index_select(0, starts.flatten().to(self.device)).view(
            -1, train.BATCH, train.CONTEXT + 1)
        try:
            for batch in ids:
                _check_deadline(self.deadline)
                for group in self.optimizer.param_groups:
                    group["lr"] = self.learning_rate()
                    group["weight_decay"] = (self.config["optimizer"]["weight_decay"]
                                             * self.action["wd_multiplier"])
                loss, norm, finite = self._gradients(batch)
                if not bool(finite):
                    raise FloatingPointError(f"Nonfinite loss or gradient at update {self.step+1}")
                self.optimizer.step()
                self.step += 1
                self.samples_consumed += train.BATCH
                _check_deadline(self.deadline)
        finally:
            # A failure snapshot must not include prefetched, unconsumed data.
            if self.step == stop:
                self.data_rng.set_state(rng.get_state())
            elif self.step > begin:
                _draw(self.data_rng, len(self._views), self.step - begin)
        return loss, norm

    def train_to(self, stop, checkpoint_steps=()):
        _check_deadline(self.deadline)
        cfg = self.config["training"]
        check(self.step <= stop <= cfg["steps"], "Invalid continuation endpoint")
        self.model.train()
        if not self.curve:
            self.curve.append({"step": 0., "value": self.evaluate()})
        snapshots = {}
        checkpoints = set(checkpoint_steps)
        probes = {s for s in range(self.step + 1, stop + 1)
                  if s % cfg["eval_every"] == 0 or s in checkpoints or s == stop}
        for endpoint in sorted(probes):
            loss, norm = self._advance(endpoint)
            self.curve.append({"step": float(endpoint), "value": self.evaluate()})
            squares = _torch().stack([p.detach().square().sum() for p in self.model.parameters()])
            self.telemetry.append(dict(step=endpoint, train_loss=float(loss),
                                       gradient_norm=float(norm), weight_norm=math.sqrt(sum(squares.tolist())),
                                       learning_rate=self.optimizer.param_groups[0]["lr"]))
            if endpoint in checkpoints:
                snapshots[endpoint] = self.snapshot()
        return snapshots


class _Graph(_Resident):
    """Capture only the static gradient calculations, keeping AdamW and LR exact."""

    def __init__(self, cfg, arrays, state=None):
        check(cfg["device"].startswith("cuda"), "Graph mode requires CUDA")
        super().__init__(cfg, arrays, state)
        if self.step >= cfg["training"]["steps"]:
            return  # test-only restore
        torch = _torch()
        self._ids = torch.zeros((train.BATCH, train.CONTEXT + 1), device=self.device,
                                dtype=torch.long)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # Warm-up is billed as setup on each new run and each training restore.
        # It must not advance dropout RNG, data RNG, optimizer state or weights.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.optimizer.zero_grad(set_to_none=True)
                    self._backward(self._ids)
            torch.cuda.current_stream().wait_stream(stream)
            self.optimizer.zero_grad(set_to_none=True)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._outputs = self._backward(self._ids)
        # No accumulation kernels were captured because grads started as None.
        # snapshot() clears the Python grad references, so retain the graph's
        # output buffers for continuation after an in-process checkpoint.
        self._buffers = [(p, p.grad) for p in self.model.parameters()]
        check(all(buf is not None for _, buf in self._buffers), "Missing captured gradient")

    def _gradients(self, ids):
        if self._buffers[0][0].grad is None:
            for p, buf in self._buffers:
                p.grad = buf
        self._ids.copy_(ids)
        self._graph.replay()
        return self._outputs


@contextmanager
def binding(mode="graph"):
    """Select the worker in one dedicated process. Never share between threads."""
    check(mode in MODES and SOURCE not in train.SOURCES, "Invalid or nested training mode")
    engine = {"graph": _Graph, "resident": _Resident, "eager": _REFERENCE}[mode]
    original_prepare, original_runtime = train._prepare, train._runtime

    def prepare(row, data, device):
        cfg, arrays = original_prepare(row, data, device)
        cfg["metadata"]["retrieval_backend"] = mode
        return cfg, arrays

    def runtime(device):
        return dict(original_runtime(device), retrieval_backend=mode)

    with patch.multiple(train, _Engine=engine, _prepare=prepare, _runtime=runtime,
                        SOURCES=(*train.SOURCES, SOURCE)):
        yield train


@contextmanager
def _utilization(device):
    """Sample nvidia-smi during training only. Lack of counters is not 0% usage."""
    samples, process = [], None
    if device.startswith("cuda"):
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", str(_torch().cuda.current_device()))
        try:
            process = subprocess.Popen(
                ["nvidia-smi", "--id=" + gpu, "--query-gpu=utilization.gpu",
                 "--format=csv,noheader,nounits", "--loop-ms=500"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            pass
    try:
        yield samples
    finally:
        if process is not None:
            process.terminate()
            lines, _ = process.communicate()
            samples.extend(int(x) for x in lines.splitlines() if x.strip().isdigit())


def _benchmark(root, row, data, device):
    worker = train.Worker(root, device, probe30=True)
    test = np.random.default_rng(398061).integers(0, 256, 65536, dtype=np.int64)
    if device.startswith("cuda"):
        _torch().cuda.reset_peak_memory_stats()
    with _utilization(device) as usage:
        full = worker.run(row, data, "full", _hash(row))
    score = worker.test(row, data, test, _hash(full))
    summary = dict(full_s=full["elapsed_s"], test_s=score["elapsed_s"],
                   elapsed_s=full["elapsed_s"] + score["elapsed_s"],
                   setup_s=full["setup_s"], train_eval_s=full["train_eval_s"],
                   checkpoint_s=full["checkpoint_s"], targets=full["targets"],
                   targets_per_s=full["targets"] / full["elapsed_s"],
                   peak_allocated_bytes=(_torch().cuda.max_memory_allocated()
                                         if device.startswith("cuda") else None),
                   gpu_utilization_pct=statistics.mean(usage) if usage else None,
                   gpu_samples_pct=usage, test=score["test"],
                   checkpoint_sha256=full["checkpoint_sha256"])
    state = train._load(root/"final"/"fixture.pt", full["checkpoint_sha256"])
    check(state["config_hash"] == _hash(full["config"]), "Profile configuration mismatch")
    # The implementation label is deliberately different. Check every other
    # config field plus the complete serialized state including both RNGs.
    config = full["config"]
    config["metadata"].pop("retrieval_backend", None)
    state["config_hash"] = _hash(config)
    return summary, state


def compare(root, width=320, steps=6400, device="cuda", mode="graph"):
    """Run E0 using synthetic data, with a separate matched full-run comparison."""
    root = Path(root)
    check(mode in MODES and (mode != "graph" or device.startswith("cuda")), "Invalid mode/device")
    check(type(steps) is int and steps >= 20 and steps % 20 == 0, "Invalid profile horizon")
    row, data = train._fixture(width, steps)
    started = time.monotonic()
    train.verify(root/"reference", width, device, probe30=True)
    with binding(mode):
        train.verify(root, width, device, probe30=True)
    eager, expected = _benchmark(root/"eager", row, data, device)
    with binding(mode):
        candidate, observed = _benchmark(root/"candidate", row, data, device)
        _assert_equal(expected, observed)
        check(eager["test"] == candidate["test"], "Test score mismatch")
        profile = train.profile(root, width, steps, device, probe30=True)
        final = read(root/"profile"/"final"/"fixture.json")
        # Promotion adds a binding and stage, all numerics must still match.
        promoted = train._load(root/"profile"/"final"/"fixture.pt", final["checkpoint_sha256"])
        check(promoted["config_hash"] == _hash(final["config"]), "Promotion configuration mismatch")
        for key in ("binding", "stage", "config_hash"):
            promoted.pop(key)
            observed.pop(key)
        _assert_equal(observed, promoted)
    result = dict(status="passed", mode=mode, fixture_only=True, atol=0, rtol=0,
                  eager=eager, candidate=candidate, runtime=profile["runtime"], row=row,
                  sources=profile["sources"], speedup=eager["full_s"]/candidate["full_s"],
                  profile_sha256=file_sha(root/"profile.json"),
                  reference_verify_sha256=file_sha(root/"reference"/"verify.json"),
                  elapsed_s=time.monotonic()-started, finished=now())
    write_json(root/"comparison.json", result)
    return result


def check_profiles(root, mode="graph"):
    """Require both same-backend comparison receipts in addition to bank checks."""
    check(mode in MODES, "Invalid mode")
    for gpu in (0, 1):
        folder = Path(root)/f"profile{gpu}"
        comparison = read(folder/"comparison.json")
        profile = read(folder/"profile.json")
        check(comparison["mode"] == mode == comparison["runtime"]["retrieval_backend"] and
              comparison["runtime"] == profile["runtime"] and profile["runtime"]["gpu"] == str(gpu)
              and profile["runtime"]["backend"] == "cuda" and comparison["status"] == "passed"
              and comparison["fixture_only"] is True and comparison["atol"] == comparison["rtol"] == 0
              and comparison["sources"] == profile["sources"]
              and comparison["sources"][SOURCE] == file_sha(Path(__file__))
              and comparison["row"] == profile["row"]
              and comparison["profile_sha256"] == file_sha(folder/"profile.json")
              and comparison["reference_verify_sha256"] == file_sha(folder/"reference"/"verify.json"),
              f"Invalid GPU {gpu} equivalence profile")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=MODES, default="graph")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--steps", type=int, default=6400)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args))), flush=True)
