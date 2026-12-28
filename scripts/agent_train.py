"""Train matched byte-LM candidates and resume selected 20% checkpoints.

Use one Worker per process. Only pass train and validation arrays to run().
The caller seals the decision manifest before passing its SHA-256 as binding
to a suffix or to test(). Each run ID and stage is single-use, including on
failure. Restore only from locally produced, trusted experiment directories.

Enable probe30 for a 30% observation in suffix and full runs. This supports
10%/30% successive-halving replay. The API still only pauses at 20%.

CUDA_VISIBLE_DEVICES=0 python -m scripts.agent_train runs/profile0 --width 384 --probe30
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import time

import numpy as np

from tdmodel import transfer_engine as transfer
from tdmodel.branching import _assert_equal, _configure_runtime, _hash, _torch
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check
from tdmodel.trajectory_collect import file_sha, write_json


CONTEXT, BATCH, PROBES = 64, 8, 128
TARGETS = CONTEXT * BATCH
SOURCES = ("scripts/agent_train.py", "tdmodel/transfer_engine.py", "tdmodel/branching.py",
           "tdmodel/horizon_collect.py", "tdmodel/architecture_collect.py",
           "tdmodel/trajectory_collect.py", "tdmodel/horizon_metrics.py")


def parameters(width=384):
    """Two causal mixer blocks, a byte embedding, final norm and untied head."""
    check(type(width) is int and 16 <= width <= 1024 and width % 8 == 0, "Invalid mixer width")
    temporal = 2 * CONTEXT * (CONTEXT + 1)
    return 514 * width + 2 * (temporal + 8 * width * width + 9 * width)


def _array(values):
    a = np.asarray(values)
    check(a.ndim == 1 and len(a) > CONTEXT and a.dtype.kind in "ui"
          and a.min() >= 0 and a.max() <= 255, "Expected 1D byte IDs")
    return np.ascontiguousarray(a, dtype=np.int64)


def _bytes_sha(a):
    return hashlib.sha256(a.astype(np.uint8).tobytes()).hexdigest()


def _prepare(row, data, device):
    check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", row["run_id"]), "Unsafe run ID")
    check(row["architecture"] == "causal_mixer" and row.get("cell", "causal_mixer") == "causal_mixer",
          "Expected a causal mixer")
    check(type(row["parameters"]) is int and parameters(row["width"]) == row["parameters"],
          "Wrong parameter count")
    check(set(data) == {"train", "validation"}, "Pass only training and validation arrays")
    size = row["train_bytes"]
    check(type(size) is int and CONTEXT < size <= len(data["train"]), "Invalid train_bytes")
    cfg = transfer.config(dict(row, cell="causal_mixer"), device=device)
    check(row["steps"] % 20 == 0, "Schedule must contain whole 5% steps")
    arrays = dict(train=_array(data["train"][:size]), validation=_array(data["validation"]))
    cfg["model"].update(width=row["width"], layers=2, ff_hidden=4 * row["width"],
                        context_length=CONTEXT, parameters=row["parameters"])
    cfg["training"].update(batch_size=BATCH, eval_batches=PROBES // BATCH)
    cfg["optimizer"]["fused"] = device.startswith("cuda")
    cfg["checkpoints"] = [.2, 1.]
    cfg["data"] = dict(kind="text", name=row["dataset"], train_bytes=size,
                       validation_bytes=len(arrays["validation"]),
                       sha256={k: _bytes_sha(v) for k, v in arrays.items()})
    return cfg, arrays


class _Engine(transfer.TransferEngine):
    """Same 512-target updates and RNG streams as the prior two-block mixer."""

    def __init__(self, cfg, arrays, state=None):
        super().__init__(cfg, arrays)
        torch = _torch()
        opt = cfg["optimizer"]
        if opt["fused"]:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=opt["learning_rate"],
                                                weight_decay=opt["weight_decay"],
                                                betas=tuple(opt["betas"]), fused=True)
        check(sum(p.numel() for p in self.model.parameters()) == cfg["model"]["parameters"],
              "Realized width differs from plan")
        if state is not None:
            self.restore(state)
        self.windows = {k: np.lib.stride_tricks.sliding_window_view(v, CONTEXT+1)
                        for k, v in arrays.items()}

    def _batch(self, split, starts):
        # A single contiguous transfer includes both the inputs and their shifted labels.
        ids = _torch().as_tensor(self.windows[split][starts], device=self.config["device"])
        return ids[:, :-1], ids[:, 1:]

    def score(self, windows):
        """Token-weighted NLL sum over complete windows with fixed context resets."""
        torch = _torch()
        modes = [(m, m.training) for m in self.model.modules()]
        self.model.eval()
        total = 0.
        try:
            with torch.inference_mode():
                for offset in range(0, len(windows), PROBES):
                    ids = torch.as_tensor(windows[offset:offset+PROBES], device=self.config["device"])
                    logits = self.model(ids[:, :-1])
                    losses = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, 256), ids[:, 1:].reshape(-1), reduction="none")
                    total += float(losses.sum(dtype=torch.float64))
        finally:
            for module, mode in modes:
                module.training = mode
        if not math.isfinite(total):
            raise FloatingPointError("Nonfinite evaluation loss")
        return total

    def evaluate(self, split="validation"):
        views = self.windows[split]
        starts = np.linspace(0, len(views)-1, num=PROBES, dtype=int)
        return self.score(views[starts]) / (PROBES * CONTEXT)

    def snapshot(self):
        self.optimizer.zero_grad(set_to_none=True)
        check(all(m.training for m in self.model.modules()), "Unexpected checkpoint mode")
        return super().snapshot()


def _sync(device):
    if device.startswith("cuda"):
        _torch().cuda.synchronize()


def _save(path, state):
    """Use immutable serialized bytes for both the in-process cache and disk."""
    buf = io.BytesIO()
    _torch().save(state, buf)
    blob = buf.getvalue()
    with path.open("xb") as out:
        out.write(blob)
        out.flush()
        os.fsync(out.fileno())
    digest = hashlib.sha256(blob).hexdigest()
    check(file_sha(path) == digest, "Checkpoint write did not verify")
    return blob, digest


def _load(path, digest, cached=None):
    # Validate the durable copy even when serving an in-process cache hit.
    if cached is not None:
        check(file_sha(path) == digest, "Checkpoint changed on disk")
    blob = path.read_bytes() if cached is None else cached
    check(hashlib.sha256(blob).hexdigest() == digest, "Checkpoint hash mismatch")
    return _torch().load(io.BytesIO(blob), map_location="cpu", weights_only=False)


class Worker:
    """A sequential training worker. Each physical segment has its own receipt."""

    def __init__(self, root, device="cuda", *, probe30=False):
        check(type(probe30) is bool, "probe30 must be boolean")
        self.probe30 = probe30
        self.root = Path(root)
        self.device = device
        self.cache = OrderedDict()
        base = Path(__file__).resolve().parents[1]
        self.sources = {f: file_sha(base/f) for f in SOURCES}

    def _restore(self, row, cfg, arrays, stage):
        key = row["run_id"]
        src = self.root / stage / (key + ".pt")
        receipt = json.loads(src.with_suffix(".json").read_text())
        check(receipt["status"] == "completed" and receipt["row"] == row and
              receipt["config"] == cfg and receipt["sources"] == self.sources, "Changed run binding")
        digest = receipt["checkpoint_sha256"]
        state = _load(src, digest, self.cache.get(digest))
        check(state["row"] == row and state["binding"] == receipt["binding"] and
              state["stage"] == receipt["stage"] and state["train"] == receipt["train"],
              "Checkpoint provenance mismatch")
        obj = _Engine(cfg, arrays, state)
        expected = row["steps"] // 5 if stage == "prefix" else row["steps"]
        check(obj.step == expected and obj.samples_consumed == BATCH * expected and
              [p["step"] for p in obj.curve] == receipt["grid"] and
              [p["value"] for p in obj.curve] == receipt["validation"], "Checkpoint progress mismatch")
        return obj, receipt

    def run(self, row, data, stage, binding):
        """Run 'prefix', 'suffix' or 'full'. Only suffix resumes training."""
        check(stage in ("prefix", "suffix", "full"), "Unknown training stage")
        return self._attempt(row, data, stage, binding, None)

    def test(self, row, data, test_bytes, binding):
        """Score a committed final choice on an independently supplied test array."""
        check(test_bytes is not None, "Missing test data")
        return self._attempt(row, data, "test", binding, test_bytes)

    def _attempt(self, row, data, stage, binding, test_bytes):
        begin = time.monotonic()
        check(isinstance(binding, str) and re.fullmatch("[a-f0-9]{64}", binding), "Expected SHA-256 binding")
        cfg, arrays = _prepare(row, data, self.device)
        folder = self.root / (stage if stage in ("prefix", "test") else "final")
        folder.mkdir(exist_ok=True, parents=True)
        rid = row["run_id"]
        path = folder / (rid + ".pt")
        if path.exists() or path.with_suffix(".json").exists():
            raise FileExistsError(path)
        log = dict(row=row, stage=stage, binding=binding, config=cfg, sources=self.sources,
                   gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), created=now())
        write_json(folder / (rid + ".attempt.json"), dict(log, status="started"))
        obj = None
        first = 0
        try:
            parent = None
            if stage in ("suffix", "test"):
                obj, parent = self._restore(row, cfg, arrays, "prefix" if stage == "suffix" else "final")
                first = obj.step
                log.update(parent_sha256=parent["checkpoint_sha256"], parent_binding=parent["binding"])
            else:
                obj = _Engine(cfg, arrays)
            _sync(self.device)
            log["setup_s"] = time.monotonic() - begin
            if stage == "test":
                check(obj.evaluate() == parent["validation"][-1], "Final validation failed to replay")
                test = _array(test_bytes)
                test_sha = _bytes_sha(test)
                check(test_sha not in cfg["data"]["sha256"].values(), "Reused training or validation split")
                windows = np.lib.stride_tricks.sliding_window_view(test, CONTEXT+1)[::CONTEXT].copy()
                total = obj.score(windows)
                count = len(windows) * CONTEXT
                log.update(test=total/count, test_sum=total, test_targets=count, test_sha256=test_sha,
                           test_bytes=len(test), validation=parent["validation"][-1],
                           checkpoint_sha256=parent["checkpoint_sha256"], eval_targets=count + PROBES*CONTEXT)
            else:
                train = list(parent["train"]) if parent else []
                grid = [row["steps"] * j // 20 for j in range(5)]
                if stage != "prefix":
                    if self.probe30:
                        grid.append(3 * row["steps"] // 10)
                    grid.append(row["steps"])
                segments = []
                start = time.monotonic()
                for step in grid[len(train):]:
                    before, tick = obj.step, time.monotonic()
                    obj.train_to(step)
                    train.append(obj.evaluate("train"))
                    segments.append(dict(start=before, stop=step, elapsed_s=time.monotonic()-tick))
                _sync(self.device)
                check([p["step"] for p in obj.curve] == grid and obj.samples_consumed == obj.step * BATCH,
                      "Unexpected observation grid or sampler position")
                log.update(train=train, validation=[p["value"] for p in obj.curve], grid=grid,
                           eval_targets=2 * PROBES * CONTEXT * (len(grid) - (5 if parent else 0)),
                           telemetry=obj.telemetry, segments=segments, train_eval_s=time.monotonic()-start)
                start = time.monotonic()
                state = dict(obj.snapshot(), row=row, binding=binding, train=train, stage=stage)
                blob, digest = _save(path, state)
                log.update(checkpoint_sha256=digest, checkpoint_bytes=len(blob),
                           checkpoint_s=time.monotonic()-start)
                if stage == "prefix":
                    self.cache[digest] = blob
                    if len(self.cache) > 4:
                        self.cache.popitem(last=False)
            _sync(self.device)
            updates = obj.step - first
            log.update(status="completed", updates=updates, targets=updates*TARGETS,
                       completed=now(), elapsed_s=time.monotonic()-begin)
            write_json(path.with_suffix(".json"), log)
            return log
        except BaseException as exc:
            if obj is not None and stage != "test":
                try:
                    _, log["failed_checkpoint_sha256"] = _save(folder / (rid + ".failed.pt"), obj.snapshot())
                except Exception as error:
                    log["snapshot_error"] = type(error).__name__
            updates = obj.step - first if obj is not None else 0
            write_json(folder / (rid + ".failed.json"), dict(log, status="failed", error=type(exc).__name__,
                       updates=updates, targets=updates*TARGETS, completed=now(), elapsed_s=time.monotonic()-begin))
            raise


def _fixture(width, steps):
    """Periodic plus noisy bytes for integrity and timing, excluded from model selection."""
    rng = np.random.default_rng(73011)
    data = {}
    for key, length in (("train", 65536), ("validation", 16384)):
        stream = np.arange(length, dtype=np.int64) % 16 + 65
        stream[::7] = rng.integers(32, 127, size=len(stream[::7]))
        data[key] = stream
    row = dict(run_id="fixture", dataset="synthetic-periodic-noise", architecture="causal_mixer",
               train_bytes=len(data["train"]), seed=570031, steps=steps, lr=.00167, wd=.075,
               width=width, parameters=parameters(width), schedule="cosine")
    return row, data


def _runtime(device):
    torch = _configure_runtime({"device": device, "threads": 2})
    cuda = device.startswith("cuda")
    return dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                numpy=np.__version__, precision="float32", fused_adamw=cuda, tf32=False if cuda else None,
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG") if cuda else None,
                device=torch.cuda.get_device_name() if cuda else platform.machine(),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES") if cuda else None, backend=device)


def verify(root, width=384, device="cuda", *, probe30=False):
    """Uninterrupted vs restored A, changed sibling B, repeated A from durable bytes."""
    begin = time.monotonic()
    root = Path(root)
    row, data = _fixture(width, 20)
    binding = _hash(row)
    cfg, arrays = _prepare(row, data, device)
    runtime = _runtime(device)
    direct = Worker(root/"uninterrupted", device, probe30=probe30)
    split = Worker(root/"resumed", device, probe30=probe30)
    whole = direct.run(row, data, "full", binding)
    prefix = split.run(row, data, "prefix", binding)
    parent, _ = split._restore(row, cfg, arrays, "prefix")
    initial = parent.snapshot()
    check(parent.evaluate("train") == prefix["train"][-1] and parent.evaluate() == prefix["validation"][-1],
          "Probe replay failed")
    _assert_equal(initial, parent.snapshot())
    resumed = split.run(row, data, "suffix", _hash(prefix))
    check(whole["train"] == resumed["train"] and whole["validation"] == resumed["validation"] and
          whole["targets"] == prefix["targets"] + resumed["targets"], "Split run differs from full")
    pristine, _ = direct._restore(row, cfg, arrays, "final")
    expected = pristine.snapshot()
    observed, _ = split._restore(row, cfg, arrays, "final")
    _assert_equal(expected, observed.snapshot())
    changed, _ = split._restore(row, cfg, arrays, "prefix")
    changed.action["lr_multiplier"] = .5
    changed.train_to(row["steps"])
    sibling = changed.snapshot()
    _, sibling_sha = _save(root / "sibling.pt", sibling)
    check(not _torch().equal(sibling["model"]["tokens.weight"], expected["model"]["tokens.weight"]),
          "Changed learning rate did not alter training")
    # Restore afresh after the sibling, including RNGs shared within the process.
    repeated, _ = Worker(split.root, device, probe30=probe30)._restore(row, cfg, arrays, "prefix")
    _assert_equal(initial, repeated.snapshot())
    for step in resumed["grid"][len(prefix["grid"]):]:
        repeated.train_to(step)
    repeat = repeated.snapshot()
    _assert_equal(expected, repeat)
    _, repeat_sha = _save(root / "repeat.pt", repeat)
    check(file_sha(split.root/"prefix"/"fixture.pt") == prefix["checkpoint_sha256"], "Parent changed")
    receipt = dict(status="passed", atol=0, rtol=0, probe30=probe30, checks=["probe purity", "full versus resumed",
                   "A-B-A sibling isolation", "fresh disk restore", "parent hash", "target accounting"],
                   sources=direct.sources, runtime=runtime, row=row, sibling_sha256=sibling_sha,
                   repeat_sha256=repeat_sha, checkpoint_sha256=prefix["checkpoint_sha256"],
                   validation=whole["validation"], elapsed_s=time.monotonic()-begin, finished=now())
    write_json(root/"verify.json", receipt)
    return receipt


def profile(root, width=384, steps=200, device="cuda", *, probe30=False):
    """Measure real prefix and suffix costs after an unchanged-restoration check."""
    root = Path(root)
    receipt = json.loads((root/"verify.json").read_text())
    worker = Worker(root/"profile", device, probe30=probe30)
    runtime = _runtime(device)
    check(receipt["status"] == "passed" and receipt["atol"] == receipt["rtol"] == 0 and
          receipt["row"]["width"] == width and receipt["sources"] == worker.sources and
          receipt["runtime"] == runtime and receipt["probe30"] == probe30,
          "Profile requires a matching restoration receipt")
    row, data = _fixture(width, steps)
    if device.startswith("cuda"):
        _torch().cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    prefix = worker.run(row, data, "prefix", _hash(row))
    suffix = worker.run(row, data, "suffix", _hash(prefix))
    elapsed = time.monotonic()-begin
    check(suffix["validation"][-1] < prefix["validation"][0], "No development loss decrease")
    result = dict(status="passed", fixture_only=True, row=row, runtime=runtime, probe30=probe30,
                  verify_sha256=file_sha(root/"verify.json"), sources=worker.sources,
                  prefix_s=prefix["elapsed_s"], suffix_s=suffix["elapsed_s"], elapsed_s=elapsed,
                  updates_per_s=steps/elapsed, suffix_updates_per_s=suffix["updates"]/suffix["train_eval_s"],
                  targets=steps*TARGETS, eval_targets=prefix["eval_targets"]+suffix["eval_targets"],
                  checkpoint_bytes=prefix["checkpoint_bytes"]+suffix["checkpoint_bytes"],
                  peak_allocated_bytes=_torch().cuda.max_memory_allocated() if device.startswith("cuda") else None,
                  validation=suffix["validation"], finished=now())
    write_json(root/"profile.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--probe30", action="store_true", help="Measure training and validation at 30%")
    parser.add_argument("--mode", choices=("verify", "profile", "both"), default="both")
    args = parser.parse_args()
    if args.mode != "profile":
        print(json.dumps(verify(args.root, args.width, args.device, probe30=args.probe30)), flush=True)
    if args.mode != "verify":
        print(json.dumps(profile(args.root, args.width, args.steps, args.device, probe30=args.probe30)), flush=True)
