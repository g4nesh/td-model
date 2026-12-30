"""Causal byte Transformers for a live search, one process per GPU.

Each candidate owns its model, optimizer, CPU window generator and CUDA
gradient graph. Only initialization consumes the default generator, inside
a fork. Neither decoder uses dropout. Paused candidates stay resident.
Timing is cumulative active wall time, including setup and every probe.
Test scoring and optional checkpoint serialization are separate calls.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path
import time

import numpy as np

from scripts import agent_train as train, scale_kernel as kernel
from tdmodel.branching import _cpu_copy, _torch
from tdmodel.horizon_metrics import check
from tdmodel.trajectory_collect import file_sha

CONTEXT, PROBES, HEAD = 64, 128, 64


def _hidden(width):
    return ((8 * width + 3 * 64 - 1) // (3 * 64)) * 64


def parameters(architecture, width, depth):
    """Two untied vocabulary matrices, decoder layers and final norm."""
    check(architecture in ("gelu", "swiglu") and type(width) is int and width > 0
          and width % HEAD == 0 and type(depth) is int and depth > 0, "Invalid architecture")
    w = width
    if architecture == "gelu":
        return (512 + CONTEXT + 2) * w + depth * (12*w*w + 4*w)
    return 513*w + depth * (4*w*w + 3*w*_hidden(w) + 2*w)


def _model(row):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    w, depth = row["width"], row["depth"]
    rope = row["architecture"] == "swiglu"

    class RMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(w))

        def forward(self, x):
            return self.weight * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)

    def norm():
        return RMSNorm() if rope else nn.LayerNorm(w)

    def rotate(x, cos, sin):
        u, v = x.float().chunk(2, dim=-1)
        return torch.cat((u*cos - v*sin, u*sin + v*cos), dim=-1).to(x.dtype)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.second = norm(), norm()
            self.qkv = nn.Linear(w, 3*w, bias=False)
            self.proj = nn.Linear(w, w, bias=False)
            hidden = _hidden(w) if rope else 4*w
            self.up = nn.Linear(w, 2*hidden if rope else hidden, bias=False)
            self.down = nn.Linear(hidden, w, bias=False)

        def forward(self, x, cos, sin):
            n, t, _ = x.shape
            q, k, v = self.qkv(self.first(x)).view(n, t, 3, w//HEAD, HEAD).permute(2, 0, 3, 1, 4).unbind()
            if rope:
                q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(attn.transpose(1, 2).reshape(n, t, w))
            h = self.up(self.second(x))
            if rope:
                gate, value = h.chunk(2, dim=-1)
                h = F.silu(gate) * value
            else:
                h = F.gelu(h)
            return x + self.down(h)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.token = nn.Embedding(256, w)
            if rope:
                angle = torch.arange(CONTEXT)[:, None] * (10000. ** (-torch.arange(0, HEAD, 2) / HEAD))
                self.register_buffer("cos", angle.cos())
                self.register_buffer("sin", angle.sin())
            else:
                self.pos = nn.Embedding(CONTEXT, w)
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.final = norm()
            self.readout = nn.Linear(w, 256, bias=False)

        def forward(self, ids):
            x = self.token(ids)
            t = ids.shape[1]
            cos = sin = None
            if rope:
                cos, sin = self.cos[:t], self.sin[:t]
            else:
                x = x + self.pos.weight[:t]
            for block in self.blocks:
                x = block(x, cos, sin)
            return self.readout(self.final(x))

    return Decoder()


def _array(data):
    if isinstance(data, (bytes, bytearray, memoryview)):
        data = np.frombuffer(data, dtype=np.uint8)
    return train._array(data)


def _lr(row, update):
    warm = row["steps"] // 20
    phase = (update-warm) / (row["steps"]-warm)
    return row["lr"] * (update/warm if update <= warm else .55 + .45*math.cos(math.pi*phase))


def _validate(row):
    count = parameters(row["architecture"], row["width"], row["depth"])
    check(type(row["steps"]) is int and row["steps"] >= 20 and row["steps"] % 20 == 0
          and type(row["batch"]) is int and row["batch"] in (16, 32)
          and row["optimizer"] in ("adam", "adamw") and 0 < row["lr"] < math.inf
          and 0 <= row["wd"] < math.inf and type(row["seed"]) is int and 0 <= row["seed"] < 2**32
          and row.get("parameters", count) == count, "Invalid training configuration")
    return count


class Live:
    """Train at absolute 5% boundaries. Never pass a test fold to the constructor."""

    def __init__(self, row, data, device="cuda", *, _state=None, _eager=False):
        begin = time.perf_counter()
        self.row = dict(row)
        self.count = _validate(row)
        size = row["train_bytes"]
        check(set(data) == {"train", "validation"} and type(size) is int
              and CONTEXT < size <= len(data["train"]), "Invalid train or validation split")
        arrays = dict(train=_array(data["train"][:size]), validation=_array(data["validation"]))
        self.hashes = {k: train._bytes_sha(a) for k, a in arrays.items()}
        check(len(set(self.hashes.values())) == 2, "Repeated split")
        self.device, self.cuda = device, device.startswith("cuda")
        self.runtime = kernel._runtime(device)
        torch = _torch()
        if self.cuda and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(row["seed"])
            self.model = _model(row).to(device)
        check(sum(p.numel() for p in self.model.parameters()) == self.count, "Parameter count drift")
        optimizer = torch.optim.AdamW if row["optimizer"] == "adamw" else torch.optim.Adam
        self.optimizer = optimizer(self.model.parameters(), lr=row["lr"], betas=(.9, .95),
                                   weight_decay=row["wd"], fused=self.cuda, foreach=False)
        self.rng = torch.Generator().manual_seed(row["seed"] + 781)
        views = {k: torch.as_tensor(a, device=device).unfold(0, CONTEXT+1, 1) for k, a in arrays.items()}
        self.views = views["train"]
        self.probes = torch.cat([v.index_select(0, torch.as_tensor(
            np.linspace(0, len(v)-1, PROBES, dtype=np.int64), device=device)) for v in views.values()])
        self.step = 0
        self.train_s = 0.
        self.losses, self.validation, self.telemetry, self.seconds = [], [], [], []
        self.closed = False
        self.graph = None
        if _state is not None:
            self._load(_state)
        if self.cuda and not _eager and self.step < row["steps"]:
            self._capture()
        train._sync(device)
        self.setup_s = time.perf_counter()-begin
        self.elapsed_s = self.setup_s + (self.seconds[-1] if self.seconds else 0.)

    def _backward(self, ids):
        torch = _torch()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda, cache_enabled=False):
            logits = self.model(ids[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        return loss.detach(), norm, torch.isfinite(loss.detach()) & torch.isfinite(norm)

    def _capture(self):
        torch = _torch()
        self.ids = torch.zeros((self.row["batch"], CONTEXT+1), dtype=torch.long, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.optimizer.zero_grad(set_to_none=True)
                self._backward(self.ids)
        torch.cuda.current_stream().wait_stream(stream)
        self.optimizer.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self._backward(self.ids)
        # The graph overwrites these gradient buffers on every replay.
        check(all(p.grad is not None for p in self.model.parameters()), "Missing graph gradients")

    def _train_until(self, stop):
        torch = _torch()
        batch = self.row["batch"]
        starts = torch.randint(len(self.views), ((stop-self.step)*batch,), generator=self.rng)
        ids = self.views.index_select(0, starts.to(self.device)).view(-1, batch, CONTEXT+1)
        for data in ids:
            lr = _lr(self.row, self.step+1)
            self.optimizer.param_groups[0]["lr"] = lr
            if self.graph is None:
                self.optimizer.zero_grad(set_to_none=True)
                loss, norm, finite = self._backward(data)
            else:
                self.ids.copy_(data)
                self.graph.replay()
                loss, norm, finite = self.outputs
            if not bool(finite):
                raise FloatingPointError(f"Nonfinite update {self.step+1}")
            self.optimizer.step()
            self.step += 1
        self.telemetry.append(dict(step=stop, train_loss=float(loss), gradient_norm=float(norm),
                                   learning_rate=lr))

    def _score(self, windows):
        torch = _torch()
        self.model.eval()
        try:
            with torch.inference_mode():
                logits = self.model(windows[:, :-1])
                losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1),
                    windows[:, 1:].reshape(-1), reduction="none")
                return losses.view(-1, CONTEXT).sum(1, dtype=torch.float64)
        finally:
            self.model.train()

    def _probe(self):
        values = self._score(self.probes).view(2, PROBES).mean(1) / CONTEXT
        a, b = values.tolist()
        check(0 < a < math.inf and 0 < b < math.inf, "Invalid probe loss")
        self.losses.append(a)
        self.validation.append(b)

    def advance(self, pct):
        check(not self.closed and type(pct) is int and 0 < pct <= 100 and pct % 5 == 0
              and self.row["steps"] * pct > 100 * self.step, "Invalid promotion")
        try:
            return self._advance(pct)
        except BaseException:
            self.close()
            raise

    def _advance(self, pct):
        begin = time.perf_counter()
        grid = [i * self.row["steps"]//20 for i in range(pct//5 + 1)]
        for stop in grid[len(self.losses):]:
            if stop:
                tick = time.perf_counter()
                self._train_until(stop)
                self.train_s += time.perf_counter() - tick
            self._probe()
            self.seconds.append(self.elapsed_s + (time.perf_counter()-begin))
        states = self.optimizer.state
        check(len(states) == len(list(self.model.parameters())) and
              all(float(s["step"]) == self.step for s in states.values()), "Optimizer step mismatch")
        digest = kernel._digest(self._state()) if pct == 100 else None
        self.elapsed_s += time.perf_counter()-begin
        return deepcopy(dict(status="completed" if pct == 100 else "paused", row=self.row,
                             parameters=self.count, grid=grid, train=self.losses, validation=self.validation,
                             telemetry=self.telemetry, seconds=self.seconds, setup_s=self.setup_s, train_s=self.train_s,
                             elapsed_s=self.elapsed_s, updates=self.step, targets=self.step*self.row["batch"]*CONTEXT,
                             eval_targets=2*len(grid)*PROBES*CONTEXT, runtime=self.runtime,
                             state_sha256=digest, data_sha256=self.hashes))

    def test(self, testbytes):
        check(not self.closed and self.step == self.row["steps"], "Test requires completed training")
        return self.test_prefix(testbytes, 100)

    def test_prefix(self, testbytes, pct):
        """Score a previously selected deployment horizon on the original schedule."""
        check(not self.closed and type(pct) is int and 5 <= pct <= 100 and pct % 5 == 0
              and 100 * self.step == self.row["steps"] * pct, "Test horizon does not match live step")
        a = _array(testbytes)
        check(train._bytes_sha(a) not in self.hashes.values(), "Repeated test split")
        windows = _torch().as_tensor(a, device=self.device).unfold(0, CONTEXT+1, CONTEXT)
        total = math.fsum(float(self._score(chunk).sum()) for chunk in windows.split(PROBES))
        check(0 < total < math.inf, "Invalid test loss")
        return total/(len(windows)*CONTEXT)

    def _state(self):
        # There is no stochastic layer and no gradient accumulation. The CPU
        # sampler is the only randomness consumed after initialization.
        return dict(row=self.row.copy(), data=self.hashes.copy(), step=self.step,
                    model=_cpu_copy(self.model.state_dict()), optimizer=_cpu_copy(self.optimizer.state_dict()),
                    sampler=self.rng.get_state().clone(), train=list(self.losses),
                    validation=list(self.validation), telemetry=deepcopy(self.telemetry))

    def _load(self, blob):
        state = blob["state"]
        check(blob["state_sha256"] == kernel._digest(state) and state["row"] == self.row
              and state["data"] == self.hashes and self.runtime == blob["runtime"], "Changed checkpoint")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        self.rng.set_state(state["sampler"])
        self.step = state["step"]
        self.losses = list(state["train"])
        self.validation = list(state["validation"])
        self.telemetry = deepcopy(state["telemetry"])
        self.seconds = list(blob["seconds"])
        self.train_s = blob["train_s"]
        check(len(self.losses) == len(self.seconds) == len(self.validation) == len(self.telemetry)+1
              and self.step == len(self.telemetry)*self.row["steps"]//20, "Incomplete state")

    def _checkpoint(self):
        check(not self.closed and self.step > 0, "Missing live state")
        state = self._state()
        return dict(state=state, state_sha256=kernel._digest(state), runtime=self.runtime,
                    seconds=self.seconds.copy(), train_s=self.train_s)

    def save(self, path):
        """Exclusively write a full checkpoint and return its file SHA-256."""
        with Path(path).open("xb") as out:
            _torch().save(self._checkpoint(), out)
            out.flush()
            os.fsync(out.fileno())
        return file_sha(path)

    @classmethod
    def restore(cls, path, data, device="cuda"):
        blob = _torch().load(path, map_location="cpu", weights_only=True)
        return cls(blob["state"]["row"], data, device, _state=blob)

    def close(self):
        self.closed = True
        self.model = self.optimizer = self.graph = self.views = self.probes = None
        self.ids = self.outputs = None


def preflight(row, device="cuda"):
    """Compare uncaptured, promoted, restored and changed sibling runs exactly."""
    start = time.perf_counter()
    runtime = kernel._runtime(device)
    if device.startswith("cuda"):
        _torch().cuda.reset_peak_memory_stats()
    _, data = train._fixture(16, 20)
    fixture = dict(row, steps=20, dataset="synthetic", run_id="preflight",
                   train_bytes=len(data["train"]), seed=718301)
    direct = Live(fixture, data, device, _eager=True)
    expected = direct.advance(100)["state_sha256"]
    direct.close()
    parent = Live(fixture, data, device)
    parent.advance(15)
    frozen = parent._checkpoint()
    sibling = Live(dict(fixture, lr=fixture["lr"]*.5), data, device)
    sibling.advance(35)
    restored = Live(fixture, data, device, _state=frozen)
    parent.advance(60)
    changed = sibling.advance(100)
    check(changed["validation"][:len(parent.validation)] != parent.validation, "Identical sibling")
    sibling.close()
    restored.advance(80)
    check(parent.advance(100)["state_sha256"] == expected, "Captured or interleaved state drift")
    check(restored.advance(100)["state_sha256"] == expected, "Restored state drift")
    check(frozen["state_sha256"] == kernel._digest(frozen["state"]), "Sibling modified checkpoint")
    before = parent._checkpoint()["state_sha256"]
    parent.test(bytes(range(256))*4)
    check(parent._checkpoint()["state_sha256"] == before, "Test changed training state")
    parent.close()
    restored.close()
    probe = Live(dict(fixture, steps=100), data, device)
    report = probe.advance(100)
    probe.close()
    # Only the optimizer steps scale. Setup, 21 probes and one final hash are fixed.
    estimate = report["elapsed_s"] + report["train_s"] * (row["steps"]/100 - 1)
    return dict(status="passed", runtime=runtime, atol=0, rtol=0, state_sha256=expected,
                checks=["eager equality", "interleaved promotion", "exact restore", "test purity"],
                profile_validation=report["validation"][-1], profile_seconds=report["elapsed_s"],
                projected_fit_s=estimate, parameters=report["parameters"],
                peak_allocated_bytes=_torch().cuda.max_memory_allocated() if device.startswith("cuda") else None,
                elapsed_s=time.perf_counter()-start)
