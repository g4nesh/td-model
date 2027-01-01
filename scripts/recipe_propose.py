"""Offline Qwen recipe proposals from paid 20% probes and optional forecasts.

Limit CUDA_VISIBLE_DEVICES to the assigned GPU. Run a synthetic warmup with
python -m scripts.recipe_propose MODEL_PATH. The model directory must contain
the safetensors and tokenizer from one of the two project weight receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import string
import time


ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ("agent-2026-12-28", "gap-match-2026-12-27")
LETTERS = string.ascii_uppercase + "abcdef"
FIELDS = {"id", "lr", "wd", "optimizer", "schedule"}
ADVICE = {"forecast", "rank"}


def _file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_model(folder):
    """Identify the actual model by content, never by a directory name."""
    folder = Path(folder)
    config = _file_hash(folder / "config.json")
    for study in RECEIPTS:
        receipt = ROOT / "reports" / study / "weights.json"
        if not receipt.is_file():
            continue
        spec = json.loads(receipt.read_bytes())
        hashes = spec["sha256"]
        if hashes["config.json"] != config:
            continue
        # Prevent chat-template overrides and extra tokenizer/adaptor files.
        extras = {p.name for p in folder.iterdir() if not p.name.startswith(".")}
        extras -= set(hashes) | {"repo.json", "weights.json", "README.md"}
        if extras:
            raise ValueError(f"Unexpected model files: {sorted(extras)}")
        for name, expected in hashes.items():
            if name != "LICENSE" and _file_hash(folder / name) != expected:
                raise ValueError(f"Unverified model file: {name}")
        return dict(model=spec["model"], revision=spec["revision"],
                    weights_sha256=_file_hash(receipt), source_sha256=_file_hash(__file__))
    raise ValueError("Model configuration does not match the pinned Qwen3 receipts")


def orders(n, seed, rotations=4):
    """Pair each order with its mirror, or use all positions on request."""
    if not 2 <= n <= len(LETTERS) or type(seed) is not int:
        raise ValueError("Supply 2 to 32 candidates and an integer seed")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    if rotations is None or rotations == n or n < 4:
        return [order[i:] + order[:i] for i in range(n)]
    if rotations not in (2, 4):
        raise ValueError("Use two or four rotations, or None for all positions")
    half = order[n//2:] + order[:n//2]
    return [order, order[::-1], half, half[::-1]][:rotations]


def _number(x, limit=100):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x < limit:
        raise ValueError("Expected a finite nonnegative recipe or loss value")
    return float(x)


def _format_rows(rows, probes):
    required = FIELDS | ({"train", "validation"} if probes else set())
    if any(not isinstance(row, dict) or not required <= row.keys() <= required | ADVICE
           for row in rows):
        raise ValueError("Unexpected proposal fields or missing input")
    if any(not isinstance(row["id"], str) or not row["id"] for row in rows):
        raise ValueError("Expected nonempty recipe identifiers")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate recipe identifier")
    for field in ADVICE:
        if any(field in row for row in rows) and not all(field in row for row in rows):
            raise ValueError("Advice must cover the entire section")
    if rows and "rank" in rows[0]:
        ranks = [row["rank"] for row in rows]
        if any(type(r) is not int for r in ranks) or sorted(ranks) != list(range(1, len(rows)+1)):
            raise ValueError("Ranks must be a permutation beginning at 1")
    result, settings = [], set()
    for row in rows:
        opt = {"adam": "A", "adamw": "W"}.get(str(row["optimizer"]).lower())
        sched = {"cosine": "C", "flat": "F"}.get(row["schedule"])
        lr, wd = _number(row["lr"], 10), _number(row["wd"], 10)
        if not opt or not sched or round(lr, 8) == 0:
            raise ValueError("Unsupported recipe")
        line = f"{opt} {lr:.8f} {sched} {wd:.8f}"
        if line in settings:
            raise ValueError("Identical displayed settings")
        settings.add(line)
        if probes:
            for key in ("train", "validation"):
                values = row[key]
                if not isinstance(values, (list, tuple)) or len(values) != 5:
                    raise ValueError("Only five observations through 20% are permitted")
                line += " " + key + "=" + ",".join(f"{_number(v):07.4f}" for v in values)
        # Qwen3 tokenizes individual digits. Equal-width missing values keep the
        # prompt template and input-token charge fixed across advice conditions.
        forecast = "99.9999"
        if "forecast" in row:
            forecast = f"{_number(row['forecast']):07.4f}"
            if forecast >= "99.9999" or len(forecast) != 7:
                raise ValueError("Forecast out of range or equal to missing sentinel")
        result.append(f"{line} prediction={forecast} rank={row.get('rank', 0):02d}")
    return result


def queries(menu, history, context, seed, rotations=4):
    """The caller supplies only static task context, never outcome text."""
    if not isinstance(context, str) or not context.strip() or "<|" in context:
        raise ValueError("Invalid task context")
    options = _format_rows(menu, False)
    probes = _format_rows(history, True)
    intro = [
        context,
        "Propose one recipe to minimize final validation loss in nats per byte. Lower is better.",
        "Columns: optimizer (A Adam, W AdamW), peak learning rate, schedule (C cosine, F flat), weight decay.",
        "Probe losses are at 0%, 5%, 10%, 15%, 20%. Early leads can reverse with overfitting.",
        "Optional advice from a model trained on past runs may be inaccurate. Prediction is estimated "
        "final validation loss (99.9999 means missing). Rank is predicted order within that section "
        "(01 best, 00 missing).",
        "Earlier probes:", *probes, "Available recipes:",
    ]
    answer = "Reply with only the case-sensitive letter of the best available recipe."
    return [dict(ids=[menu[i]["id"] for i in order],
                 prompt="\n".join([*intro, *(f"{c}: {options[i]}" for c, i in zip(LETTERS, order)), answer]))
            for order in orders(len(menu), seed, rotations)]


def aggregate(draws):
    """Undo the permutations before averaging conditional letter probabilities."""
    scores = dict.fromkeys(draws[0]["ids"], 0.)
    for draw in draws:
        ids, probs = draw["ids"], draw["probabilities"]
        if (set(ids) != scores.keys() or len(ids) != len(scores) or len(probs) != len(ids)
                or not all(0 <= p <= 1 for p in probs) or abs(sum(probs)-1) > 1e-5):
            raise ValueError("Invalid choice probabilities or menu drift")
        for key, p in zip(ids, probs, strict=True):
            scores[key] += p/len(draws)
    # An exact tie goes to the first tied candidate in the first seeded order.
    return max(scores, key=scores.get), scores


class Proposer:
    """One BF16 Qwen3 on the first visible GPU. One output logit vector per prompt."""

    def __init__(self, model_path, rotations=4, batch_size=4):
        import torch
        import transformers

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16-capable CUDA device is required")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid batch size")
        self.rotations, self.batch_size = rotations, batch_size
        start = time.perf_counter()
        path = Path(model_path)
        self.identity = dict(**verify_model(path), torch=str(torch.__version__),
                             transformers=transformers.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(0), batch_size=batch_size,
                             rotations=rotations, thinking=False)
        loaded = time.perf_counter()
        offline = dict(local_files_only=True, trust_remote_code=False)
        self.tok = transformers.AutoTokenizer.from_pretrained(path, **offline)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            path, **offline, dtype=torch.bfloat16, use_safetensors=True,
            device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
        letters = [self.tok.encode(c, add_special_tokens=False) for c in LETTERS]
        if any(len(a) != 1 for a in letters) or len({a[0] for a in letters}) != len(letters):
            raise ValueError("Invalid Qwen letter token mapping")
        self.letters = [a[0] for a in letters]
        torch.cuda.synchronize()
        ready = time.perf_counter()
        warmup = self._infer([dict(ids=["demo1", "demo2"], prompt="Reply with one letter: A or B.")])
        self.startup = dict(identity=self.identity, verify_s=loaded-start, load_s=ready-loaded,
                            parameters=sum(p.numel() for p in self.model.parameters()),
                            peak_bytes=torch.cuda.max_memory_allocated(), warmup=warmup)

    def _encode(self, prompt):
        formatted = self.tok.apply_chat_template([dict(role="user", content=prompt)],
            tokenize=False, enable_thinking=False, add_generation_prompt=True)
        return self.tok.encode(formatted, add_special_tokens=False)

    def _infer(self, requests, reference=None):
        import torch

        start = time.perf_counter()
        n = len(requests[0]["ids"])
        encoded = [self._encode(r["prompt"]) for r in requests]
        length = len(encoded[0])
        if (any(len(row) != length for row in encoded)
                or (reference is not None and len(self._encode(reference)) != length)):
            raise ValueError("Prompt token lengths do not match")
        if length > self.model.config.max_position_embeddings:
            raise ValueError("Prompt exceeds the available context")
        probs, mass = [], []
        gpu_start, gpu_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        gpu_start.record()
        with torch.inference_mode():
            for i in range(0, len(encoded), self.batch_size):
                ids = torch.tensor(encoded[i:i+self.batch_size], device="cuda:0")
                logits = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                allowed = logits[:, self.letters[:n]]
                probs.append(allowed.softmax(-1))
                mass.append((allowed.logsumexp(-1) - logits.logsumexp(-1)).exp())
        gpu_end.record()
        gpu_end.synchronize()
        gpu_s = gpu_start.elapsed_time(gpu_end)/1000.
        draws = []
        for request, row, p, m in zip(requests, encoded, torch.cat(probs).tolist(),
                                      torch.cat(mass).tolist(), strict=True):
            if not math.isfinite(m) or not 0 <= m <= 1.0001:
                raise ValueError("Invalid letter mass")
            pos = p.index(max(p))
            draws.append(dict(**request, probabilities=p, allowed_mass=m, answer=LETTERS[pos],
                              input_tokens=length, output_tokens=1,
                              token_sha256=hashlib.sha256(json.dumps(row).encode()).hexdigest()))
        choice, scores = aggregate(draws)
        return dict(identity=self.identity, choice=choice, scores=scores, draws=draws,
                    input_tokens=length*len(draws), output_tokens=len(draws), gpu_s=gpu_s,
                    elapsed_s=time.perf_counter()-start)

    def choose(self, menu, history, context, seed):
        """Estimate a choice over unseen recipes. No endpoint measurements enter."""
        start = time.perf_counter()
        prompts = queries(menu, history, context, seed, self.rotations)
        bare = [[{k: v for k, v in r.items() if k not in ADVICE} for r in rows]
                for rows in (menu, history)]
        reference = queries(*bare, context, seed, self.rotations)[0]["prompt"]
        result = self._infer(prompts, reference)
        return dict(result, seed=seed, elapsed_s=time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    args = parser.parse_args()
    print(json.dumps(Proposer(args.model_path).startup, allow_nan=False))
