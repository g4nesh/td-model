"""One free-form recipe per search, using the same local Qwen as the menu study.

Both arms use identical prompt lengths and the same generation cap. Charge
actual output tokens (including EOS) and GPU time independently of validity.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
import random
import time

from scripts.recipe_propose import _file_hash, _format_rows


MAX_NEW_TOKENS = 96
FALLBACK = dict(optimizer="AdamW", lr=.00055, schedule="cosine", wd=.075)


def prompt(history, context, seed):
    """Only a fixed description and four prefixes can enter the prompt."""
    if not isinstance(context, str) or not context.strip() or "<|" in context:
        raise ValueError("Invalid static task context")
    if type(seed) is not int or len(history) != 4 or any("rank" in row for row in history):
        raise ValueError("Require integer seed and exactly four probes with optional forecasts")
    rows = [line.removesuffix(" rank=00") for line in _format_rows(history, True)]
    random.Random(seed).shuffle(rows)
    return "\n".join([
        context,
        "Design one complete training recipe to minimize final validation loss in nats per byte.",
        "You can see only the first 20% of four previous trials. Their training and validation "
        "losses are shown at 0%, 5%, 10%, 15%, 20%. Lower is better. Early leads can reverse.",
        "Columns: optimizer (A Adam, W AdamW), peak learning rate, schedule (C cosine, F flat), "
        "weight decay. Prediction is an optional estimate of final validation loss from a model "
        "trained on past runs. It may be inaccurate. 99.9999 means no prediction.",
        *rows,
        "You can choose new values or reuse settings. Return exactly one JSON object with four "
        "keys, no markdown or explanation. The inclusive bounds are:",
        '"optimizer" must be "Adam" or "AdamW".',
        '"lr" must be a number from 0.0002 to 0.0022.',
        '"schedule" must be "flat" or "cosine".',
        '"wd" must be a number from 0 to 0.0001 for Adam or 0 to 0.2 for AdamW.',
    ])


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def parse(text):
    """Allow only an exact data object. Never execute or repair generated text."""
    row = json.loads(text, object_pairs_hook=_unique, parse_float=Decimal, parse_int=Decimal)
    if not isinstance(row, dict) or row.keys() != FALLBACK.keys():
        raise ValueError("Expected exactly four recipe keys")
    if row["optimizer"] not in ("Adam", "AdamW") or row["schedule"] not in ("cosine", "flat"):
        raise ValueError("Unsupported optimizer or schedule")
    wd_max = "0.0001" if row["optimizer"] == "Adam" else "0.2"
    for key, low, high in (("lr", "0.0002", "0.0022"), ("wd", "0", wd_max)):
        value = row[key]
        if not isinstance(value, Decimal) or not Decimal(low) <= value <= Decimal(high):
            raise ValueError(f"Invalid or out-of-range {key}")
        row[key] = float(value)
        if value and row[key] == 0:
            raise ValueError(f"Underflow in {key}")
    return row


def _completion(proposer, encoded):
    import torch

    if len(encoded) + MAX_NEW_TOKENS > proposer.model.config.max_position_embeddings:
        raise ValueError("Insufficient context for the generation budget")
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.inference_mode():
        ids = torch.tensor([encoded], device="cuda:0")
        result = proposer.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True,
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
            num_return_sequences=1, return_dict_in_generate=False,
            pad_token_id=proposer.tok.pad_token_id,
        )
    stop.record()
    stop.synchronize()
    output = result[0, len(encoded):].tolist()
    if not 1 <= len(output) <= MAX_NEW_TOKENS:
        raise RuntimeError("Unexpected generated token count")
    eos = proposer.model.generation_config.eos_token_id
    ends = eos if isinstance(eos, (tuple, list)) else [eos]
    body = output[:-1] if output[-1] in ends else output
    response = proposer.tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return response, output, start.elapsed_time(stop)/1000.


def generate(proposer, history, context, seed):
    """One greedy attempt with no thinking or retries. Seed controls probe order."""
    start = time.perf_counter()
    request = prompt(history, context, seed)
    encoded = proposer._encode(request)
    bare = [{k: v for k, v in row.items() if k != "forecast"} for row in history]
    if len(encoded) != len(proposer._encode(prompt(bare, context, seed))):
        raise ValueError("Prompt token lengths do not match")
    response, output, gpu_s = _completion(proposer, encoded)
    error = None
    try:
        choice = parse(response)
    except (ValueError, InvalidOperation) as exc:
        choice, error = FALLBACK.copy(), str(exc)
    return dict(
        choice=choice, fallback=error is not None, error=error, seed=seed,
        prompt=request, response=response, identity=proposer.identity,
        source_sha256=_file_hash(__file__),
        token_sha256=hashlib.sha256(json.dumps(encoded).encode()).hexdigest(),
        input_tokens=len(encoded), output_tokens=len(output), output_ids=output,
        max_new_tokens=MAX_NEW_TOKENS, gpu_s=gpu_s, elapsed_s=time.perf_counter()-start,
    )
