"""Score two matched 60% prefixes without training or loading a language model.

Run from the repository root with a path to a JSON array of two rows. Use
13 train and validation losses at scheduled checkpoints 0, 5, ..., 60%.
Only the two-layer byte mixer with cosine scheduling has been evaluated.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts import regret_estimators as est

MODEL = Path("reports/regret-2026-12-29/predictor.json")
EXPECTED = "97c22b0a079af54870f85db1730e04ee19a4cb4c6acba40cc8be6f7075dce09d"


def forecast(rows):
    raw = MODEL.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Frozen predictor changed")
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("Expected two 60% prefixes")
    pair = []
    for r in rows:
        if not isinstance(r, dict) or set(r) != {*est._FIELDS, "train", "validation"}:
            raise ValueError("Expected only recipe fields, train and validation")
        if not all(type(r[k]) is int and r[k] > 0 for k in ("steps","batch","width","train_bytes")):
            raise ValueError("Use positive integer sizes")
        if r["batch"]*64*r["steps"] != 3_276_800 or r["steps"] % 20:
            raise ValueError("Use a 3,276,800-target schedule with 5% probes")
        if not all(type(r[k]) in (float, int) for k in ("lr", "wd")):
            raise ValueError("Use numeric learning rate and weight decay")
        row = r.copy()
        for k in ("train", "validation"):
            if (not isinstance(r[k], list) or len(r[k]) != 13
                    or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in r[k])):
                raise ValueError("Expected 13 nonnegative finite losses")
            row[k] = [round(v, 5) for v in r[k]]
        pair.append(row)
    costs = est.predict(json.loads(raw), pair)
    score = costs[est.PRIMARY]
    keep = min(range(2), key=lambda i: (-score[i], pair[i]["lr"]))
    return dict(method=est.PRIMARY, unit="estimated excess final validation nats per byte",
                keep_index=keep, drop_index=1-keep, keep_lr=pair[keep]["lr"],
                drop_lr=pair[1-keep]["lr"], cost_if_dropped=score, all_scores=costs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair", type=Path)
    print(json.dumps(forecast(json.loads(ap.parse_args().pair.read_bytes())), indent=2, allow_nan=False))
