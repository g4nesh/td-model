"""Exploratory routing replay on sealed recipes. Does not re-run the agent."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open() as f:
        return {(r["task"], r["arm"]): r for r in csv.DictReader(f)
                if r["experiment"] == "revise"}


def replay():
    scores = read("stability.csv")
    prices = read("extra_paired.csv")
    tasks = [t for t, a in scores if a == "keep"]
    assert len(tasks) == 24 and scores.keys() == prices.keys()
    rows = []
    for when in ("never", "always", "high", "low", "high_else_qwen", "low_else_qwen"):
        arms = ["keep"] if when == "never" else ["qwen", "trace", "projected", "static", "shuffled", "numerical"]
        for arm in arms:
            pairs = defaultdict(list)
            tokens, usd, fits = [], [], []
            for t in tasks:
                ref = scores[t, "keep"]
                trigger, _, alternative = when.partition("_else_")
                use = arm if trigger in ("always", ref["reuse"]) else (alternative or "keep")
                result, price = scores[t, use], prices[t, use]
                assert result["fit"] == price["fit"]
                pairs[ref["book"]].append((float(result["loss"]), float(ref["loss"])))
                tokens.append(int(price["tokens"]))
                usd.append(float(price["usd"]))
                fits.append(float(price["full_fits"]))
            assert len(pairs) == 12 and all(len(v) == 2 for v in pairs.values())
            values = np.asarray(list(pairs.values())).mean(axis=1)
            changes = values[:, 0] - values[:, 1]
            ids = np.random.default_rng(20270101).integers(12, size=(20000, 12))
            lo, hi = np.quantile(changes[ids].mean(axis=1), [.025, .975])
            rows.append(dict(when=when, revision=arm, mean_test=values[:, 0].mean(),
                             delta_vs_keep=changes.mean(), lo=lo, hi=hi,
                             wins=int(sum(changes < 0)), losses=int(sum(changes > 0)),
                             fits=mean(fits), tokens=mean(tokens), usd=mean(usd)))
    return rows


if __name__ == "__main__":
    import sys
    rows = replay()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
