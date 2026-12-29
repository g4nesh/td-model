"""Audit two compact CSV ledgers without loading training data or model weights.

Each book contributes one paired observation per comparison. Average its
repeats, panels and (within each tier's "all" row) training sizes together.
The descriptive percentile bootstrap resamples whole books with replacement.
Do not pool the two tiers, which change both the training and search menus.

gate1_regret is the best surviving loss minus the best of four. gate2_regret
is the realized cost of dropping one survivor, i.e. the loss of the retained
candidate minus the better of two. Their sum is panel_regret. All three refer
to final validation. The "test" column scores a separate fresh training run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts import regret_policy as policy, scale_report as report
from tdmodel.horizon_metrics import check
from tdmodel.trajectory_collect import file_sha

OUT = Path("reports/regret-2026-12-29")
SEED, DRAWS = 122931, 20_000
SCREEN = (*policy.base.SCREEN, *policy.est.METHODS, *policy.EXTRA)
PREDICTED = (*policy.est.METHODS, "cost_guard", "cost_vote", "reuse_cost", "qwen_cost")
GATE_FIELDS = ("key", "tier", "dataset", "train_bytes", "seed", "group", "policy",
               "lo", "hi", "keep", "drop_low", "drop_high", "loss_low", "loss_high", "panel_best")
MATCH = ("tier", "dataset", "train_bytes", "seed")
COUNTS = ("pair_hits", "keep_hits", "pair_correct")
REGRETS = ("gate1_regret", "gate2_regret", "panel_regret")
DECISION_MEANS = ("test", "usd", "tokens", *(k for k in report.NUM if k not in
                  ("test", "usd", "tokens", "over_search", "over_deploy")))


def read_gates(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames or ()) == GATE_FIELDS, "Unexpected gate columns")
        for row in reader:
            check(None not in row and None not in row.values(), "Malformed gate row")
            for name in ("train_bytes", "seed", "group", "lo", "hi", "keep"):
                row[name] = int(row[name])
            for name in ("drop_low", "drop_high", "loss_low", "loss_high", "panel_best"):
                row[name] = float(row[name]) if row[name] else None
            yield row


def gate_metrics(g):
    """Track first-stage recall separately from accuracy among the two survivors."""
    a, b, best = g["loss_low"], g["loss_high"], g["panel_best"]
    check(all(v is not None and math.isfinite(v) and v > 0 for v in (a, b, best))
          and best <= min(a, b), "Invalid final validation losses")
    check(g["keep"] in (g["lo"], g["hi"]), "Kept candidate outside pair")
    kept = a if g["keep"] == g["lo"] else b
    pair = min(a, b)
    # Dropping the low rate leaves the high rate, and vice versa.
    x, y = g["drop_low"], g["drop_high"]
    mae = None
    if g["policy"] in PREDICTED:
        check(all(v is not None and math.isfinite(v) and v >= 0 for v in (x, y)),
              "Missing or invalid elimination cost")
        mae = (abs(x - (b - pair)) + abs(y - (a - pair))) / 2
        if g["policy"] not in ("cost_guard", "cost_vote"):
            check(g["keep"] == (g["lo"] if x >= y else g["hi"]), "Reversed elimination cost")
    else:
        check(x is None and y is None, "Unexpected elimination cost")
    return dict(pair_hits=int(pair == best), keep_hits=int(kept == best),
                pair_correct=int(kept == pair), gate1_regret=pair-best,
                gate2_regret=kept-pair, panel_regret=kept-best, drop_mae=mae)


def _check_decision(d, c):
    check(all(d[k] == c[k] for k in (*MATCH, "deploy_seed", "parameters"))
          and d["seed"] != d["deploy_seed"] and 0 <= d["choice"] < len(c["configs"])
          and all(d[k] == v for k, v in c["configs"][d["choice"]].items()), "Changed recipe")
    check(all(math.isfinite(d[k]) and d[k] >= 0 for k in (*report.NUM, "calls"))
          and d["test"] > 0 and d["validation"] > 0 and d["training_s"] > 0
          and d["deploy_s"] >= d["test_s"] > 0, "Invalid measurement")
    check(d["targets"] == d["updates"]*64*d["batch"] == 6*policy.FULL
          and d["calls"] == d["output_tokens"]
          and d["tokens"] == d["input_tokens"] + d["output_tokens"]
          and d["over_search"] == int(d["search_s"] > c["cap"])
          and d["over_deploy"] == int(d["deploy_s"] > c["reserve"]), "Budget mismatch")
    check(abs(d["training_s"] + d["model_s"] + d["numeric_s"] - d["search_s"]) < 1e-8
          and abs(d["search_s"] + d["deploy_s"] - d["total_s"]) < 1e-8
          and abs(report.COST*d["total_s"] - d["usd"]) < 1e-10, "Charge mismatch")


def _index(rows, fields, expected):
    result = {tuple(r[k] for k in fields): r for r in rows}
    check(len(result) == len(rows) and result.keys() == set(expected),
          f"Missing, extra or duplicate {fields} records")
    return result


def validate(decisions, gates, items):
    """Reconcile logged finalists with panel truth, deployment choices and costs."""
    ds = _index(decisions, ("key", "policy"),
                ((k, p) for k in items for p in policy.METHODS))
    gs = _index(gates, ("key", "policy", "group"),
                ((k, p, j) for k in items for p in SCREEN for j in range(3)))
    for key, c in items.items():
        finals, deployments = {}, {}
        best = [gs[key, "blend50", j]["panel_best"] for j in range(3)]
        for name in SCREEN:
            kept = []
            for j in range(3):
                g = gs[key, name, j]
                lo, hi = g["lo"], g["hi"]
                check(all(g[k] == c[k] for k in MATCH) and 4*j <= lo < hi < 4*j+4
                      and g["panel_best"] == best[j], "Unmatched panel")
                gate_metrics(g)
                if name == "reuse_cost":
                    start = 4*j + int(policy.FULL < 32*c["train_bytes"])
                    check((lo, hi) == (start, start+1), "Reuse pair changed")
                elif name not in policy.base.SCREEN or name in ("qwen_both", "blend_both"):
                    ref = "qwen" if name in ("qwen_both", "qwen_cost") else "blend50"
                    other = gs[key, ref, j]
                    check((lo, hi) == (other["lo"], other["hi"]), "First gate changed")
                for i, y in ((lo, g["loss_low"]), (hi, g["loss_high"])):
                    check(finals.setdefault(i, y) == y, "Inconsistent finalist loss")
                kept.append(g["keep"])
            d = ds[key, name]
            check(d["choice"] == min(kept, key=lambda i: (finals[i], i))
                  and (d["started"], d["completed"]) == (12, 3), "Wrong screened decision")
        for name in policy.METHODS:
            d = ds[key, name]
            _check_decision(d, c)
            i, y = d["choice"], d["validation"]
            check(finals.setdefault(i, y) == y and y >= best[i//4]
                  and d["regret"] == y - min(best) and d["hit"] == int(y == min(best)),
                  "Selected validation or oracle mismatch")
            deployment = (d["test"], d["deploy_s"], d["test_s"])
            check(deployments.setdefault(i, deployment) == deployment, "Shared deployment changed")


def _paired(first, second, samples):
    check(first.keys() == second.keys(), "Unmatched books")
    delta = {book: first[book] - second[book] for book in sorted(first)}
    values = np.array(list(delta.values()))
    draws = values[samples].mean(axis=1)
    return dict(delta=fmean(values), by_book=delta, wins=int((values < 0).sum()),
                ties=int((values == 0).sum()), losses=int((values > 0).sum()),
                descriptive95=np.quantile(draws, [.025, .975]).tolist())


def _summarize(rows, panels, tier, size, name):
    """Return policy means and the per-work means used in paired contrasts."""
    books = sorted({d["dataset"] for d in rows})
    means = {}
    entry = dict(tier=tier, train_bytes=size, policy=name, n=len(rows), books=len(books))

    def include(observations, fields):
        by_book = {b: [r for r in observations if r["dataset"] == b] for b in books}
        for k in fields:
            means[k] = {b: fmean(r[k] for r in rs) for b, rs in by_book.items()}
            entry[k] = fmean(means[k].values())

    include(rows, DECISION_MEANS)
    for k in ("over_search", "over_deploy"):
        entry[k] = sum(r[k] for r in rows)
    entry["panels"] = len(panels)
    for k in COUNTS:
        entry[k] = sum(g[k] for g in panels) if panels else None
    entry.update(dict.fromkeys((*REGRETS, "drop_mae")))
    if panels:
        include(panels, REGRETS)
        if name in PREDICTED:
            include(panels, ("drop_mae",))
    return entry, means


def _stratify(records):
    groups = defaultdict(list)
    for row in records:
        for size in ("all", str(row["train_bytes"])):
            groups[row["tier"], size, row["policy"]].append(row)
    return groups


def analyze(decisions, gates, items):
    validate(decisions, gates, items)
    dsets = _stratify(decisions)
    gsets = _stratify({**g, **gate_metrics(g)} for g in gates)
    books = sorted({r["dataset"] for r in decisions})
    samples = np.random.default_rng(SEED).integers(len(books), size=(DRAWS, len(books)))
    info = dict(primary=policy.PRIMARY, unit="book", draws=DRAWS, seed=SEED, tiers={},
                direction="Primary minus comparator. Negative favors the primary.",
                scope="Descriptive paired 95% percentile intervals. No multiplicity adjustment.")
    output = []
    for tier, size in sorted({(t, s) for t, s, _ in dsets}):
        results = {}
        for name in policy.METHODS:
            rows = dsets[tier, size, name]
            check(sorted({r["dataset"] for r in rows}) == books, "Unbalanced book panel")
            entry, results[name] = _summarize(rows, gsets[tier, size, name], tier, size, name)
            output.append(entry)
        comparisons = {}
        info["tiers"].setdefault(tier, {})[size] = comparisons
        primary = results[policy.PRIMARY]
        for name, ref in results.items():
            if name == policy.PRIMARY:
                continue
            comparisons[name] = {
                k: _paired(primary[k], ref[k], samples)
                for k in ("test", "usd", "tokens", "regret", "gate2_regret", "panel_regret")
                if k in ref
            }
    return output, info


def run(directory, items, write=False):
    paths = [directory/"decisions.csv", directory/"gates.csv"]
    rows, info = analyze(report.parse(paths[0]), list(read_gates(paths[1])), items)
    info["sha256"] = {p.name: file_sha(p) for p in paths}
    files = {"methods.csv": report.ledger(rows),
             "contrasts.json": json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n"}
    for name, data in files.items():
        path = directory/name
        if write and not path.exists():
            with path.open("x") as f:
                f.write(data)
        check(path.read_text() == data, f"Analysis drift: {path}")
    print(f"Verified {len(rows)} method rows and paired comparisons across {len(items)} contexts")


if __name__ == "__main__":
    from scripts.regret_queue import ITEMS

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Create missing summary files")
    mode.add_argument("--verify", action="store_true", help="Check existing files (default)")
    run(OUT, ITEMS, parser.parse_args().write)
