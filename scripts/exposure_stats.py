"""Paired book-level analysis of the sealed within-book data reuse experiment.

Run only on completed, audited decisions. Each policy is charged separately
in replay, even when several policies select the same deployment. Summing
their charges would double-count shared physical work.
"""
from __future__ import annotations

from itertools import product
from math import isclose, isfinite
from statistics import fmean, median

import numpy as np


PRIMARY = "reversal_split"
CONTROLS = ("all", "grid", "qwen", "high_recipe", "extremes")
LEVELS = (60_000, 180_000, 540_000)  # Heavy, intermediate, light reuse
SEEDS = (0, 1)
N_BOOKS = 6
CAP, RESERVE = 600, 75
FULL = 6400 * 512
PRICE = 4.39 / 7200
DRAW_SEED, DRAWS = 281201, 20_000

COUNTS = ("targets", "all_train_targets", "eval_targets", "deploy_eval_targets",
          "test_targets", "calls", "input_tokens", "output_tokens", "proposed",
          "started", "completed", "rounds", "first_kept", "found_best")
IDENTIFIERS = ("cap", "train_bytes", "seed_index", "search_seed", "deploy_seed", "index")
SECONDS = ("worker_s", "extra_io_s", "lm_s", "numeric_s")
COSTS = (*SECONDS, "search_s", "deploy_s", "total_s", "search_usd", "usd")
FIELDS = ("test", "validation", "regret", "first_regret", "deploy_validation",
          *COUNTS, *COSTS)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _parse(raw):
    """Accept measure() records or their CSV round trip. Check the replay ledger."""
    row = {}
    try:
        for key in ("dataset", "book", "policy"):
            row[key] = raw[key]
            _require(isinstance(row[key], str) and row[key].strip(), f"Invalid {key}")
        for key in (*IDENTIFIERS, "lr", *FIELDS):
            value = float(raw[key])
            _require(isfinite(value) and value >= 0 and not isinstance(raw[key], bool),
                     f"Invalid {key}")
            if key in COUNTS or key in IDENTIFIERS:
                _require(value.is_integer(), f"Non-integral {key}")
                value = int(value)
            row[key] = value
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid decision record ({exc})") from exc

    _require(row["cap"] == CAP and 0 < row["search_s"] <= CAP and
             0 < row["deploy_s"] <= RESERVE, "Time budget mismatch")
    _require(0 < row["targets"] <= 12 * FULL and
             row["all_train_targets"] == row["targets"] + FULL and
             0 < row["completed"] <= row["started"] <= row["proposed"] and
             row["completed"] * FULL <= row["targets"] <= row["started"] * FULL,
             "Training budget mismatch")
    _require(isclose(sum(row[k] for k in SECONDS), row["search_s"]) and
             isclose(row["search_s"] + row["deploy_s"], row["total_s"]) and
             isclose(row["search_usd"], row["search_s"] * PRICE) and
             isclose(row["usd"], row["total_s"] * PRICE), "Cost mismatch")
    _require((row["policy"] == "grid") == (row["calls"] == 0) and
             all((row[k] > 0) == (row["calls"] > 0)
                 for k in ("input_tokens", "output_tokens", "lm_s")), "LLM cost mismatch")
    _require(row["search_seed"] != row["deploy_seed"] and row["test_targets"] > 0
             and row["lr"] > 0, "Invalid deployment")
    return row


def _index(rows, expected_policies):
    cells, contexts, deployments, test_sizes = {}, {}, {}, {}
    for raw in rows:
        r = _parse(raw)
        book, p = r["book"], r["policy"]
        cell = (book, r["train_bytes"], r["seed_index"])
        panel = cells.setdefault(cell, {})
        _require(p not in panel, f"Duplicate decision {cell} {p}")
        panel[p] = r
        context = (r["dataset"], r["search_seed"], r["deploy_seed"])
        _require(contexts.setdefault(cell, context) == context, "Unmatched context or seeds")
        _require(test_sizes.setdefault(book, r["test_targets"]) == r["test_targets"],
                 "Test size changed within book")
        outcome = tuple(r[k] for k in ("lr", "validation", "test", "deploy_validation",
                                      "deploy_s", "deploy_eval_targets"))
        _require(deployments.setdefault((cell, r["index"]), outcome) == outcome,
                 "Inconsistent outcome for shared choice")
    books = sorted({c[0] for c in cells})
    _require(len(books) == N_BOOKS and set(cells) == set(product(books, LEVELS, SEEDS)),
             "Incomplete or unexpected book, exposure or seed")
    _require(len({c[0] for c in contexts.values()}) == len(contexts), "Reused dataset ID")
    policies = set(expected_policies if expected_policies is not None else next(iter(cells.values())))
    _require({PRIMARY, *CONTROLS} <= policies and all(set(panel) == policies
             for panel in cells.values()), "Incomplete policy panel")
    used = set()
    for book, s in product(books, SEEDS):
        pairs = {contexts[book, level, s][1:] for level in LEVELS}
        _require(len(pairs) == 1, "Unmatched seed pair across exposure levels")
        pair = pairs.pop()
        _require(used.isdisjoint(pair), "Repeated seed between book replicates")
        used.update(pair)
    return cells, books, sorted(policies)


def _paired(differences, draws):
    """All signs are policy minus reference, so decreases favor the policy."""
    values = list(differences.values())
    samples = np.asarray(values)[draws].mean(axis=1)
    loo = [fmean(values[:i] + values[i+1:]) for i in range(len(values))]
    return dict(delta=fmean(values), median=median(values), by_book=differences,
                wins=sum(d < 0 for d in values), ties=values.count(0),
                losses=sum(d > 0 for d in values), worst=max(values),
                worst_book=max(differences, key=differences.get),
                loo_range=[min(loo), max(loo)],
                bootstrap95=np.quantile(samples, [.025, .975]).tolist())


def _panel(cells, books, levels, policies, draws):
    # Cross all seeds and included levels within each book before resampling.
    result = {}
    for p in policies:
        entries = {b: [cells[b, level, s][p] for level, s in product(levels, SEEDS)]
                   for b in books}
        rows = [r for group in entries.values() for r in group]
        by_book = {b: {k: fmean(r[k] for r in group) for k in FIELDS}
                   for b, group in entries.items()}
        result[p] = dict(by_book=by_book, contexts=len(rows),
                         full_budget_count=sum(r["targets"] == 12 * FULL for r in rows),
                         average={k: fmean(by_book[b][k] for b in books) for k in FIELDS},
                         totals={k: sum(r[k] for r in rows) for k in (*COUNTS, *COSTS)},
                         paired={})
    for p, record in result.items():
        for control in (*CONTROLS, PRIMARY):
            reference = result[control]
            diff = {b: record["by_book"][b]["test"] - reference["by_book"][b]["test"]
                    for b in books}
            record["paired"][control] = dict(
                **_paired(diff, draws), delta_usd=record["average"]["usd"] - reference["average"]["usd"])
    return result


def summarize(rows, *, expected_policies=None):
    """Return JSON-ready summaries. Pass the frozen policy list to audit omissions."""
    cells, books, policies = _index(rows, expected_policies)
    draws = np.random.default_rng(DRAW_SEED).integers(len(books), size=(DRAWS, len(books)))
    panels = {str(level): _panel(cells, books, [level], policies, draws) for level in LEVELS}
    panels["pooled"] = _panel(cells, books, LEVELS, policies, draws)
    heavy, light = (panels[str(level)][PRIMARY]["paired"] for level in (LEVELS[0], LEVELS[-1]))
    interaction = {c: _paired({b: heavy[c]["by_book"][b] - light[c]["by_book"][b]
                               for b in books}, draws) for c in CONTROLS}
    design = dict(books=books, contexts=len(cells), train_bytes=list(LEVELS),
                  seed_indices=list(SEEDS), policies=policies, primary=PRIMARY, controls=list(CONTROLS),
                  cap=CAP, reserve=RESERVE, max_search_targets=12 * FULL, deploy_targets=FULL,
                  replay_usd_per_s=PRICE, bootstrap_seed=DRAW_SEED, bootstrap_draws=DRAWS,
                  unit="book", weighting="Equal books after averaging seeds and included reuse levels",
                  delta="Test loss in nats per byte, policy minus control. Exact zero is a tie.",
                  interaction="Primary minus control at 60000 bytes minus the same contrast at 540000",
                  uncertainty="Descriptive paired percentile intervals on six books, no multiplicity adjustment")
    return dict(design=design, panels=panels, interaction=interaction)
