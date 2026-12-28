"""Frozen four-rate selectors for the research agent search.

Prepare the history once with `python -m scripts.agent_select > history.json`.
At inference pass the decoded JSON to build(). Neither prediction nor fusion
opens a file. Candidate indices always refer to increasing learning rate.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from scripts import shortlist
from scripts.gap_gate import combine
from tdmodel import gap_forecast, portfolio_trajectory, rate_portfolio, reversal

FROZEN = Path(__file__).resolve().parents[1] / "reports/reversal-2026-12-27/fitted.json"
FROZEN_SHA = "17d3af722c91d91ddfba5c0826ef4b6a96a6b2840d577c1016b70aa61962a65c"
INDICES = (0, 1, 2, 3)
RETRIEVAL = ("rp_local", "rp_local_hedge", "rp_paired", "rp_vote", "rp_local_curves")
ENDPOINTS = ("early", "gap_ratio", "reversal_split", "traj_progress", "traj_blend")


def fit():
    """Use exactly the historical fits behind the shortlist and reversal reports."""
    raw = FROZEN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA:
        raise ValueError("Historical gap/reversal fit changed")
    return dict(**shortlist.fit(), previous=json.loads(raw), previous_sha256=FROZEN_SHA)


def _recipes(rows):
    if len(rows) != 4 or any(not isinstance(r, dict) or not set(shortlist.RECIPE_KEYS) <= r.keys()
                             or {"validation", "train", "test"} & r.keys() for r in rows):
        raise ValueError("Supply four training plans without losses")
    for key in ("dataset", "architecture", "width", "seed", "wd"):
        if any(r.get(key) != rows[0].get(key) for r in rows):
            raise ValueError(f"Unmatched {key}")
    if any(a["lr"] >= b["lr"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Supply four distinct rates in ascending order")
    return {i: {k: row[k] for k in shortlist.RECIPE_KEYS} for i, row in enumerate(rows)}


def _prefix_panel(prefixes):
    rows = []
    for p in prefixes:
        if "row" in p:
            row = p["row"]
            grid = [row["steps"] * j // 20 for j in range(5)]
            expected = dict(stage="prefix", status="completed", grid=grid, updates=grid[-1],
                            targets=grid[-1]*512)
            if "test" in p or any(p.get(k, v) != v for k, v in expected.items()):
                raise ValueError("Invalid 20% worker prefix")
        else:
            if set(p) != gap_forecast.INPUT_KEYS:
                raise ValueError("Expected a worker prefix or seven-field loss input")
            row = {k: p[k] for k in shortlist.RECIPE_KEYS}
        rows.append(row)
    panel = _recipes(rows)
    for i, p in enumerate(prefixes):
        panel[i].update(train=p.get("train"), validation=p.get("validation"))
        gap_forecast._input(panel[i])
    return panel


def _endpoints(history, x):
    curves = portfolio_trajectory.predict(history["curves"], x)
    old = history["previous"]
    return dict(early=x["validation"][-1],
                gap_ratio=gap_forecast.predict(old["gap"], x)["gap_ratio"]["validation"],
                reversal_split=reversal.predict(old["model"], x)["reversal_split"]["validation"],
                traj_progress=curves["traj_progress"][-1], traj_blend=curves["traj_blend"][-1])


def _fusion(orders, estimates, ranking, scores):
    """Keep score fusion distinct from Borda-style fusion with only ordinal data."""
    if len(ranking) != 4 or any(type(j) is not int for j in ranking) or set(ranking) != set(INDICES):
        raise ValueError("Expected a permutation of 0, 1, 2, 3")
    orders["llm"] = list(ranking)
    for name, weight in (("gap_ratio", 3), ("traj_progress", 3), ("rp_local", 1)):
        # Smallest rank sum first, then the LLM, then the smaller rate.
        tag = "rank75_" if weight == 3 else "rank50_"
        orders[tag + name] = sorted(INDICES, key=lambda i: (
            weight * orders[name].index(i) + ranking.index(i), ranking.index(i), i))
    if scores is None:
        return
    if (len(scores) != 4 or not all(math.isfinite(x) for x in scores)
            or any(scores[i] < scores[j] for i, j in zip(ranking, ranking[1:]))):
        raise ValueError("Expected four finite LLM scores consistent with the ranking")
    raw = {i: float(scores[i]) for i in INDICES}
    for name in ("gap_ratio", "traj_progress"):
        values = combine(raw, {i: estimates[i][name] for i in INDICES}, .75)
        orders["fusion75_" + name] = sorted(INDICES, key=lambda i: (-values[i], -raw[i], i))


class Selector:
    def __init__(self, history):
        if history.get("previous_sha256") != FROZEN_SHA:
            raise ValueError("Unrecognized prior models")
        self.history = history

    def recipe(self, rows):
        """Select two candidates before buying any prefix measurements."""
        panel = _recipes(rows)
        order = shortlist._recipe_order(self.history["rates"], panel)
        return [3, *(i for i in order if i != 3)]

    def __call__(self, prefixes, llm_ranking=None, llm_scores=None):
        """Return best-first permutations. Use the first two as finalists.

        Supply either four worker prefixes or four shortlist input dictionaries.
        llm_scores, if present, are higher-is-better scores by candidate index.
        No LLM result is inferred if the call was skipped.
        """
        panel = _prefix_panel(prefixes)
        ranks = rate_portfolio.predict(self.history["rates"], panel)
        orders = {key: ranks[key] for key in RETRIEVAL}
        orders["high_rp_local"] = [3, *(i for i in ranks["rp_local"] if i != 3)]
        orders["high_recipe"] = self.recipe([{k: x[k] for k in shortlist.RECIPE_KEYS}
                                              for x in panel.values()])
        endpoints = [_endpoints(self.history, x) for x in panel.values()]
        for key in ENDPOINTS:
            orders[key] = sorted(INDICES, key=lambda i: endpoints[i][key])
        if llm_ranking is not None:
            _fusion(orders, endpoints, llm_ranking, llm_scores)
        elif llm_scores is not None:
            raise ValueError("Scores require a matching LLM ranking")
        return orders


def build(history=None):
    return Selector(fit() if history is None else history)


if __name__ == "__main__":
    print(json.dumps(fit(), sort_keys=True, separators=(",", ":"), allow_nan=False))
