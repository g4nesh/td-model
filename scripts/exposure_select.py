"""Exploratory rules for the within-book reuse study.

Each rule receives four matched 20% prefixes in ascending learning-rate
order. Finish the first two returned positions. The unmodified reference
is agent_select.Selector's reversal_split. No rule refits the predictor.

* split_low keeps the split winner and protects the smallest proposed
  rate. If the winner is already smallest, keep the split runner-up.
* split_low_reuse applies this protection only at 32 or more planned byte
  targets per training byte. early_low_reuse uses the same guard on a
  simple 20% validation ranking, with no predictor or Qwen ranking call.
* The four GAP_WEIGHTS ablations rank by the frozen training-loss forecast
  plus a multiple of the frozen generalization-gap forecast. The scores
  with weights other than one are ranking heuristics, not loss estimates.
* split_rank_primary and split_rank_qwen give equal weight to split and
  the previous high_rp_local or Qwen ranking. split_rank_qwen75 gives
  split 75% weight. Rank sums break ties in favor of the partner.
* split_gap_guard keeps the split winner. If its runner-up's observed gap
  grew between 10% and 20%, fill the other slot by least gap growth among
  the remaining three, breaking ties by split rank.

All rules still pay for four prefixes and two continuations. Only the
NEED_QWEN rules require the additional four rotated ranking calls.
"""
from __future__ import annotations

import math

from scripts import agent_select
from tdmodel import reversal


GAP_WEIGHTS = {
    "split_train_only": 0.,
    "split_gap_half": .5,
    "split_gap_three_halves": 1.5,
    "split_gap_double": 2.,
}
NEED_QWEN = ("split_rank_qwen", "split_rank_qwen75")
EXTRA = ("split_low", "split_low_reuse", "early_low_reuse", *GAP_WEIGHTS,
         "split_rank_primary", *NEED_QWEN, "split_gap_guard")
REUSE_THRESHOLD = 32


def _weighted_loss(fits, x, weight):
    """Use exactly the two component models of reversal.predict, including its floor."""
    features = reversal._features(x)
    loss, _ = reversal._apply(fits["train"], features)
    if weight:
        gap, _ = reversal._apply(fits["gap"], features)
        loss += weight * gap
    if not math.isfinite(loss):
        raise ValueError("Nonfinite weighted forecast")
    return max(0., float(loss))


def _reserve(base, candidate):
    if candidate in base[:2]:
        return base
    return [base[0], candidate, *(i for i in base[1:] if i != candidate)]


def _blend(split, partner, split_weight):
    return sorted(split, key=lambda i: (
        split_weight * split.index(i) + partner.index(i), partner.index(i)))


def order(name, selector, inputs, ranking=None, scores=None):
    """Rank positions 0 to 3. Qwen scores, when supplied, are indexed by position."""
    if name not in EXTRA:
        raise ValueError("Unknown exposure policy")
    if name in NEED_QWEN:
        if (ranking is None or len(ranking) != 4 or any(type(i) is not int for i in ranking)
                or set(ranking) != set(agent_select.INDICES)):
            raise ValueError("Expected four distinct Qwen positions")
        if scores is not None and (len(scores) != 4 or not all(math.isfinite(v) for v in scores)
                                   or any(scores[i] < scores[j] for i, j in zip(ranking, ranking[1:]))):
            raise ValueError("Invalid Qwen scores")
    elif ranking is not None or scores is not None:
        raise ValueError("Unexpected Qwen ranking data")

    panel = agent_select._prefix_panel(inputs)
    for key in ("steps", "parameters", "train_bytes", "schedule"):
        if len({x[key] for x in panel.values()}) != 1:
            raise ValueError(f"Unmatched {key}")
    plan = panel[0]
    high_reuse = 512 * plan["steps"] >= REUSE_THRESHOLD * plan["train_bytes"]
    if name == "early_low_reuse":
        early = sorted(panel, key=lambda i: panel[i]["validation"][-1])
        return _reserve(early, 0) if high_reuse else early
    if name in GAP_WEIGHTS:
        fits = selector.history["previous"]["model"]["fitted"]
        return sorted(panel, key=lambda i: _weighted_loss(fits, panel[i], GAP_WEIGHTS[name]))

    predictions = selector(inputs)
    split = predictions["reversal_split"]
    if name in NEED_QWEN:
        return _blend(split, ranking, 3 if name == "split_rank_qwen75" else 1)
    if name == "split_rank_primary":
        return _blend(split, predictions["high_rp_local"], 1)
    if name == "split_gap_guard":
        growth = {}
        for i, x in panel.items():
            v, t = x["validation"], x["train"]
            growth[i] = (v[4] - t[4]) - (v[2] - t[2])
        if growth[split[1]] > 0:
            return _reserve(split, min(split[1:], key=growth.get))
        return split
    return _reserve(split, 0) if name == "split_low" or high_reuse else split
