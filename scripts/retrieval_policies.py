"""Frozen local retrieval, split-forecast and search controls at 20% progress.

The unprefixed rankers use the original adaptive Qwen proposals. The slate
controls use five identical, predetermined panels without proposal calls or
feedback from previous rounds. Within either design, promote two of four
prefixes and use only the completed validation losses to select the winner.
"""
from __future__ import annotations

import math
import time

from scripts import agent_qwen as qwen, agent_search as search, agent_select
from scripts.exposure_select import REUSE_THRESHOLD
from tdmodel.horizon_metrics import check

# Canonical decoded history of the prior agent and data-reuse studies. The
# orchestration additionally pins the source files and original file bytes.
HISTORY_DIGEST = "9968a39f43981b803a81124bdb612b1dfed23e9f3afca7370464f6f18123ab23"
PRIMARY = "blend50"
WEIGHTS = {"blend25": 1, PRIMARY: 2, "blend75": 3}  # retrieval quarters
HYBRIDS = (*WEIGHTS, "winner_hedge", "minimax", "reuse_gate", "reuse_low")
SLATES = ("slate_qwen", "slate_rp_local", "slate_reversal_split", "slate_blend50", "slate_early")
POLICIES = ("qwen", "grid", "grid_full", "rp_local", "reversal_split", *HYBRIDS, *SLATES)
# Each panel spans the rate range. The first three match the original grid.
TAPE = (*search.NO_AGENT, 1, 7, 13, 21, 3, 9, 15, 19)
_select, _run_policy = search.select, search.run_policy


def build(history):
    check(qwen.digest(history) == HISTORY_DIGEST, "Historical predictor drift")
    return agent_select.build(history)


def uses_proposal(policy):
    check(policy in POLICIES, "Unknown retrieval policy")
    return policy not in ("grid", "grid_full", *SLATES)


def _blend(local, split, quarters):
    # Percentile ranks are positions divided by three. Multiplying the
    # weighted average by 12 makes ties exact. At 50/50 prefer the better
    # worst rank, then smaller LR. At 3:1 let the minority resolve ties.
    def key(i):
        a, b = local.index(i), split.index(i)
        tie = max(a, b) if quarters == 2 else (a if quarters == 1 else b)
        return quarters*a + (4-quarters)*b, tie, i

    return sorted(agent_select.INDICES, key=key)


def order(name, selector, inputs, ranking=None, scores=None):
    """Return ascending-LR positions, best first. No Qwen vote enters a hybrid."""
    check(name in HYBRIDS and ranking is None and scores is None, "Unexpected hybrid or votes")
    panel = agent_select._prefix_panel(inputs)
    for key in ("steps", "parameters", "train_bytes", "schedule"):
        check(len({x[key] for x in panel.values()}) == 1, f"Unmatched {key}")
    ranks = selector(inputs)
    local, split = ranks["rp_local"], ranks["reversal_split"]
    for ranking in (local, split):
        check(len(ranking) == 4 and all(type(i) is int for i in ranking)
              and sorted(ranking) == [0, 1, 2, 3], "Invalid component ordering")
    if name in WEIGHTS:
        return _blend(local, split, WEIGHTS[name])
    if name == "minimax":
        return sorted(panel, key=lambda i: (max(local.index(i), split.index(i)),
                                            local.index(i)+split.index(i), i))
    blend = _blend(local, split, 2)
    if name == "winner_hedge":
        # Promote each expert's winner. If they agree, fill from the blend.
        return list(dict.fromkeys([local[0], split[0], *blend]))
    heavy = 512*panel[0]["steps"] >= REUSE_THRESHOLD*panel[0]["train_bytes"]
    if name == "reuse_gate":
        return list(split if heavy else local)
    # reuse_low protects the smallest proposed LR under heavy reuse.
    return list(dict.fromkeys([blend[0], 0, *blend])) if heavy else blend


def select(dataset, policy, proposed, history, recs, selector, call):
    """Adapt agent_search.select without touching the historical controls."""
    check(policy in POLICIES, "Unknown retrieval policy")
    if policy == "grid_full":
        check(len(proposed) == 1, "Sequential grid expects one rate")
        return list(proposed), [100], [], None
    name = policy.removeprefix("slate_")
    if policy in SLATES:
        history = []

    def hybrid(inputs, ranking, scores):
        return {name: order(name, selector, inputs, ranking, scores)}

    return _select(dataset, name, proposed, history, recs,
                   hybrid if name in HYBRIDS else selector, call)


def _rank_receipt(query, draw):
    """Check the single-letter, greedy Qwen rank call used by the fixed slate."""
    check(query["kind"] == "rank" and query["count"] == 1 and draw["query"] == query
          and len(draw["steps"]) == 1 and draw["input_tokens"] > 0 and draw["output_tokens"] == 1
          and math.isfinite(draw["elapsed_s"]) and draw["elapsed_s"] > 0, "Invalid rank receipt")
    item = draw["steps"][0]
    pos, probs = item["position"], item["probabilities"]
    check(len(probs) == 4 and min(probs) >= 0 and abs(sum(probs)-1.) < 1e-5
          and 0 <= item["allowed_mass"] <= 1.0001 and type(pos) is int
          and pos == probs.index(max(probs)) and draw["answer"] == qwen.LETTERS[pos]
          and draw["choices"] == [query["menu"][pos]], "Invalid rank receipt")


def _fixed(dataset, policy, recs, selector, llm, io, replay):
    # Same receipt schema and charge function as agent_search.run_policy.
    # A one-rate grid can use the remaining time when a four-rate block
    # cannot fit. Both grid arms use exactly the same ordered 12 rates.
    grid = policy == "grid_full"
    tape, width = (search.NO_AGENT, 1) if grid else (TAPE, 4)
    finished, rounds = {}, []
    seconds, targets = 0., 0
    for start in range(0, len(tape), width):
        draws, lookup_s = [], 0.

        def call(query):
            nonlocal lookup_s
            begin = time.monotonic()
            draw = llm(query)
            lookup_s += time.monotonic()-begin
            _rank_receipt(query, draw)
            draws.append(draw)
            return draw

        begin = time.monotonic()
        proposed = list(tape[start:start+width])
        ranked, stops, pauses, scores = select(dataset, policy, proposed, [], recs, selector, call)
        numeric_s = time.monotonic()-begin-lookup_s
        if replay is not None:
            numeric_s = replay["rounds"][len(rounds)]["numeric_s"]
        ids = sorted(proposed)
        bills = [search.charge(recs[i], stop, pauses, io) for i, stop in zip(ids, stops, strict=True)]
        costs = {k: sum(b[k] for b in bills) for k in bills[0]}
        costs.update(input_tokens=sum(d["input_tokens"] for d in draws),
                     output_tokens=sum(d["output_tokens"] for d in draws),
                     lm_s=sum(d["elapsed_s"] for d in draws), numeric_s=numeric_s)
        check(all(math.isfinite(v) and v >= 0 for v in costs.values()), "Invalid search charge")
        seconds += sum(costs[k] for k in ("worker_s", "extra_io_s", "lm_s", "numeric_s"))
        targets += costs["targets"]
        check(targets <= 12*search.FULL, "Too many training targets")
        observed = [search.visible(recs[i], i, stop) for i, stop in zip(ids, stops, strict=True)]
        finished.update({p["index"]: p["validation"] for p in observed if p["seen"] == 100})
        rounds.append(dict(proposed=proposed, ranked=ranked, pauses=pauses, scores=scores,
                           observed=observed, calls=[qwen.digest(d["query"]) for d in draws],
                           best=min(finished, key=lambda i: (finished[i], i)), cumulative_s=seconds,
                           cumulative_targets=targets, **costs))
        if seconds > search.CAPS[-1]:
            break  # Unfunded audit round. search.cut excludes it.
    check(targets == 12*search.FULL or seconds > search.CAPS[-1], "Training allowance mismatch")
    return dict(dataset=dataset, policy=policy, rounds=rounds)


def run_policy(dataset, policy, recs, selector, llm, io, replay=None):
    """Use inside the study binding with search.select and search.POLICIES patched."""
    if not uses_proposal(policy) and policy != "grid":
        return _fixed(dataset, policy, recs, selector, llm, io, replay)
    check(search.select is select, "Missing retrieval search binding")
    return _run_policy(dataset, policy, recs, selector, llm, io, replay=replay)
