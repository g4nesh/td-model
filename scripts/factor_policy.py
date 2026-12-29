"""Six-fit selection from a full 4 x 2 x 2 x 2 recipe menu.

An adaptive arm proposes three distinct optimizer/decay/batch bundles in
sequence. Each receives exactly two full fits of work. Proposal history
contains only the latest paid validation observation per measured recipe.
Fixed-bundle arms isolate the selection rule from proposal feedback.
"""
from __future__ import annotations

import itertools
import math
import random
import time

from scripts import scale_controls as controls, scale_policy as p
from scripts.scale_policy import FULL, frozen, lm
from tdmodel.horizon_metrics import check


RATES = (.00024, .00062, .00115, .00225)
BUNDLES = tuple(itertools.product((.00001, .0005), (8, 16), ("adam", "adamw")))
FIXED = (1, 2, 7)  # Pairwise Hamming distance two on the three binary axes.
# Three of each binary level. The rate ranks sum to four vs five across
# each split, the closest possible balance for ranks 0, 1, 1, 2, 2, 3.
BALANCED = (4, 9, 15, 18, 22, 25)
METHODS = ("reuse_32", "qwen_direct", *p.SCREEN, "fixed_qwen", "fixed_blend50",
           "fixed_reuse_32", "balanced_grid", *controls.CONTROLS)


def configs():
    return [dict(lr=lr, wd=wd, batch=batch, optimizer=opt)
            for wd, batch, opt in BUNDLES for lr in RATES]


def _propose(row, prior, history, call):
    menu = [i for i in range(len(BUNDLES)) if i not in prior]
    random.Random(row["seed"] + row["train_bytes"] + len(prior)).shuffle(menu)
    lines = [p.context(row),
             f"{3-len(prior)} rounds left including this one. Each spends two full fits of work.",
             f"Each bundle offers peak rates {RATES}. Some fits may stop early.",
             "Choose the next bundle to try. Balance exploration and exploitation.",
             "Paid results so far, with percent trained and validation loss. Under 100% is partial.",
             *history, "Untried bundles:"]
    for letter, i in zip(lm.LETTERS, menu):
        wd, batch, optimizer = BUNDLES[i]
        lines.append(f"{letter} {optimizer} wd={wd} B={batch}")
    return call(p.query("\n".join(lines), menu))["choices"][0]


def _direct(row, cfg, start, history, call):
    """Choose both full fits greedily before revealing either loss."""
    menu = list(range(start, start + 4))
    random.Random(row["seed"] + row["train_bytes"] + start).shuffle(menu)
    selected = []
    for _ in range(2):
        lines = [p.context(row),
                 "Select two rates for full training in this bundle, one letter at a time.",
                 "Earlier measured validation losses:", *history,
                 "Already planned in this bundle:", *[p.label(cfg[i]) for i in selected],
                 "Choose the next rate from:"]
        lines += [f"{letter} {p.label(cfg[i])}" for letter, i in zip(lm.LETTERS, menu)]
        i = call(p.query("\n".join(lines), menu))["choices"][0]
        selected.append(i)
        menu.remove(i)
    return selected


def _screen(name, row, group, start, peek, selector, call):
    """Same two gates as scale_policy.action on a dynamically proposed panel."""
    traces = [peek(i, 20) for i in range(start, start + 4)]
    inputs = [p.prefix(row, c, t) for c, t in zip(group, traces, strict=True)]
    if name in ("qwen", "qwen_both"):
        order = p.rank(row, group, traces, call)
    elif name == "early":
        order = sorted(range(4), key=lambda i: (traces[i]["validation"][-1], i))
    elif name in ("rp_local", "reversal_split"):
        order = selector(inputs)[name]
    else:
        order = frozen.order(name if name in frozen.HYBRIDS else "blend50", selector, inputs)
        if name == "blend_qwen":
            votes = p.rank(row, group, traces, call)
            order = sorted(range(4), key=lambda i: (
                3 * order.index(i) + votes.index(i), votes.index(i), i))
    pair = sorted(order[:2])
    cont = [peek(start + i, 60) for i in pair]
    if name in ("qwen_both", "blend_both"):
        winner = p.rank(row, [group[i] for i in pair], cont, call)[0]
    else:
        winner = min(range(2), key=lambda i: (cont[i]["validation"][-1], i))
    peek(start + pair[winner], 100)


def _action(name, row, cfg, peek, selector, call):
    seed = row["seed"] + row["train_bytes"]

    def observe(i, pct):
        return peek(i, pct)["validation"][-1]

    if name in controls.CONTROLS or name == "balanced_grid":
        order = list(range(32))
        random.Random(seed).shuffle(order)
        if name in ("balanced_grid", "random"):
            for i in BALANCED if name == "balanced_grid" else order[:6]:
                observe(i, 100)
        elif name == "gp_ei":
            controls._bayes(controls._distances(cfg), order[0], observe)
        else:
            subset = sorted(order[:12])
            controls.choose(name, [cfg[i] for i in subset],
                            lambda j, pct: observe(subset[j], pct), seed)
        return

    prior, history = [], []
    method = name.removeprefix("fixed_")
    for rnd in range(3):
        bundle = FIXED[rnd] if name.startswith("fixed_") else _propose(row, prior, history, call)
        prior.append(bundle)
        start = 4 * bundle
        paid = {}

        def measure(i, pct):
            trace = peek(i, pct)
            paid[i] = f"{p.label(cfg[i])} {pct}% valid={trace['validation'][-1]:.5f}"
            return trace

        if method == "qwen_direct":
            for i in _direct(row, cfg, start, history, call):
                measure(i, 100)
        elif method == "reuse_32":
            offset = int(FULL < 32 * row["train_bytes"])
            for i in (start + offset, start + offset + 1):
                measure(i, 100)
        else:
            _screen(method, row, cfg[start:start+4], start, measure, selector, call)
        history.extend(paid[i] for i in sorted(paid))


def decide(name, row, cfg, bank, selector, infer, replay=None):
    """Enforce prefix access and emit the same decision receipt as scale_policy."""
    check(name in METHODS and cfg == configs() and len(bank) == 32, "Invalid factorial search")
    seen, log, calls, full = [0] * len(cfg), [], [], {}
    time_in_calls = 0.

    def peek(i, pct):
        check(type(i) is int and 0 <= i < len(cfg) and type(pct) is int and
              seen[i] < pct <= 100 and pct % 5 == 0, "Invalid observation")
        seen[i] = pct
        check(sum(seen) <= 600, "Budget exceeded")
        rec = bank[i]
        visible = {k: [round(v, 5) for v in rec[k][:pct//5+1]] for k in ("train", "validation")}
        if pct == 100:
            full[i] = visible["validation"][-1] = rec["validation"][-1]
        log.append([i, pct, lm.digest(visible)])
        return visible

    def call(q):
        nonlocal time_in_calls
        start = time.perf_counter()
        result = infer(q)
        time_in_calls += time.perf_counter() - start
        p.checked_draw(result, q)
        calls.append(result)
        return result

    start = time.perf_counter()
    _action(name, row, cfg, peek, selector, call)
    check(sum(seen) == 600 and full, "Incomplete budget or choice")
    choice = min(full, key=lambda i: (full[i], i))
    cpu = time.perf_counter() - start - time_in_calls
    training_s = sum(rec["seconds"][pct//5] for rec, pct in zip(bank, seen, strict=True) if pct)
    model_s = sum(draw["elapsed_s"] for draw in calls)
    if replay is not None:
        cpu = replay["numeric_s"]
    check(math.isfinite(cpu) and cpu >= 0 and math.isfinite(training_s) and training_s > 0, "Bad cost")
    result = dict(name=name, choice=choice, validation=full[choice], seen=seen, observations=log,
                  targets=6*FULL, updates=sum(pct*FULL//(100*64*c["batch"])
                                              for pct, c in zip(seen, cfg, strict=True)),
                  numeric_s=cpu, training_s=training_s, model_s=model_s, seconds=training_s+cpu+model_s,
                  calls=[lm.digest(d["query"]) for d in calls],
                  input_tokens=sum(d["input_tokens"] for d in calls),
                  output_tokens=sum(d["output_tokens"] for d in calls))
    if replay is not None:
        check(result == replay, f"Policy replay mismatch for {name}")
    return result
