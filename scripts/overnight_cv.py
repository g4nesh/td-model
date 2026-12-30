"""Leave one development work out, then freeze two search rules per menu.

Each work contributes one average, regardless of the number of repeats or
architectures. Score = mean final validation + half the standard error of
regret to the full 12-fit menu. Only the evaluator sees this oracle. Select
the cheapest tie, and separately select the best rule buying a prefix.
The resulting validation scores are for selection, not confirmation.
"""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import fmean, stdev

from scripts import overnight_learn as learn, overnight_policy as base
from scripts.overnight_text import CONFIRMATION
from tdmodel.horizon_metrics import check

LIMITS = dict(**base.LIMITS, **learn.LIMITS, portfolio10=210)
NAMES = tuple(LIMITS)
CONTROLS = ("adaptive", "gp6", "reuse6", "grid6")
MENUS = ("rate", "optimizer")


def decide(name, c, peek, model):
    """Shared live and replay entry point. Only peek may disclose observations."""
    if name in base.NAMES:
        return base.decide(name, c, peek)
    if name in learn.NAMES:
        return learn.decide(name, c, peek, model)
    check(name == "portfolio10" and model["version"] == learn.VERSION, "Unknown method or model")
    check(learn._work(c) not in model["works"], "Development work in evaluation")
    # Start with the historical best pair and its greedy coverage extension.
    # A 10% measurement can replace a member for just 0.10 additional fits.
    order = learn._canonical(c)
    cell = learn._match(c, order, model)
    positions = cell["pool"][:3]
    ids = [order[j] for j in positions]
    check(len(set(ids)) == 3, "Malformed historical portfolio")

    def request(i, pct):
        trace = peek(i, pct)
        check(all(len(trace[k]) == 1+pct//5 and all(0 <= x < math.inf for x in trace[k])
                  for k in ("train", "validation")), "Invalid measurement prefix")
        return trace

    traces = {i: request(i, 10) for i in ids}
    scores = learn._forecast(c, ids, traces, 10, model)
    for j in positions:
        scores[order[j]] = round(.5*(scores[order[j]] + cell["mean_regret"][j]), 8)
    keep = sorted(ids, key=lambda i: (scores[i], learn._key(c["configs"][i])))[:2]
    final = {i: request(i, 100)["validation"][-1] for i in keep}
    return min(final, key=lambda i: (final[i], i))


def replay(name, c, receipts, model):
    """Replay a single search. Bill only incremental advances of each candidate."""
    seen = [0]*12
    calls = []

    def peek(i, pct):
        check(type(i) is int and 0 <= i < 12 and type(pct) is int and pct % 5 == 0
              and seen[i] < pct <= 100 and sum(seen)+pct-seen[i] <= LIMITS[name],
              "Invalid replay request or excess work")
        seen[i] = pct
        calls.append([i, pct])
        return {k: list(receipts[i][k][:1+pct//5]) for k in ("train", "validation")}

    choice = decide(name, c, peek, model)
    paid = sum(seen)
    allowed = (200, 600) if name == "adaptive" else (LIMITS[name],)
    check(paid in allowed and 100 in seen, "Wrong replay budget")
    values = [float(r["validation"][-1]) for r in receipts]
    completed = (i for i, pct in enumerate(seen) if pct == 100)
    check(choice == min(completed, key=lambda i: (values[i], i)), "Invalid final selection")
    oracle = min(values)
    return dict(dataset=learn._work(c), menu=c["menu"], architecture=c["architecture"],
                seed=c["seed"], train_bytes=c["train_bytes"], policy=name, choice=choice,
                validation=values[choice], oracle=oracle, regret=values[choice]-oracle,
                paid=paid, fits=paid/100, seen=seen, calls=calls,
                probe=any(pct < 100 for _, pct in calls))


def _score(rows):
    by_work = defaultdict(list)
    for r in rows:
        by_work[r["dataset"]].append(r)

    def means(field):
        return [fmean(r[field] for r in group) for group in by_work.values()]

    validation = fmean(means("validation"))
    regrets = means("regret")
    se = stdev(regrets)/math.sqrt(len(regrets))
    return dict(works=len(regrets), validation=validation, regret=fmean(regrets), se=se,
                score=validation+.5*se, fits=fmean(means("fits")),
                probe=all(r["probe"] for r in rows))


def lock(contexts):
    """Refit on each complement before scoring, then freeze on all development data."""
    contexts = list(contexts)
    grouped = defaultdict(list)
    keys = set()
    for i, (c, receipts) in enumerate(contexts):
        work = learn._work(c)
        key = c.get("key", f"context-{i}")
        check(work and work not in CONFIRMATION and c.get("partition", "development") == "development"
              and "test" not in c and not any("test" in r for r in receipts),
              "Expected development data only")
        check(key not in keys, "Duplicate context key")
        keys.add(key)
        grouped[work].append((key, c, receipts))
    check(len(grouped) >= 2 and all({c["menu"] for _, c, _ in group} == set(MENUS)
                                    for group in grouped.values()), "Need two works with both menus")

    rows, folds = [], {}
    for work in sorted(grouped):
        model = learn.fit([(c, r) for c, r in contexts if learn._work(c) != work])
        check(set(model["works"]) == set(grouped)-{work}, "Invalid training fold")
        folds[work] = model["works"]
        for key, c, receipts in grouped[work]:
            for name in NAMES:
                rows.append(dict(key=key, fold=work, **replay(name, c, receipts, model)))

    scores, ranking, winners, probe_winners = {}, {}, {}, {}
    for menu in MENUS:
        stats = {name: _score([r for r in rows if r["menu"] == menu and r["policy"] == name])
                 for name in NAMES}
        scores[menu] = stats
        ranked = sorted((n for n in NAMES if n not in CONTROLS),
                        key=lambda n: (stats[n]["score"], stats[n]["fits"], n))
        ranking[menu] = ranked
        winners[menu] = ranked[0]
        probe_winners[menu] = next(n for n in ranked if stats[n]["probe"])
    return dict(model=learn.fit(contexts), rows=rows, folds=folds, scores=scores, ranking=ranking,
                winners=winners, probe_winners=probe_winners)
