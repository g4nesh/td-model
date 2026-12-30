"""Joint recipe and checkpoint selection on the original training schedule.

Only 5%, 10%, ..., 100% are deployable. Initialization is an input feature.
Historical portfolios predict best checkpoint quality rather than loss at
the end of the run. Match recipes across menu permutations and weight works
equally. The zero-search rule buys only a fresh deployment. For other rules
the selected checkpoint may precede the last paid observation.

These are exploratory, variable-horizon comparisons. A deployed 20% choice
uses the first 20% of the original schedule, never a shorter cosine cycle.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from scripts import overnight_cv as cv, overnight_learn as learn, overnight_policy as base
from tdmodel.horizon_metrics import check

VERSION = "overnight-stop-v1"
GRID = tuple(range(5, 101, 5))
# Maximum search work in hundredths of a fit, excluding one fresh deployment.
LIMITS = dict(patience6=600, patience2=200, budget1=0, tuned1=100,
              probe3pat=120, probe6pat=125, ridge6pat=150,
              portfolio2stop=200, early1stop=100, plan2pat=200)
NAMES = tuple(LIMITS)


def _profile(groups):
    # Each array has axes (contexts, canonical recipes, deployable checkpoints).
    blocks = [np.asarray(runs, dtype=float) for runs in groups.values()]
    blocks = [v-v.min(axis=(1, 2), keepdims=True) for v in blocks]
    profile = np.mean([v.mean(axis=0) for v in blocks], axis=0)
    best = float(profile.min())
    points = [(float(profile[i, j]), pct, i) for i in range(12) for j, pct in enumerate(GRID)]
    _, pct, recipe = min(points)
    early_pct, _, early = min((p, loss, i) for loss, p, i in points if loss <= best+.005)
    # At 10%, estimate how much more the current loss can improve from the
    # same position in the original schedule, keeping future labels in fit().
    improvement = np.mean([(v[:, :, 1]-v[:, :, 1:].min(axis=2)).mean(axis=0)
                           for v in blocks], axis=0)
    quality = {j: v.min(axis=2) for j, v in enumerate(blocks)}
    return dict(joint=[recipe, pct], early=[early, early_pct], gain10=improvement.tolist(),
                horizons=[GRID[i] for i in profile.argmin(axis=1)], **learn._portfolio(quality))


def _validate_bank(c, receipts):
    work = learn._work(c)
    check(work and work not in cv.CONFIRMATION and c.get("partition", "development") == "development"
          and "test" not in c and not any("test" in r for r in receipts),
          "Expected development data only")
    expected = [i*c["steps"]//20 for i in range(21)]
    check(c["steps"] % 20 == 0 and len(receipts) == 12
          and all(r.get("status", "completed") == "completed" and r.get("grid", expected) == expected
                  and len(r[k]) == 21 and all(0 <= v < math.inf for v in r[k])
                  for r in receipts for k in ("train", "validation")), "Incomplete development curves")


def fit(contexts):
    """Fit only on complete development curves. Ridge targets each recipe's minimum."""
    grouped = defaultdict(lambda: defaultdict(list))
    x, y, ids = [], [], []
    for c, receipts in contexts:
        _validate_bank(c, receipts)
        work = learn._work(c)
        order = learn._canonical(c)
        curves = np.asarray([receipts[i]["validation"][1:] for i in order], dtype=float)
        grouped[learn._cell(c, order)][work].append(curves)
        ids.append(work)
        x.append([learn._features(c, i, 10, receipts[i]) for i in order])
        y.append(curves.min(axis=1))
    check(ids, "Empty training fold")
    cells = [dict(menu=menu, architecture=arch, exposure=exposure, recipes=[list(k) for k in recipes],
                  **_profile(group)) for (menu, arch, exposure, recipes), group in sorted(grouped.items())]
    weights = [1/ids.count(work) for work in ids]
    return dict(version=VERSION, works=sorted(set(ids)), contexts=len(ids), cells=cells,
                ridge={"10": learn._ridge(x, np.asarray(y), weights)})


def decide(name, c, peek, model):
    """Return (menu index, absolute percent) without access to unpaid observations."""
    check(name in LIMITS and model["version"] == VERSION, "Unknown method or model")
    check(learn._work(c) not in model["works"], "Development work in evaluation")
    base._validate(c)
    order = learn._canonical(c)
    cell = learn._match(c, order, model)
    if name == "budget1":
        j, pct = cell["joint"]
        return order[j], pct

    seen, traces = [0]*12, {}

    def request(i, pct):
        check(pct in GRID and seen[i] < pct and sum(seen)+pct-seen[i] <= LIMITS[name],
              "Invalid stop request or excess work")
        trace = peek(i, pct)
        check(all(len(trace[k]) == 1+pct//5 and all(0 <= x < math.inf for x in trace[k])
                  for k in ("train", "validation")), "Invalid measurement prefix")
        seen[i], traces[i] = pct, trace
        return trace["validation"][-1]

    def patience(i):
        # The probe, if any, has already bought the first one or two points.
        best, missed = math.inf, 0
        for pct in GRID:
            v = traces[i]["validation"][pct//5] if seen[i] >= pct else request(i, pct)
            if v < best:
                best, missed = v, 0
            else:
                missed += 1
            if pct >= 10 and missed == 2:
                break

    if name == "early1stop":
        j, pct = cell["early"]
        request(order[j], pct)
    elif name == "portfolio2stop":
        for j in cell["history2"]:
            request(order[j], cell["horizons"][j])
    elif name in ("patience6", "patience2", "tuned1", "plan2pat"):
        if name == "patience6":
            pool = [i for pair in base._pairs(c) for i in pair]
        elif name == "plan2pat":
            pool = base._shortlist(c, "plan2")
        else:
            pool = [order[j] for j in cell["history1" if name == "tuned1" else "history2"]]
        for i in pool:
            patience(i)
    else:
        positions = cell["pool"][:3 if name == "probe3pat" else 6]
        ids = [order[j] for j in positions]
        pct = 5 if name == "probe6pat" else 10
        scores = {i: request(i, pct) for i in ids}
        if name == "probe3pat":
            for j in positions:
                scores[order[j]] = round(scores[order[j]]-cell["gain10"][j], 8)
        elif name == "ridge6pat":
            scores = learn._forecast(c, ids, traces, pct, model)
        patience(min(ids, key=lambda i: (scores[i], learn._key(c["configs"][i]))))

    _, choice, pct = min((v, i, j*5) for i, t in traces.items()
                         for j, v in enumerate(t["validation"][1:], 1))
    return choice, pct


def replay(name, c, receipts, model):
    """Measure the held-out decision, exposing the full grid only after selection."""
    seen, calls = [0]*12, []

    def peek(i, pct):
        check(type(i) is int and 0 <= i < 12 and type(pct) is int and pct in GRID
              and seen[i] < pct and sum(seen)+pct-seen[i] <= LIMITS[name],
              "Invalid replay request or excess work")
        seen[i] = pct
        calls.append([i, pct])
        return {k: list(receipts[i][k][:1+pct//5]) for k in ("train", "validation")}

    choice, pct = decide(name, c, peek, model)
    check(0 <= choice < 12 and pct in GRID, "Invalid endpoint")
    if name != "budget1":
        observed = [(receipts[i]["validation"][p//5], i, p)
                    for i in range(12) for p in GRID if p <= seen[i]]
        check(observed and min(observed)[1:] == (choice, pct), "Invalid stop decision")
    value = float(receipts[choice]["validation"][pct//5])
    oracle = min(float(min(r["validation"][1:])) for r in receipts)
    paid = sum(seen)
    return dict(dataset=learn._work(c), menu=c["menu"], architecture=c["architecture"],
                seed=c["seed"], train_bytes=c["train_bytes"], policy=name, choice=choice, pct=pct,
                validation=value, oracle=oracle, regret=value-oracle, seen=seen, calls=calls,
                paid=paid, fits=paid/100, total_fits=(paid+pct)/100, probe=any(p<100 for _, p in calls))


def lock(contexts):
    """One fold per work. Select by validation + half the SE of work-level regrets."""
    contexts = list(contexts)
    grouped, keys = defaultdict(list), set()
    for i, (c, receipts) in enumerate(contexts):
        _validate_bank(c, receipts)
        key = c.get("key", f"context-{i}")
        check(key not in keys, "Duplicate context key")
        keys.add(key)
        grouped[learn._work(c)].append((key, c, receipts))
    check(len(grouped) >= 2 and all({c["menu"] for _, c, _ in group} == set(cv.MENUS)
                                    for group in grouped.values()), "Need two works with both menus")
    rows, folds = [], {}
    for work in sorted(grouped):
        model = fit([(c, r) for c, r in contexts if learn._work(c) != work])
        check(set(model["works"]) == set(grouped)-{work}, "Invalid training fold")
        folds[work] = model["works"]
        for key, c, receipts in grouped[work]:
            for name in NAMES:
                rows.append(dict(key=key, fold=work, **replay(name, c, receipts, model)))

    scores, ranking, winners = {}, {}, {}
    for menu in cv.MENUS:
        stats = {}
        for name in NAMES:
            subset = [r for r in rows if r["menu"] == menu and r["policy"] == name]
            stats[name] = cv._score(subset)
            stats[name]["total_fits"] = cv._score([dict(r, fits=r["total_fits"]) for r in subset])["fits"]
        scores[menu] = stats
        ranking[menu] = sorted((n for n in NAMES if n != "patience6"),
                               key=lambda n: (stats[n]["score"], stats[n]["total_fits"], n))
        winners[menu] = ranking[menu][0]
    return dict(model=fit(contexts), rows=rows, folds=folds, scores=scores,
                ranking=ranking, winners=winners)
