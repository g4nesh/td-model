"""Frozen shortlists, live promotions and controls on the same 12 recipes.

decide receives metadata and a single observation function. A request to
peek(i, pct) advances candidate i to an absolute fraction of its schedule.
The returned choice always minimizes full validation loss among completed
trials. Test scores and costs of unrequested trials are inaccessible.
"""
from __future__ import annotations

from itertools import combinations
import math
import random

import numpy as np

from scripts import regret_policy as prior, scale_controls as controls
from tdmodel.horizon_metrics import check

FULL, GROUPS = prior.FULL, prior.base.GROUPS
BUDGETS = dict(plan3=3, plan2=2, reuse6=6, gp6=6, gp3=3, grid3=3, random3=3, reuse3=3,
               live3=3, blind3=3, early3=3, live48=4.8, early48=4.8, blind48=4.8,
               grid6=6, random6=6, half6=6, lower3=3, global3=3, shuffled3=3)
_GATE = ("live3", "blind3", "early3", "shuffled3")
_SAME = (*_GATE, "global3")


def _bundle(cfg):
    return cfg["optimizer"], cfg["wd"], cfg["batch"]


def names(c):
    """The pair estimator is valid only within one optimizer configuration."""
    cfg = c["configs"]
    check(len(cfg) == 12 and len({(v["lr"], _bundle(v)) for v in cfg}) == 12,
          "Expected twelve distinct recipes")
    for j in GROUPS:
        group = cfg[j:j+4]
        opt, wd, batch = _bundle(group[0])
        check(opt in ("adam", "adamw") and 0 <= wd < math.inf and batch in (8, 16)
              and all(_bundle(v) == (opt, wd, batch) for v in group)
              and all(0 < a["lr"] < b["lr"] < math.inf for a, b in zip(group, group[1:])),
              "Expected four ordered rates per panel")
    same = len({_bundle(v) for v in cfg}) == 1
    return [n for n in BUDGETS if same or n not in _SAME]


def _pairs(c):
    offset = int(FULL < 32*c["train_bytes"])
    return [(j+offset, j+offset+1) for j in GROUPS]


def _plan(c):
    """Original seven static features. Never construct or read a loss curve."""
    model, rows = prior.model(), []
    for v in c["configs"]:
        lr, wd, batch = v["lr"], v["wd"], v["batch"]
        steps = FULL // (64*batch)
        rows.append([math.log(lr*1000), math.log(FULL/c["train_bytes"]), math.log(c["width"]),
                     math.log(batch), float(v["optimizer"] == "adamw"), math.log1p(10000*wd),
                     lr*steps*wd])
    z = (np.array(rows) - model["center"][:7]) / model["scale"][:7]
    design = prior.est._design(z)

    def delta(i, j):
        check(_bundle(c["configs"][i]) == _bundle(c["configs"][j]), "Incomparable recipes")
        # Final loss of j minus final loss of i, matching the original replay.
        value = float((design[j]-design[i]) @ model["plan"])
        check(math.isfinite(value), "Nonfinite plan difference")
        return round(value, 8)
    return delta


def costs(c):
    """For each recipe, mean cost of losing it to a random panel rival."""
    names(c)
    delta = _plan(c)
    return [sum(max(delta(i, j), 0.) for j in range(start, start+4) if i != j)/3
            for start in GROUPS for i in range(start, start+4)]


def _shortlist(c, name):
    delta = _plan(c)
    if name == "global3":
        return sorted(range(12), key=lambda i: (delta(0, i), i))[:3]
    keep = [j if delta(i, j) < 0 else i for i, j in _pairs(c)]
    if name == "plan3":
        return keep
    # The two-fit stress test cannot compare scores across optimizer bundles.
    if len({_bundle(c["configs"][i]) for i in keep}) == 1:
        keep = sorted(keep, key=lambda i: (delta(keep[0], i), i))
    return keep[:2]


def _gp3(cfg, first, observe):
    """The original GP-EI kernel with two space-filling trials and one acquisition."""
    d2 = controls._distances(cfg)
    remaining = [i for i in range(12) if i != first]
    second = max(remaining, key=lambda i: d2[first, i])
    remaining.remove(second)
    used = [first, second]
    y = np.asarray([observe(i, 100) for i in used])
    z = (y-y.mean()) / max(float(y.std()), 1e-12)
    kernel = np.exp(-0.5*d2/0.6**2)
    cov = kernel[np.ix_(used, used)] + 1e-6*np.eye(2)
    cross = kernel[np.ix_(used, remaining)]
    weights = np.linalg.solve(cov, cross)
    delta = z.min() - z @ weights
    sigma = np.sqrt(np.maximum(0., 1. - (cross*weights).sum(axis=0)))
    best = max(range(len(remaining)), key=lambda j:
               controls._expected_improvement(float(delta[j]), float(sigma[j])))
    observe(remaining[best], 100)


def _promote(c, name, ids, request):
    """At 60%, drop one candidate. Every arm pays for identical prefixes."""
    ids = sorted(ids)
    traces = [request(i, 60) for i in ids]
    if name in ("early3", "early48"):
        return sorted(ids, key=lambda i: (traces[ids.index(i)]["validation"][-1], i))[:-1]
    if name == "shuffled3":
        # Negative control. Cyclic reassignment preserves the three observed
        # traces while breaking their association with actual learning rates.
        by = random.Random(c["seed"] + c["train_bytes"] + 701).choice((1, 2))
        traces = traces[by:] + traces[:by]
    score = dict.fromkeys(ids, 0.)
    if name in ("blind3", "blind48"):
        delta = _plan(c)
        for i, j in combinations(ids, 2):
            diff = delta(i, j)
            score[i] += max(diff, 0.)
            score[j] += max(-diff, 0.)
    else:
        inputs = {}
        for i, trace in zip(ids, traces, strict=True):
            cfg = c["configs"][i]
            inputs[i] = dict(**cfg, width=c["width"], train_bytes=c["train_bytes"],
                             steps=FULL//(64*cfg["batch"]),
                             train=trace["train"], validation=trace["validation"])
        for i, j in combinations(ids, 2):
            values = prior.est.predict(prior.model(), [inputs[i], inputs[j]])[prior.PRIMARY]
            score[i] += values[0]
            score[j] += values[1]
    return sorted(ids, key=lambda i: (-score[i], i))[:-1]


def decide(name, c, peek):
    check(name in names(c), "Unknown policy or incompatible optimizer bundles")
    cfg = c["configs"]
    seed = c["seed"] + c["train_bytes"]
    limit = round(100*BUDGETS[name])
    seen, final = [0]*12, {}

    def request(i, pct):
        check(type(i) is int and 0 <= i < 12 and pct in (20, 60, 100) and seen[i] < pct
              and sum(seen)+pct-seen[i] <= limit, "Invalid promotion or exceeded budget")
        seen[i] = pct
        trace = peek(i, pct)
        check(len(trace["validation"]) == pct//5+1 and 0 <= trace["validation"][-1] < math.inf,
              "Invalid validation prefix")
        if pct == 100:
            final[i] = trace["validation"][-1]
        return trace

    def observe(i, pct):
        return request(i, pct)["validation"][-1]

    order = list(range(12))
    random.Random(seed).shuffle(order)
    reuse = [i for pair in _pairs(c) for i in pair]
    if name in ("gp6", "random6"):
        controls.choose("gp_ei" if name == "gp6" else "random", cfg, observe, seed)
    elif name == "gp3":
        _gp3(cfg, order[0], observe)
    else:
        if name in ("plan3", "plan2", "global3"):
            finish = _shortlist(c, name)
        elif name in _GATE:
            survivors = sorted(reuse[:5], key=lambda i: (observe(i, 20), i))[:3]
            finish = _promote(c, name, survivors, request)
        elif name in ("live48", "early48", "blind48"):
            finish = [i for pair in _pairs(c) for i in _promote(c, name, pair, request)]
        elif name == "half6":
            survivors = sorted(range(12), key=lambda i: (observe(i, 20), i))[:6]
            finish = sorted(survivors, key=lambda i: (observe(i, 60), i))[:3]
        else:
            finish = dict(reuse6=reuse, reuse3=reuse[::2], lower3=GROUPS, grid3=(1, 4, 10),
                          grid6=prior.base.BALANCED, random3=order[:3])[name]
        for i in finish:
            observe(i, 100)
    check(sum(seen) == limit and final, "Incomplete budget")
    return min(final, key=lambda i: (final[i], i))
