"""Frozen search policies for new architectures, with cumulative paid prefixes.

The controller receives a plan and a callback peek(index, absolute_percent).
No policy reads the trajectory bank, test data or timing information.
Percent budgets express nominal training work. Log actual updates and targets
in the caller when the step count gives nonintegral percentage boundaries.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import random

import numpy as np

from scripts import regret_estimators as est, scale_controls as controls
from tdmodel.horizon_metrics import check, read

MODEL = Path("reports/regret-2026-12-29/predictor.json")
GROUPS = (0, 4, 8)
# Work charged to the search in hundredths of one full training run.
# Only adaptive can use either of two different budgets.
LIMITS = dict(adaptive=600, plan2=200, reuse6=600, gp6=600, grid6=600,
              probe10=210, probe20=220, probe30=230, probe40=240, six10=240,
              successive=235, slope20=220, gap20=220, train20=220, random20=220,
              bracket2=200, lower20=220, diverse10=240)
NAMES = tuple(LIMITS)


@lru_cache(maxsize=1)
def model():
    frozen = read(MODEL)
    check(frozen["version"] == est.VERSION, "Unknown predictor version")
    return frozen


def _bundle(v):
    return v["optimizer"], v["wd"], v["batch"]


def _context(c):
    return c.get("context_length", c.get("context", 64))


def _validate(c):
    cfg = c["configs"]
    check(all(type(n) is int and n > 0 for n in
              (c["width"], c["train_bytes"], c["steps"], _context(c))), "Invalid training plan")
    check(len(cfg) == 12 and len({(_bundle(v), v["lr"]) for v in cfg}) == 12,
          "Expected twelve distinct recipes")
    for j in GROUPS:
        group = cfg[j:j+4]
        optimizer, decay, batch = _bundle(group[0])
        check(optimizer in ("adam", "adamw") and 0 <= decay < math.inf
              and type(batch) is int and batch in (8, 16, 32)
              and all(_bundle(v) == _bundle(group[0]) for v in group)
              and all(0 < a["lr"] < b["lr"] < math.inf for a, b in zip(group, group[1:])),
              "Expected four increasing rates under one recipe per group")


def _targets(c, v):
    return c["steps"] * v["batch"] * _context(c)


def _pairs(c):
    """Use the lower two rates at 32 or more exposures, else the middle two."""
    starts = [j + int(_targets(c, c["configs"][j]) < 32*c["train_bytes"]) for j in GROUPS]
    return [(i, i+1) for i in starts]


def _plan(c):
    """Preserve the seven frozen plan features, with actual steps and reuse."""
    frozen, rows = model(), []
    for v in c["configs"]:
        lr, wd = v["lr"], v["wd"]
        rows.append([math.log(lr*1000), math.log(_targets(c, v)/c["train_bytes"]),
                     math.log(c["width"]), math.log(v["batch"]), float(v["optimizer"] == "adamw"),
                     math.log1p(10000*wd), lr*c["steps"]*wd])
    z = (np.asarray(rows) - frozen["center"][:7]) / frozen["scale"][:7]
    design = est._design(z)

    def delta(i, j):
        check(_bundle(c["configs"][i]) == _bundle(c["configs"][j]), "Incomparable bundles")
        d = float((design[j]-design[i]) @ frozen["plan"])
        check(math.isfinite(d), "Invalid expected loss difference")
        return round(d, 8)
    return delta


def _shortlist(c, name):
    delta = _plan(c)
    winners = [j if delta(i, j) < 0 else i for i, j in _pairs(c)]
    if name == "plan3":
        return winners
    check(name == "plan2", "Bad shortlist")
    if len({_bundle(c["configs"][i]) for i in winners}) == 1:
        first = winners[0]
        winners.sort(key=lambda i: (delta(first, i), i))
    return winners[:2]


def _probe_score(name, trace):
    v, t = trace["validation"], trace["train"]
    if name == "train20":
        return t[-1]
    if name == "gap20":
        return v[-1]-t[-1]
    if name == "slope20":
        # Extrapolate one more ten-percent interval from 10% and 20%.
        return 2*v[-1]-v[-3]
    return v[-1]


def _diverse(cfg, ranked):
    """Keep the leader plus a different bundle or a rate at least 1.5x apart."""
    best, *others = ranked
    cross = [i for i in others if _bundle(cfg[i]) != _bundle(cfg[best])]
    if cross:
        return [best, cross[0]]
    def spread(i):
        return abs(math.log(cfg[i]["lr"]/cfg[best]["lr"]))
    separate = [i for i in others if spread(i) >= math.log(1.5)]
    return [best, separate[0] if separate else max(others, key=spread)]


def decide(name, c, peek):
    """Minimize final validation among fully purchased candidates only."""
    check(name in LIMITS, "Unknown overnight policy")
    _validate(c)
    cfg = c["configs"]
    seed = c["seed"] + c["train_bytes"]
    pairs = _pairs(c)
    reuse = [i for pair in pairs for i in pair]
    seen, final = [0]*12, {}

    def request(i, pct):
        check(type(i) is int and 0 <= i < 12 and type(pct) is int and pct % 5 == 0
              and seen[i] < pct <= 100 and sum(seen)+pct-seen[i] <= LIMITS[name],
              "Invalid promotion or budget exceeded")
        trace = peek(i, pct)
        check(all(len(trace[k]) == 1+pct//5 and all(0 <= x < math.inf for x in trace[k])
                  for k in ("train", "validation")), "Invalid observation prefix")
        seen[i] = pct
        if pct == 100:
            final[i] = trace["validation"][-1]
        return trace

    def best():
        return min(final, key=lambda i: (final[i], i))

    def rank(pool, pct):
        score = {i: _probe_score(name, request(i, pct)) for i in pool}
        return sorted(pool, key=lambda i: (score[i], i))

    if name == "gp6":
        controls.choose("gp_ei", cfg, lambda i, pct: request(i, pct)["validation"][-1], seed)
        finish = []
    elif name == "grid6":
        finish = [0, 2, 5, 7, 8, 11]
    elif name == "reuse6":
        finish = reuse
    elif name == "bracket2":
        # Broad, curve-free rate coverage across different groups.
        lo = min(reuse, key=lambda i: (cfg[i]["lr"], i))
        hi = max((i for i in reuse if i//4 != lo//4), key=lambda i: (cfg[i]["lr"], -i))
        finish = [lo, hi]
    elif name == "plan2":
        finish = _shortlist(c, "plan2")
    elif name == "adaptive":
        initial = {i: request(i, 100)["validation"] for i in _shortlist(c, "plan2")}
        v = initial[best()]
        finish = [i for i in reuse if not seen[i]] if v[-1]-min(v[10:]) > .05 else []
    elif name in ("six10", "diverse10"):
        ranked = rank(reuse, 10)
        finish = _diverse(cfg, ranked) if name == "diverse10" else ranked[:2]
    elif name == "successive":
        # 6×.05 + 3×.15 + 2×.80 = 2.35 full-fit equivalents.
        finish = rank(rank(reuse, 5)[:3], 20)[:2]
    else:
        leaders = reuse[::2] if name == "lower20" else _shortlist(c, "plan3")
        pct = int(name[-2:])
        if name == "random20":
            for i in leaders:
                request(i, pct)
            finish = random.Random(seed).sample(leaders, 2)
        else:
            finish = rank(leaders, pct)[:2]

    for i in finish:
        request(i, 100)
    allowed = (200, 600) if name == "adaptive" else (LIMITS[name],)
    check(sum(seen) in allowed and final, "Incorrect search budget")
    return best()
