"""Development-only portfolios and cheap measurements for Transformer search.

fit() takes complete training/validation trajectories for development works
only. The split owner must refit from scratch on the retained works in each
fold. Match recipes by optimizer, weight decay and rate, never by position.
The portfolio loss is the best final validation loss available in its set
minus the full-menu minimum, with equal weight per development work.

The ridge target removes the common difficulty of each search. Fit once on
settings alone and again at 5% and 10% to see whether purchased prefixes
help under the same promotion budget. At prediction time scores use one
recipe at a time, without measurements from unpurchased candidates.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math

import numpy as np

from scripts import overnight_policy as base
from tdmodel.horizon_metrics import check

VERSION = "overnight-portfolios-v1"
LIMITS = dict(history1=100, history2=200, robust2=200, ridge2=200,
              probe12x5=155, probe6x5=220, probe6x10=240, ridge12x5=155,
              ridge6x5=220, ridge6x10=240, blend6x5=220)
NAMES = tuple(LIMITS)


def _work(c):
    return c.get("dataset", c.get("book"))


def _key(v):
    return v["optimizer"], v["wd"], v["lr"]


def _canonical(c):
    cfg = c["configs"]
    check(c["menu"] in ("rate", "optimizer") and len(cfg) == len({_key(v) for v in cfg}) == 12
          and len({v["batch"] for v in cfg}) == 1, "Expected twelve distinct matched recipes")
    check(all(v["optimizer"] in ("adam", "adamw") and 0 <= v["wd"] < math.inf
              and 0 < v["lr"] < math.inf and v["batch"] > 0 for v in cfg), "Invalid recipe")
    return sorted(range(12), key=lambda i: _key(cfg[i]))


def _cell(c, ordered):
    cfg = c["configs"]
    exposure = base._targets(c, cfg[0]) / c["train_bytes"]
    return (c["menu"], c["architecture"], exposure, tuple(_key(cfg[i]) for i in ordered))


def _features(c, i, pct, trace):
    v = c["configs"][i]
    features = [math.log(v["lr"]*1000), math.log1p(v["wd"]*10000), float(v["optimizer"]=="adamw"),
                math.log(v["batch"]), math.log(base._targets(c, v)/c["train_bytes"]),
                math.log(c["width"]), math.log(c["depth"]), math.log(c["steps"]),
                float(c["architecture"] == "swiglu"), float(c["menu"] == "optimizer"),
                v["lr"]*v["wd"]*c["steps"]]
    if pct:
        j = pct//5
        t, a = trace["train"], trace["validation"]
        features += [t[j], a[j], a[j]-t[j], t[j]-t[0], a[j]-a[0]]
        if j > 1:
            features += [a[j]-a[j-1], t[j]-t[j-1]]
    return features


def _ridge(x, y, weights):
    """Penalized pair differences via the equivalent within-context centering."""
    x = np.asarray(x)
    avg = np.average(x.mean(axis=1), axis=0, weights=weights)
    std = np.average(((x-avg)**2).mean(axis=1), axis=0, weights=weights)**.5
    std = np.where(std < 1e-8, 1., std)
    z = ((x-avg)/std).reshape(-1, len(avg))
    phi = base.est._design(z).reshape(len(x), 12, -1)
    phi -= phi.mean(axis=1, keepdims=True)
    a = phi.reshape(len(x)*12, -1)
    target = (y-y.mean(axis=1, keepdims=True)).ravel()
    at = a.T * np.repeat(weights, 12)
    # Fixed penalty per weighted candidate, independent of the held-out fold.
    reg = .05*12*sum(weights)
    beta = np.linalg.solve(at @ a + reg*np.eye(a.shape[1]), at @ target)
    check(np.isfinite(beta).all(), "Nonfinite fitted coefficients")
    return dict(center=avg.tolist(), scale=std.tolist(), coefficients=beta.tolist())


def _portfolio(groups):
    # Average repeated searches within a work before aggregation, retaining
    # the paired minimum inside each search for diversified portfolios.
    regret = np.asarray([r for runs in groups.values() for r in runs])
    regret -= regret.min(axis=1, keepdims=True)
    weights = [1/len(runs) for runs in groups.values() for _ in runs]
    means = np.average(regret, axis=0, weights=weights)
    def risk(ids, robust=False):
        penalties = regret[:, list(ids)].min(axis=1)
        avg = np.average(penalties, weights=weights)
        return ((avg+penalties.max())/2 if robust else avg, sum(means[i] for i in ids), ids)
    pair = min(combinations(range(12), 2), key=risk)
    robust = min(combinations(range(12), 2), key=lambda ids: risk(ids, True))
    # A greedily enlarged portfolio defines exactly the same six probes for
    # the current-loss, learned and blended second-stage policies.
    pool = list(pair)
    while len(pool) < 6:
        candidates = [i for i in range(12) if i not in pool]
        pool.append(min(candidates, key=lambda i: risk((*pool, i))))
    return dict(history1=[int(means.argmin())], history2=list(pair), robust2=list(robust),
                pool=pool, mean_regret=means.tolist(), works=len(groups))


def fit(contexts):
    """Return a JSON-only artifact. No test scores, attached metadata or IDs as features."""
    check(len(contexts) > 0, "Empty training fold")
    groups = defaultdict(lambda: defaultdict(list))
    x, y, ids = {0: [], 5: [], 10: []}, [], []
    for j, (c, receipts) in enumerate(contexts):
        order = _canonical(c)
        check(len(receipts) == 12 and all(len(r[k]) == 21 and all(0 <= v < math.inf for v in r[k])
              for r in receipts for k in ("train", "validation")), "Incomplete development bank")
        check(not any("test" in r for r in receipts), "Deployment outcome in development bank")
        work = _work(c)
        ids.append(work if work is not None else j)
        losses = [float(receipts[i]["validation"][-1]) for i in order]
        groups[_cell(c, order)][ids[-1]].append(losses)
        y.append(losses)
        for pct in x:
            x[pct].append([_features(c, i, pct, receipts[i]) for i in order])
    weights = [1/ids.count(identity) for identity in ids]
    cells = [dict(menu=menu, architecture=arch, exposure=reuse, recipes=[list(k) for k in recipes],
                  **_portfolio(groups[key]))
             for key in sorted(groups) for menu, arch, reuse, recipes in [key]]
    return dict(version=VERSION, works=sorted({_work(c) for c, _ in contexts if _work(c) is not None}),
                contexts=len(contexts), cells=cells,
                ridge={str(k): _ridge(x[k], np.asarray(y), weights) for k in x})


def _match(c, ordered, model):
    menu, arch, exposure, recipes = _cell(c, ordered)
    matches = [v for v in model["cells"] if v["menu"] == menu and
               v["recipes"] == [list(k) for k in recipes]]
    check(bool(matches), "Missing matched development menu")
    # Leave-one-work-out may empty a cell. Prefer the same architecture,
    # then nearest log exposure. Never silently use another recipe list.
    return min(matches, key=lambda v: (v["architecture"] != arch,
                                       abs(math.log(v["exposure"]/exposure)), v["exposure"]))


def _forecast(c, ids, traces, pct, model):
    params = model["ridge"][str(pct)]
    rows = np.asarray([_features(c, i, pct, traces.get(i)) for i in ids])
    z = (rows-params["center"])/params["scale"]
    scores = base.est._design(z) @ params["coefficients"]
    check(np.isfinite(scores).all(), "Nonfinite predicted score")
    return dict(zip(ids, scores.round(8).tolist(), strict=True))


def decide(name, c, peek, model):
    """Use a frozen model. The selected terminal score always comes from peek."""
    check(name in LIMITS and model["version"] == VERSION, "Unknown method or model")
    check(_work(c) not in model["works"], "Development work in evaluation")
    order = _canonical(c)
    cell = _match(c, order, model)
    seen, final = [0]*12, {}

    def request(i, pct):
        check(0 <= i < 12 and seen[i] < pct and sum(seen)+pct-seen[i] <= LIMITS[name],
              "Repeated or excess work")
        trace = peek(i, pct)
        check(all(len(trace[k]) == 1+pct//5 and all(0 <= x < math.inf for x in trace[k])
                  for k in ("train", "validation")), "Invalid measurement prefix")
        seen[i] = pct
        if pct == 100:
            final[i] = trace["validation"][-1]
        return trace

    if name in ("history1", "history2", "robust2"):
        keep = [order[i] for i in cell[name]]
    else:
        if name == "ridge2":
            ids, n = order, 2
            scores = _forecast(c, ids, {}, 0, model)
        else:
            pct = int(name.split("x")[-1])
            n = 1 if "12x" in name else 2
            ids = order if n == 1 else [order[i] for i in cell["pool"]]
            traces = {i: request(i, pct) for i in ids}
            if name.startswith("probe"):
                scores = {i: t["validation"][-1] for i, t in traces.items()}
            else:
                scores = _forecast(c, ids, traces, pct, model)
                if name == "blend6x5":
                    for j in cell["pool"]:
                        scores[order[j]] = round(.5*(scores[order[j]]+cell["mean_regret"][j]), 8)
        keep = sorted(ids, key=lambda i: (scores[i], _key(c["configs"][i])))[:n]

    for i in keep:
        request(i, 100)
    check(sum(seen) == LIMITS[name] and final, "Incomplete fit budget")
    return min(final, key=lambda i: (final[i], i))
