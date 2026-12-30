"""Descriptive, paired diagnostics after the overnight receipt audit.

Deltas are candidate minus reference, lower loss is better. Savings compare
total search plus one fresh deployment. Average the three deployments first,
then contexts within a work. Bootstrap intervals resample whole works and
are exploratory, without adjustment for inspecting several contrasts.

A reversal means strictly opposite signed paired differences. Search and
fresh validation use the same segment but different seeds. Only fresh
validation and test use the very same three deployments. The best group
means the quartet of the best reuse6 endpoint, not the full 12-recipe menu.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from scripts.overnight_stats import DRAWS, SEED
from tdmodel.horizon_metrics import check, read

CHALLENGERS = ("probe10", "probe20", "random20", "lower20", "plan2", "portfolio10", "ridge6x5")
REQUIRED = (*CHALLENGERS, "history2", "reuse6", "adaptive")
PAIRS = (("probe20", "random20"), ("probe20", "lower20"), ("probe20", "probe10"),
         ("adaptive", "plan2"), ("adaptive", "reuse6"))


def _fresh(root, r):
    """Read the validation loss on the deployments actually scored for test."""
    values = []
    check(len(r["losses"]) == 3 and fmean(r["losses"]) == r["test_loss"], "Wrong test mean")
    for rep, loss in enumerate(r["losses"], 1):
        t = read(root/"tests"/r["key"]/f"{r['choice']}-100-{rep}.json")
        check((t["key"], t["choice"], t["pct"], t["repeat"], t["test_loss"]) ==
              (r["key"], r["choice"], 100, rep, loss), "Fresh receipt mismatch")
        curve = t["receipt"]["validation"]
        check(len(curve) == 21 and 0 < curve[-1] < math.inf, "Incomplete fresh validation")
        values.append(curve[-1])
    return fmean(values)


def _context(cell, root):
    check(set(cell) == set(REQUIRED), "Missing fixed-horizon comparison")
    info = {(r["dataset"], r["architecture"], r["train_bytes"], r["seed"], r["deployment_targets"])
            for r in cell.values()}
    check(len(info) == 1, "Unmatched context")
    book, arch, size, _, targets = info.pop()
    results, fresh, endpoints = {}, {}, {}
    for name, r in cell.items():
        i = r["choice"]
        s = read(root/"search"/r["key"]/f"{name}.json")
        check((s["key"], s["name"], s["choice"], s["pct"]) == (r["key"], name, i, 100)
              and r["pct"] == 100 and len(s["seen"]) == 12 and s["seen"][i] == 100
              and sum(s["seen"]) == r["paid"], "Search receipt mismatch")
        curve = s["receipts"][str(i)]["validation"]
        check(len(curve) == 21 and all(0 < v < math.inf for v in curve), "Incomplete validation")
        check(endpoints.setdefault(i, curve) == curve, "Inconsistent validation for shared choice")
        if i not in fresh:
            fresh[i] = (_fresh(root, r), r["losses"])
        check(fresh[i][1] == r["losses"] and fmean(r["losses"]) == r["test_loss"],
              "Inconsistent deployments for shared choice")
        results[name] = dict(choice=i, validation=curve[-1], fresh=fresh[i][0], test=r["test_loss"],
                             seconds=r["search_s"]+r["deployment_s"],
                             targets=r["search_targets"]+r["deployment_targets"],
                             full={j for j, p in enumerate(s["seen"]) if p == 100})

    plan, adaptive, reuse = (results[n] for n in ("plan2", "adaptive", "reuse6"))
    expanded = cell["adaptive"]["paid"] == 600
    v = endpoints[plan["choice"]]
    expected = reuse if expanded else plan
    check(cell["adaptive"]["paid"] in (200, 600) and expanded == (v[-1]-min(v[10:]) > .05)
          and len(plan["full"]) == 2 and len(reuse["full"]) == 6 and plan["full"] < reuse["full"]
          and adaptive["full"] == expected["full"] and adaptive["choice"] == expected["choice"]
          and reuse["validation"] <= plan["validation"], "Expansion diverged from paired controls")
    missed = reuse["validation"] < plan["validation"]
    absent = missed and reuse["choice"]//4 not in {i//4 for i in plan["full"]}
    flags = dict(expanded=expanded, missed=missed, recovered=expanded and missed,
                 missed_group=absent, recovered_group=expanded and absent,
                 expanded_no_gain=expanded and not missed,
                 test_wins=adaptive["test"] < plan["test"], test_losses=adaptive["test"] > plan["test"],
                 recovered_group_test_wins=expanded and absent and adaptive["test"] < plan["test"],
                 missed_test_win=not expanded and reuse["test"] < plan["test"])
    return dict(work=book, architecture=arch, train_bytes=size, reuse=targets/size,
                results=results, flags=flags)


def _contrast(cases, name, ref, samples):
    groups = defaultdict(list)
    same, flips = 0, 0
    for c in cases:
        a, b = c["results"][name], c["results"][ref]
        same += a["choice"] == b["choice"]
        d = {k: a[k]-b[k] for k in ("test", "validation", "fresh")}
        flips += d["test"]*d["validation"] < 0
        for k in ("seconds", "targets"):
            d[k], d["ref_"+k] = a[k], b[k]
        groups[c["work"]].append(d)

    def means(key):
        return [fmean(r[key] for r in rows) for rows in groups.values()]

    def saving(key):
        return 1-math.fsum(means(key))/math.fsum(means("ref_"+key))

    def reversed_pairs(x, y):
        return sum(a*b < 0 for a, b in zip(x, y, strict=True))

    test, valid, fresh = means("test"), means("validation"), means("fresh")
    se, ci = None, None
    if len(test) > 1:
        se = stdev(test)/math.sqrt(len(test))
        ci = np.quantile(np.asarray(test)[samples].mean(axis=1), [.025, .975]).tolist()
    return dict(test_delta=fmean(test), test_se=se, test_boot_ci95=ci,
                validation_delta=fmean(valid), fresh_validation_delta=fmean(fresh),
                wins=sum(x < 0 for x in test), ties=test.count(0.), losses=sum(x > 0 for x in test),
                validation_test_reversals=reversed_pairs(valid, test),
                validation_fresh_reversals=reversed_pairs(valid, fresh),
                fresh_test_reversals=reversed_pairs(fresh, test),
                same_choice_contexts=same, validation_test_reversal_contexts=flips,
                seconds_saving=saving("seconds"), targets_saving=saving("targets"))


def _panel(cases):
    works = len({c["work"] for c in cases})
    samples = np.random.default_rng(SEED).integers(works, size=(DRAWS, works))
    expansion = {k: sum(c["flags"][k] for c in cases) for k in cases[0]["flags"]}
    expansion["expanded_works"] = len({c["work"] for c in cases if c["flags"]["expanded"]})
    panel = dict(works=works, contexts=len(cases), expansion=expansion,
                 vs_history2={n: _contrast(cases, n, "history2", samples) for n in CHALLENGERS})
    panel.update({f"{a}_vs_{b}": _contrast(cases, a, b, samples) for a, b in PAIRS})
    return panel


def analyze(rows, root):
    """Accept the audited overnight_queue.results() ledger and its receipt root.

    Index by menu, then 'all', 'by_architecture' or 'by_train_bytes'. The
    last uses string byte counts and includes sampled targets per train byte.
    Contrast wins/ties/losses and reversals count works except explicit
    *_contexts fields. Expansion flags count contexts except expanded_works.
    """
    cells = defaultdict(dict)
    for r in rows:
        name = r["name"]
        if name not in REQUIRED:
            continue
        key = r["key"]
        check(Path(key).name == key and key not in ("", ".."), "Invalid receipt key")
        cell = cells[r["menu"], key]
        check(name not in cell, "Duplicate policy")
        cell[name] = r
    menus = defaultdict(list)
    for (menu, _), cell in sorted(cells.items()):
        menus[menu].append(_context(cell, Path(root)))
    check(set(menus) == {"optimizer", "rate"}, "Need both menus")
    out = {}
    for menu, cases in menus.items():
        summary = dict(all=_panel(cases))
        for field in ("architecture", "train_bytes"):
            groups = defaultdict(list)
            for c in cases:
                groups[str(c[field])].append(c)
            summary["by_"+field] = {key: _panel(group) for key, group in sorted(groups.items())}
            if field == "train_bytes":
                for key, group in groups.items():
                    check(len({c["reuse"] for c in group}) == 1, "Inconsistent training targets")
                    summary["by_train_bytes"][key]["reuse"] = group[0]["reuse"]
        out[menu] = summary
    return out
