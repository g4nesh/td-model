"""Exploratory budget routing using frozen metadata only, added during deployment.

On main, spend a third fit if the predicted gap from first to third is under
0.02 nats per byte. That threshold was chosen after seeing the distribution
of predicted gaps and search times, before inspecting fresh losses. No claim
of a prospective live run. Compare with the exact expectation under uniform
allocation of the same number of extra fits to book/menu pairs.
"""
import json
from statistics import fmean, stdev

from scripts import shortlist_analysis as stats, shortlist_policy as policy, shortlist_queue as queue
from tdmodel.horizon_metrics import check


def route(c):
    check(c["tier"] in ("rates", "novel"), "Cross-optimizer costs unavailable")
    two, three = (policy._shortlist(c, n) for n in ("plan2", "plan3"))
    check(len(set(two)) == 2 and set(two) < set(three), "Expected nested candidates")
    third, = set(three) - set(two)
    gap = policy._plan(c)(two[0], third)
    return dict(gap=gap, spend=int(gap < .02), first=two[0], second=two[1], third=third)


def schedule():
    return {key: route(c) for key, c in queue.ITEMS.items() if c["tier"] != "agent"}


def evaluate(rows, choices):
    index = {(r["key"], r["deploy_seed"], r["policy"]): r
             for r in rows if r["tier"] != "agent"}
    keys = sorted({(k, s) for k, s, _ in index})
    books = sorted({index[k, s, "plan2"]["dataset"] for k, s in keys})
    check(len(books) == 12 and len(keys) == 144 and {k for k, _ in keys} == set(choices),
          "Unexpected main cohort")
    p = fmean(c["spend"] for c in choices.values())
    out = dict(main_searches=len(choices), extra_fits=sum(c["spend"] for c in choices.values()),
               avg_fits=2+p, routes=choices, methods={},
               timing="Recombined live costs exclude extra routing overhead. Random is an expectation.")
    for method in ("reuse6", "gp6", "plan2", "plan3", "uniform", "routed"):
        losses = {b: [] for b in books}
        times = []
        for k, s in keys:
            if method in ("routed", "uniform"):
                a, b = (index[k, s, m] for m in ("plan2", "plan3"))
                w = choices[k]["spend"] if method == "routed" else p
            else:
                a = b = index[k, s, method]
                w = 0
            losses[a["dataset"]].append((1-w)*a["test"] + w*b["test"])
            times.append((1-w)*a["total_s"] + w*b["total_s"])
        by = {b: fmean(v) for b, v in losses.items()}
        out["methods"][method] = dict(test=fmean(by.values()), by_book=by, total_s=fmean(times))
    candidate = out["methods"]["routed"]
    for name, ref in out["methods"].items():
        if name == "routed":
            continue
        diff = [candidate["by_book"][b]-ref["by_book"][b] for b in books]
        ref.update(routed_minus_this=fmean(diff),
                   upper95=fmean(diff)+stats.T95*stdev(diff)/len(diff)**.5,
                   routed_savings=1-candidate["total_s"]/ref["total_s"])
    return out


if __name__ == "__main__":
    choices = schedule()
    rows, _ = stats._ledger(stats.read_rows(stats.OUT/"decisions.csv"))
    result = evaluate(rows, choices)
    path = stats.OUT/"routing.json"
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if not path.exists():
        path.write_text(text)
    check(path.read_text() == text, "Routing analysis drift")
    print(result["extra_fits"], result["avg_fits"])
