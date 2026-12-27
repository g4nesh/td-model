"""Exploratory lookup on the opposite book. This was proposed after scoring both pilots."""
from collections import defaultdict
from math import expm1
from pathlib import Path
from statistics import mean
import sys

from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import write_json


def cross_book(plan, fixed, dense, k, match):
    """Use only source-book outcomes to order the target menu. Charge source work separately."""
    rows, panels = plan["rows"], plan["panels"]
    check(k in (1,2) and len({r["dataset"] for r in rows.values()}) == 2, "Need exactly two texts")
    def features(row):
        return tuple(row[f] for f in match)
    def recipe(row):
        return row["lr"],row["schedule"]
    choices = {}
    for p, ids in panels.items():
        row = rows[ids[0]]
        reference = defaultdict(list)
        sources = []
        for rid, other in rows.items():
            if other["dataset"] != row["dataset"] and features(row) == features(other):
                reference[recipe(other)].append(fixed[rid])
                sources.append(rid)
        check(set(reference) == {recipe(rows[i]) for i in ids} and len({len(g) for g in reference.values()}) == 1,
              "Source and target menus differ")
        order = sorted(ids,key=lambda rid:(mean(reference[recipe(rows[rid])]),recipe(rows[rid])))
        finalists = order[:k]
        picked = min(finalists,key=fixed.get)
        regret = fixed[picked]-min(fixed[i] for i in ids)
        choices[p] = dict(source_runs=sorted(sources), finalists=finalists, chosen=picked, loss=fixed[picked],
                          regret=regret, retained=int(regret==0), excess_ppl=expm1(regret),
                          dense_regret=dense[picked]-min(dense[i] for i in ids))
    aggregate = {m:mean(v[m] for v in choices.values()) for m in
                 ("loss","regret","retained","excess_ppl","dense_regret")}
    return dict(average=aggregate, panels=choices, match=list(match), k=k)


def main(report):
    plan = read(report/"plan.json")
    data = read(report/"trajectories.json")
    check(read(report/"audit.json")["status"] == "passed", "Audit required")
    fixed = {i:v[-1] for i,v in data["validation"].items()}
    matches = [(),("architecture",)]
    if report.name == "gap-reuse-2026-12-27":
        matches += [("train_bytes",), ("architecture","train_bytes")]
    else:
        matches += [("architecture","steps","width")]
    results = [cross_book(plan,fixed,data["dense"],k,m) for k in (1,2) for m in matches]
    write_json(report/"book-control.json", dict(results=results, prospective=False,
               scope="Post hoc. Each target book depends on a complete source sweep of the other book. "
                     "No target prefixes for selection. Later choose among k finished runs by fixed validation. "
                     "Both books motivated this diagnostic. It is not a fresh or equal-cost comparison."))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
