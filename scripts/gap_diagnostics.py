"""Secondary checks of letter order, repeated selections and numerical copying.

Input is the committed, audited report only. Never changes a recommendation.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys

from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


def assess_copy(rec, inputs):
    values = json.loads(rec["response"])
    first = inputs[rec["query"]["ids"][0]]["validation"]
    check(len(values) == 4 and len(first) == 5, "Expected four predictions and five observations")
    errors = [abs(a-b) for a,b in zip(values,first)]
    return dict(first_close=errors[0] < .0001, all_close=max(errors) < .0001,
                largest_absolute_difference=max(errors))


def diagnostics(report):
    gate, issued, audit = [read(report/(s+".json")) for s in ("gate","issued","audit")]
    check(file_sha(report/"gate.json") == audit["gate"] and file_sha(report/"issued.json") == gate["issued"]
          and audit["status"] == "passed","Report integrity")
    y = read(report/"trajectories.json")["validation"]
    endpoints = {i:v[-1] for i,v in y.items()}
    by_order = defaultdict(list)
    copies = {}
    for p,ids in issued["panels"].items():
        path = report/"qwen"/(p+".json")
        check(file_sha(path) == gate["bindings"]["qwen/"+path.name], "Query changed")
        for rec in read(path)["records"]:
            q = rec["query"]
            if q["arm"] == "estimate":
                copies[f'{p}-{q["order"]}'] = assess_copy(rec,issued["inputs"])
            if q["arm"] == "raw":
                choice = q["ids"]["ABCD".index(rec["response"])]
                by_order[str(q["order"])].append(endpoints[choice]-min(endpoints[i] for i in ids))
    order_effect = {j:dict(mean_regret=mean(values), winner_count=values.count(0.)) for j,values in by_order.items()}
    signatures = defaultdict(list)
    for name,ranks in gate["rankings"].items():
        signatures[tuple(ranks[p][0] for p in sorted(ranks))].append(name)
    def pairwise(ranks):
        hits = []
        for p,ids in issued["panels"].items():
            for a,b in combinations(ids,2):
                if endpoints[a] != endpoints[b]:
                    hits.append((ranks[p].index(a)<ranks[p].index(b)) == (endpoints[a]<endpoints[b]))
        return dict(strict_pairs=len(hits), correct=sum(hits), accuracy=mean(hits) if hits else None)
    return dict(
        scope="Exploratory after sealing. Each order reuses the same menus and the four orders form the actual raw Qwen decision.",
        estimates=dict(criterion="Absolute discrepancy under 0.0001 vs the first listed option's initial validation loss "
                                 "or first four validation losses respectively, before averaging permutations.",
                       calls=len(copies), first_close=sum(d["first_close"] for d in copies.values()),
                       all_close=sum(d["all_close"] for d in copies.values()), per_call=copies),
        raw_single_order=order_effect, distinct_top_one=len(signatures), equivalent_top_one=list(signatures.values()),
        strict_ranking_accuracy={k:pairwise(r) for k,r in gate["rankings"].items()},
        note="Pairs share candidates. Strict accuracy uses the sealed ranking including tie breaks. See forecast-accuracy for half credit on numeric ties.")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    write_json(folder/"diagnostics.json", diagnostics(folder))
