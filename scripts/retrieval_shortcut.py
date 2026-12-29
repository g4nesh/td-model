"""Can the observed fixed-slate ranking be replaced by a ten-fit rate rule?

Exploratory analysis. Designed after the first four books. Never adjusts the
17-policy estimates. Join to sealed tests only after fixing every selection.
No conditional test mean when a selection lacks a matching deployment.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from scripts import agent_search as search, retrieval_frontier as frontier
from scripts import retrieval_policies as rules
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha, write_json


def rates(size):
    return [i for start in range(0,20,4)
            for i in frontier._rate_pairs(rules.TAPE[start:start+4],size)["reuse_32"][0]]


def choose(root):
    """No deployment outcomes or agent decisions are visible in this step."""
    frozen = read(root/"freeze.json")
    check(frozen["rates"] == list(search.bank.RATES), "Changed rate menu")
    proposals = {}
    for g in (0,1):
        receipt = read(root/"search"/f"complete{g}.json")
        check(receipt["binding"]==file_sha(root/"freeze.json") and
              receipt["status"]=="completed" and receipt["gpu"]==g,"Bad search receipt")
        for row in frozen["rows"]:
            d = row["dataset"]
            if not d.endswith(f"-s{g}"):
                continue
            ids = rates(row["train_bytes"])
            check(len(ids)==len(set(ids))==10 and d not in proposals,"Repeated rate or dataset")
            measurements = {}
            for i in ids:
                rid = f"{d}-{i:02d}"
                path = root/"search"/"final"/(rid+".json")
                rec = read(path)
                check(file_sha(path)==receipt["records"][rid]["final"] and
                      rec["status"]=="completed" and rec["row"]["seed"]==row["seed"] and
                      rec["row"]["lr"]==frozen["rates"][i] and rec["row"]["dataset"]==d and
                      rec["binding"]==receipt["binding"] and rec["targets"]==frontier.FULL and
                      "test" not in rec,"Unverified candidate")
                measurements[i] = rec["validation"][-1],rec["elapsed_s"]
            idx = min(ids,key=lambda i:(measurements[i][0],i))
            proposals[d]=dict(index=idx,lr=frozen["rates"][idx],validation=measurements[idx][0],
                              seed=row["seed"],selected_rates=ids,
                              fit_seconds=sum(x[1] for x in measurements.values()),
                              targets=10*frontier.FULL)
    check(len(proposals)==8, "Missing trial")
    return proposals


def evaluate(root, selections):
    summary=read(root/"summary.json")
    check(file_sha(root/"decisions.json")==summary["decisions_sha256"],"Decision drift")
    rows=read(root/"decisions.json")
    details=[]
    for d,sel in sorted(selections.items()):
        panel={r["policy"]:r for r in rows if r["dataset"]==d}
        matches=[r for r in panel.values() if r["index"]==sel["index"]]
        check(set(panel)==set(rules.POLICIES) and
              all(r["search_seed"]==sel["seed"] for r in panel.values()),"Unpaired panel")
        check(all(r["lr"]==sel["lr"] and r["validation"]==sel["validation"]
                  and r["deploy_seed"]!=sel["seed"] for r in matches),"Wrong rate or seed")
        outcomes={(r["deploy_seed"],r["test"],r["deploy_s"]) for r in matches}
        check(len(outcomes)<=1, "Deployment disagreement")
        seed,test,sec = outcomes.pop() if outcomes else (None,None,None)
        details.append(dict(dataset=d,**sel,matched_fixed_blend=sel["index"]==panel["slate_blend50"]["index"],
                            matched_adaptive_blend=sel["index"]==panel["blend50"]["index"],
                            deploy_seed=seed,test=test,deploy_s=sec,
                            reference_tests={p:panel[p]["test"] for p in ("blend50","slate_blend50","grid","qwen")}))
    return details


def aggregate(rows):
    complete=all(r["test"] is not None for r in rows)
    avg=lambda key:fmean(r[key] for r in rows)
    return dict(contexts=len(rows),matched_fixed=sum(r["matched_fixed_blend"] for r in rows),
                matched_adaptive=sum(r["matched_adaptive_blend"] for r in rows),
                missing=[r["dataset"] for r in rows if r["test"] is None],
                test=avg("test") if complete else None,mean_fit_seconds=avg("fit_seconds"),
                fit_plus_deploy_usd=(avg("fit_seconds")+avg("deploy_s"))*search.USD_PER_SECOND if complete else None,
                reference_test={k:fmean(r["reference_tests"][k] for r in rows) for k in rows[0]["reference_tests"]},
                rows=rows)


def analyze(base):
    plans={n:choose(base/n) for n in frontier.STUDIES}
    groups={n:evaluate(base/n,s) for n,s in plans.items()}
    return dict(scope="Post-hoc. Fixed menu, ten full search fits, no Qwen or prefixes. "
                      "Estimated charges exclude trivial CPU selection. Shared fresh deployments only. "
                      "The larger models reuse the first two discovery books.",
                discovery=aggregate(groups["pair0"]+groups["pair1"]),
                remaining=aggregate(groups["pair2"]),scale=aggregate(groups["scale"]),
                pooled=aggregate(groups["pair0"]+groups["pair1"]+groups["pair2"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    write_json(args.output,analyze(args.base))
