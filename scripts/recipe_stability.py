"""A second evaluation of every frozen finalist, with new initialization and batches."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import recipe_results as results, recipe_verify as verify, recipe_plan as plan
from tdmodel.horizon_metrics import check, read, sha


def repeat(rows):
    seen, planned = set(), []
    for r in rows:
        check(r["test"] is True and r["id"] not in seen, "Expected unique test jobs")
        seen.add(r["id"])
        planned.append(dict(r, id=r["id"]+"-R", option=r["option"]+"R", seed=r["seed"]+100000))
    return planned


def summarize(items):
    """Average within each book before resampling the studies, never pool seeds as books."""
    groups = defaultdict(list)
    for r in items:
        groups[r["book"]].append(r)
    deltas = [mean(r["difference"] for r in group) for group in groups.values()]
    n = len(groups)
    ids = np.random.default_rng(results.SEED).integers(n, size=(results.DRAWS, n))
    ci = np.quantile(np.asarray(deltas)[ids].mean(axis=1), [.025, .975]).tolist()
    def avg(k):
        return mean(mean(x[k] for x in rows) for rows in groups.values())
    return dict(books=n, mean_test=avg("loss"), repeat_test=avg("second"),
                qwen_test=avg("qwen"), delta=mean(deltas), ci95=ci,
                first_delta=avg("first_delta"), repeat_delta=avg("second_delta"),
                changed=sum(r["changed"] for r in items),
                wins=sum(x < 0 for x in deltas), ties=deltas.count(0), losses=sum(x > 0 for x in deltas))


def report(root, out):
    books = verify._books(root)
    source = {name: sha(verify.ROOT/name) for name in verify.train.SOURCES}
    trials, physical = {}, {}
    for kind in ("bank","refit","drafts","extra","repeat"):
        rows = read(root/f"{kind}.json")
        receipts, _ = verify._training(root, kind, rows, books, source)
        physical[kind] = results.audit(root, kind, receipts)
        check(not trials.keys() & receipts.keys(), "Repeated job ID")
        trials.update(receipts)
    check(read(root/"repeat.json") == repeat(read(root/"refit.json")+read(root/"extra.json")),
          "Changed selection during repeat")
    picks = read(root/"picks.json")
    more = read(root/"extra_picks.json")
    rows, issued, refitted, changes = [], [], set(), defaultdict(Counter)
    for book in plan.BOOKS:
        for i in (0, 1):
            base = plan.plan(book,i)[0]
            task = base["task"]
            doc = read(root/"revisions"/(task+".json"))
            issued.append(doc["issued_ns"])
            for k, arm in doc["arms"].items():
                changes[k]["new_rate"] += int(arm["new_rate"])
            for experiment, arms in (picks[task] | more[task]).items():
                ref = arms["qwen"]["fit"]
                q1, q2 = [trials[k]["test"] for k in (ref, ref+"-R")]
                for arm, record in arms.items():
                    rid = record["fit"]
                    refitted.add(rid)
                    a, b = trials[rid], trials[rid+"-R"]
                    first, second = a["test"], b["test"]
                    check(a["row"]["task"] == b["row"]["task"] == task
                          and a["row"]["seed"] == base["seed"]+100000
                          and results.settings(a["row"]) == record["settings"]
                          and a["data_sha256"] == b["data_sha256"], "Mismatched fit")
                    rows.append(dict(book=book, task=task, architecture=base["architecture"],
                                     reuse="high" if i == 0 else "low", experiment=experiment, arm=arm,
                                     fit=rid, changed=int(rid!=ref), first=first, second=second,
                                     qwen_first=q1, qwen_second=q2, first_delta=first-q1,
                                     second_delta=second-q2, loss=(first+second)/2, qwen=(q1+q2)/2,
                                     difference=((first-q1)+(second-q2))/2))
    check(max(issued) < min(trials[k]["start_ns"] for k in refitted)
          and len(refitted) == physical["repeat"]["completed"], "Incomplete or premature test")
    panels = {}
    for name in ("all", "gelu","swiglu","high","low"):
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if name in ("all",r["architecture"],r["reuse"]):
                groups[r["experiment"]][r["arm"]].append(r)
        panels[name] = {exp:{k:summarize(v) for k,v in g.items()} for exp,g in groups.items()}
    out.mkdir(parents=True,exist_ok=True)
    plan.save(out/"stability.json", dict(panels=panels, physical=physical, changes=changes,
              draws=results.DRAWS, unit="book", seeds_per_finalist=2,
              search_seeds_per_task=1, unit_loss="nats/byte"))
    ledger = out/"stability.csv"
    body = results.table(rows)
    if ledger.exists():
        check(ledger.read_bytes() == body, "Changed ledger")
    else:
        with ledger.open("xb") as f:
            f.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan","report"))
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path,nargs="?")
    args = parser.parse_args()
    if args.action == "plan":
        jobs = repeat(read(args.root/"refit.json")+read(args.root/"extra.json"))
        plan.save(args.root/"repeat.json",jobs)
        print(len(jobs), "fresh repeats")
    else:
        if not args.out:
            parser.error("supply report directory")
        report(args.root, args.out)
