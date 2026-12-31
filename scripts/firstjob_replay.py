"""Validation-only sensitivity study. All alternative starts reuse the same traces.

Run after the prospective search. For each possible pilot work, truncate the
six-fit panel at a common cap (or the original patience stop), rank by raw
or best available averaged validation, then finish just the chosen rate.
Each later job trains that rate with full patience. Always deploy the best
available checkpoint of the chosen rate, including averages. Charge resumed
steps exactly once. No timing, scores or test-loss imputation.
"""
from collections import Counter
import json
from statistics import fmean

from scripts.average_replay import table
from scripts.firstjob_queue import ROOT, cases
from scripts.firstjob_report import OUT
from tdmodel.horizon_metrics import check, read, sha


def early_choice(panel, cap, averaged):
    check(cap in range(5,101,5), "Not a probe")
    choices, charged = [], {}
    for name, r in panel["receipts"].items():
        i = int(name)
        values = r["validation"][1:cap//5+1]
        check(values, "No paid data")
        charged[i] = len(values)*163840
        for j, value in enumerate(values,1):
            choices.append((value,i))
            if averaged:
                for n in range(2,min(3,j)+1):
                    choices.append((panel["extra"][f"{i}-{5*j}-{n}"],i))
    check(set(charged)==set(range(6)), "Pilot is incomplete")
    choice = min(choices)[1]
    # Full training of this rate is charged for every job, including the pilot.
    return choice, sum(charged.values()) - charged[choice]


def analyze(records, fixed):
    check(len(records)==len(fixed)>0, "Unpaired data")
    trials = [{r["averaged"][1]:r for r in table(record).values()} for record in records]
    winners = [min(t[i]["averaged"] for i in t) for t in trials]
    totals = {i:sum(t[i]["targets"] for t in trials) for i in range(6)}
    result = []
    for averaged in (False, True):
        for cap in (10,20,30,40,50,60,80,100):
            starts = [early_choice(panel,cap,averaged) for panel in records]
            budgets = [totals[i]+extra for i,extra in starts]
            errors = [[t[i]["averaged"][0]-w[0] for t,w in zip(trials,winners)] for i,_ in starts]
            same = [sum(i==w[1] for w in winners) for i,_ in starts]
            if cap == 100 and averaged:
                check(all(i == w[1] for (i,_),w in zip(starts,winners)), "Full pilot drift")
            result.append(dict(cap=cap, ranking="averaged" if averaged else "raw",
                               choices=dict(Counter(i for i,_ in starts)), starts=len(starts),
                               exact_panels=same.count(len(trials)), same_min=min(same), same_max=max(same),
                               mean_validation_excess=fmean(map(fmean,errors)), worst_validation_excess=max(map(max,errors)),
                               min_saving_vs_pair=1-max(budgets)/sum(fixed), max_saving_vs_pair=1-min(budgets)/sum(fixed),
                               exact_and_half=sum(x==len(trials) and 2*y<=sum(fixed) for x,y in zip(same,budgets)),
                               first=dict(choice=starts[0][0],same=same[0],targets=budgets[0],
                                          saving_vs_pair=1-budgets[0]/sum(fixed))))
    return dict(validation_winners=dict(Counter(w[1] for w in winners)), jobs=len(trials),
                fixed_targets=sum(fixed), diagnostics=result)


def run():
    check(sha(ROOT/"sealed.json")==read(ROOT/"verified.json")["sealed"], "Unverified panel")
    files = read(ROOT/"sealed.json")["files"]
    out = dict(scope="Exploratory. Validation and training targets only. Alternative orders overlap. "
                     "Exact means same rate, hence same checkpoint under deterministic continuation. "
                     "No new measured seconds or test losses.", campaigns={})
    for label, n in (("main",24),("stress",read(ROOT/"completion.json")["stress"])):
        if not n:
            continue
        records, fixed = [], []
        for c in cases(label)[:n]:
            def record(name):
                p = f"picks/{c['key']}/{name}.json"
                check(sha(ROOT/p)==files[p], "Unsigned record")
                return read(ROOT/p)
            records.append(record("wide6"))
            fixed.append(sum(d["targets"] for d in record("fixed2")["receipts"].values()))
        out["campaigns"][label] = analyze(records,fixed)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"pilot-sensitivity.json").write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
