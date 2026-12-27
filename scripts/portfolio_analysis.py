"""Compare candidate selectors, staged racing, and recipe transfer on frozen traces."""
from itertools import combinations
from statistics import mean
from pathlib import Path
import sys
import numpy as np

from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import write_json
from tdmodel import rate_portfolio as rp


def aggregate(records):
    return {k:mean(row[k] for row in records) for k in records[0]}


def race(ids, curves, stages):
    """Only survivors reveal later losses. Charge increments on every active rate."""
    remain = list(ids)
    previous = ticks = 0
    for tick, k in stages:
        check(previous < tick < 20 and 1 <= k < len(remain),"Bad promotion")
        ticks += (tick-previous)*len(remain)
        remain = sorted(remain,key=lambda i:curves[i]["validation"][tick])[:k]
        previous = tick
    return remain, (ticks+(20-previous)*len(remain))/80


def outcome(ids, keep, curves, fraction):
    v = {i:curves[i]["validation"][-1] for i in ids}
    t = {i:curves[i]["test"] for i in ids}
    winner = min(ids,key=v.get)
    deploy = min(keep,key=v.get)
    return dict(validation=v[deploy], regret=v[deploy]-v[winner], retained=int(v[deploy]==v[winner]),
                test=t[deploy], test_difference=t[deploy]-t[winner], test_regret=t[deploy]-min(t.values()),
                test_retained=int(min(t[i] for i in keep)==min(t.values())),
                test_win=int(t[deploy]==min(t.values())), large=int(v[deploy]-v[winner]>.01),
                fraction=fraction)


def trials(plan, gate, curves):
    """Unit of observation is one matched four-rate menu, never an individual seed pair."""
    result = {}
    rows = plan["rows"]
    for p,ids in sorted(plan["panels"].items()):
        by_rate = sorted(ids,key=lambda i:rows[i]["lr"])
        r = rows[ids[0]]
        results = {}
        for k in (1,2):
            methods = results[str(k)] = {}
            for name,order in gate["rankings"].items():
                check(sorted(order[p])==sorted(ids),"Not a permutation")
                methods[name] = outcome(ids,order[p][:k],curves,(1+k)/5)
                if name in (*rp.STATIC,"three_case","reversal_metadata","grid_recipe","traj_recipe","traj_neighbors"):
                    methods["direct_"+name] = outcome(ids,order[p][:k],curves,k/4)
            methods["uniform"] = aggregate([outcome(ids,subset,curves,(1+k)/5)
                                           for subset in combinations(ids,k)])
            for tick in (1,2,3,4,6,8,10,12,15):
                keep,f = race(by_rate,curves,[(tick,k)])
                methods[f"validation_{5*tick}"] = outcome(ids,keep,curves,f)
            # Two exact matches to the 20% screen's 40/60% training budgets.
            for a in (1,2,3):
                b = (12-2*a) if k==1 else 8-a
                keep,f = race(by_rate,curves,[(a,k+1),(b,k)])
                check(f==(1+k)/5,"Racing budget drift")
                methods[f"race_{5*a}_{5*b}"] = outcome(ids,keep,curves,f)
            methods["exhaustive"] = outcome(ids,ids,curves,1.)
        result[p] = dict(settings=dict(dataset=r["dataset"],architecture=r["architecture"],steps=r["steps"],
                                      passes=r["steps"]*512/r["train_bytes"],seed=r["seed"]),
                         budgets=results)
    return result


def comparison(details, k, name, base, field="regret"):
    def cell(p):
        # E crosses both grids with the same matched seeds.
        return "E"+str(int(p[1:3])//2) if p.startswith("E") else p[:-1]
    cells = sorted(set(cell(p) for p in details))
    def delta(p):
        m = details[p]["budgets"][str(k)]
        return m[name][field]-m[base][field]
    d = np.array([mean(delta(p) for p in details if cell(p)==c) for c in cells])
    draws = np.random.default_rng(20261227).choice(d,size=(10000,len(cells))).mean(axis=1)
    return dict(method=name,baseline=base,finish=k,metric=field,difference=float(d.mean()),
                cells=len(cells),interval=np.quantile(draws,[.025,.975]).tolist(),
                win=sum(delta(p)<0 for p in details),tie=sum(delta(p)==0 for p in details),
                loss=sum(delta(p)>0 for p in details))


def summarize(details):
    def summary(group):
        result = {}
        for k in ("1","2"):
            methods = [x["budgets"][k] for x in group]
            check(all(m.keys()==methods[0].keys() for m in methods),"Incomplete methods")
            result[k] = {m:aggregate([mth[m] for mth in methods]) for m in methods[0]}
        return result
    paired = []
    for k in (1,2):
        primary = "reversal_split" if k==2 else "reversal_no_reuse"
        for a,b in [(primary,m) for m in ("early","three_case","gap_ratio","race_10_30" if k==2 else "race_10_40")]+[
                ("rp_paired","rp_recipe"),("rp_local","rp_local_recipe"),("rp_local_hedge","rp_recipe_hedge"),
                ("rp_local","three_case"),("rp_local","early")]:
            for field in ("regret","test_difference"):
                paired.append(comparison(details,k,a,b,field))
    all_scores = summary(list(details.values()))
    h = all_scores["2"]
    return dict(n=len(details),metrics=all_scores,paired=paired,
                primary_pass=bool(h["reversal_split"]["regret"] < min(h[m]["regret"] for m in ("early","three_case"))
                                  and h["reversal_split"]["test_difference"]<=.005),
                subsets={f"{key}={v}":summary([x for x in details.values() if x["settings"][key]==v])
                         for key in ("dataset","architecture","passes","steps")
                         for v in sorted({x["settings"][key] for x in details.values()})})


def substitutions(plan,gate,curves):
    """A negative control. Reuse the same rank *positions* in the LR grid across matched runs."""
    rows = plan["rows"]
    result = {}
    for method in ("three_case","early","reversal_split","reversal_no_reuse","rp_paired","rp_local","rp_hedge"):
        records = {}
        for p,ids in plan["panels"].items():
            r = rows[ids[0]]
            def matched(q):
                other = rows[plan["panels"][q][0]]
                if {rows[i]["lr"] for i in ids} != {rows[i]["lr"] for i in plan["panels"][q]}:
                    return False
                return all(other[key]==r[key] for key in ("architecture","width","steps","train_bytes","schedule"))
            others = [q for q in plan["panels"] if matched(q) and q[-1]==p[-1] and q!=p]
            own = gate["rankings"][method][p]
            for source,qs in (("own",[p]),("seed",[p[:-1]+str(1-int(p[-1]))]),("corpus",others)):
                for q in qs:
                    rates = {rows[i]["lr"]:i for i in ids}
                    kept = [rates[rows[j]["lr"]] for j in gate["rankings"][method][q][:2]]
                    item = outcome(ids,kept,curves,.6)
                    item["same_pair"] = int(set(kept)==set(own[:2]))
                    records.setdefault(source,[]).append(item)
        result[method] = {s:dict(comparisons=len(l),**aggregate(l)) for s,l in records.items()}
    return result


def save(path,value):
    if path.exists():
        check(read(path)==value,"Preserve prior "+str(path))
    else:
        write_json(path,value)


def render(scores):
    lines = ["# Shortlist and deployment results", "",
             "Mean validation regret is relative to the final best of four. Signed test difference compares "
             "the validation-selected deployment against the exhaustive validation winner on held-out test text. "
             "Test regret compares against a diagnostic test oracle. Lower is better. Uniform shows the exact expectation. "
             "Budget is the share of full training targets. Direct controls skip all unused starts.", ""]
    for k,methods in scores["metrics"].items():
        lines.extend([f"## Finish {k}", "", "| Method | Budget | Validation regret | Winner kept | Test difference | Test regret |",
                      "|---|---:|---:|---:|---:|---:|"])
        for method,v in sorted(methods.items(),key=lambda pair:pair[1]["regret"]):
            lines.append(f"| {method} | {v['fraction']:.1%} | {v['regret']:.5f} | {v['retained']:.2%} | "
                         f"{v['test_difference']:+.5f} | {v['test_regret']:.5f} |")
        lines.append("")
    return "\n".join(lines)


def analyze(folder):
    plan,gate,curves = [read(folder/(name+".json")) for name in ("plan","gate","trajectories")]
    details = trials(plan,gate,curves)
    scores = summarize(details)
    save(folder/"scores.json",scores)
    save(folder/"substitutions.json",substitutions(plan,gate,curves))
    path = folder/"tables.md"
    if path.exists():
        check(path.read_text()==render(scores),"Previously generated table differs")
    else:
        path.write_text(render(scores))
    print(folder, "screening target met:",scores["primary_pass"])


if __name__=="__main__":
    for d in sys.argv[1:]:
        analyze(Path(d))
