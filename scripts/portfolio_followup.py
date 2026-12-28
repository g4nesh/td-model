"""Budget-matched replays, follow-up tests, and audit summaries for the six series."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from scripts import portfolio_analysis as analysis
from tdmodel.horizon_metrics import check, read, sha

VOTES = ("guarded", "reversal_split", "rp_paired", "rp_relative", "rp_local_curves", "gap_ratio", "early")
DIRECT = ("three_case", "rp_recipe", "rp_local_recipe", "rp_recipe_hedge", "rp_high",
          "rp_fixed_12", "rp_fixed_13", "rp_fixed_14", "rp_fixed_23", "rp_fixed_24", "rp_fixed_34")
PRIMARY = {1: "rp_local", 2: "guarded"}


def allocation(plan, gate):
    """Assign 50% batch budgets from pre-suffix data. Equal counts per shared horizon."""
    batches = defaultdict(list)
    order = gate["rankings"]
    result = {}
    for menu, ids in plan["panels"].items():
        horizons = {plan["rows"][i]["steps"] for i in ids}
        check(len(horizons)==1 and len(ids)==4, "Unmatched menu")
        batches[(menu[0], horizons.pop())].append(menu)
        top = order["rp_local"][menu][0]
        result[menu] = dict(votes=sum(order[v][menu][0]==top for v in VOTES),
                            hash=sha256(menu.encode()).hexdigest())
    for group in batches.values():
        check(len(group)%2==0, "Odd batch size")
        for method in ("confidence", "hash_only"):
            def key(menu):
                r = result[menu]
                return (-r["votes"] if method=="confidence" else 0, r["hash"])
            for idx, menu in enumerate(sorted(group,key=key)):
                k = 1 if idx<len(group)//2 else 2
                result[menu][method] = order[PRIMARY[k]][menu][:k]
    return result


def setting(p):
    return "E"+str(int(p[1:3])//2) if p.startswith("E") else p[:-1]


def paired(details, left, right, metric="regret"):
    groups = defaultdict(list)
    deltas = []
    for p, methods in sorted(details.items()):
        d = methods[left][metric] - methods[right][metric]
        deltas.append(d)
        groups[setting(p)].append(d)
    x = np.array([mean(v) for v in groups.values()])
    draws = np.random.default_rng(6434).choice(x,(10000,len(x))).mean(axis=1)
    return dict(focal=left,control=right,metric=metric,menus=len(deltas),settings=len(groups),
                difference=mean(deltas),mean_across_settings=float(x.mean()),
                interval=np.quantile(draws,[.025,.975]).tolist(),
                better=sum(d<0 for d in deltas),same=sum(d==0 for d in deltas),worse=sum(d>0 for d in deltas))


def summary(details):
    keys = sorted(set.intersection(*(set(d) for d in details.values())))
    metrics = {k:analysis.aggregate([d[k] for d in details.values()]) for k in keys}
    comparisons = []
    for k, name in PRIMARY.items():
        for m in ("early","three_case","rp_local_recipe","reversal_split","gap_ratio",
                  "race_10_40" if k==1 else "race_10_30"):
            comparisons.append((f"{name}/{k}", f"{m}/{k}"))
    for other in ("hash_only","direct_three_case/2","direct_rp_local_recipe/2","direct_rp_recipe_hedge/2"):
        comparisons.append(("confidence", other))
    if "grid_local/1" in keys:
        comparisons.extend([("grid_local/1","rp_local/1"),("grid_guard/2","guarded/2")])
    report = dict(menus=len(details), settings=len({setting(p) for p in details}), metrics=metrics,
                  pairs=[paired(details,l,r,f) for l,r in comparisons for f in ("regret","test_difference")])
    # Descriptive only. Break-even in nats per exhaustive menu worth of training.
    report["tradeoffs"] = {}
    for name in ("rp_local/1", "guarded/2", "confidence", "hash_only", "direct_three_case/2",
                 "direct_rp_local_recipe/2", "reversal_split/2", "early/2"):
        m = metrics[name]
        report["tradeoffs"][name] = dict(vs_full=m["regret"]/(1-m["fraction"]),
                                        per_lambda={str(v):m["regret"]+v*m["fraction"]
                                                    for v in (0.,.005,.01,.02,.05,.1)})
    return report


def series(root, letter):
    folder = root/letter
    plan, gate, audit = (read(folder/(k+".json")) for k in ("plan","gate","audit"))
    check(audit["status"]=="passed" and audit["gate"]==sha(folder/"gate.json")
          and gate["plan"]==sha(folder/"plan.json") and gate["issued"]==sha(folder/"issued.json"), "Gate drift")
    choices = allocation(plan, gate)
    trajectories = read(folder/"trajectories.json")
    menus = analysis.trials(plan,gate,trajectories)
    details = {}
    for p, ids in plan["panels"].items():
        policies = details[p] = {}
        for k, options in menus[p]["budgets"].items():
            for method,rec in options.items():
                policies[f"{method}/{k}"] = rec
        for method in ("confidence","hash_only"):
            keep = choices[p][method]
            policies[method] = analysis.outcome(ids,keep,trajectories,(1+len(keep))/5)
    for method in ("confidence","hash_only"):
        used = sum(item[method]["fraction"]*menus[p]["settings"]["steps"] for p,item in details.items())
        check(np.isclose(used*2,sum(m["settings"]["steps"] for m in menus.values())), "Unbalanced allocation")
    stats = summary(details)
    stats["allocation"] = choices
    stats["audit"] = audit
    stats["sources"] = {k:sha(folder/(k+".json")) for k in ("gate","issued","plan","audit","trajectories")}
    if letter=="E":
        grid = {name:summary({p:d for p,d in details.items() if int(p[1:3])%2==idx})
                for idx,name in enumerate(("lower","upper"))}
        stats["grid"] = grid
        stats["grid_pass"] = {left:all(g["metrics"][left]["regret"]<g["metrics"][right]["regret"]
                                     and g["metrics"][left]["test_difference"]<=.005 for g in grid.values())
                              for left,right in (("grid_local/1","rp_local/1"),("grid_guard/2","guarded/2"))}
    return details, stats


def rollup(root):
    details, scores = {}, {}
    for letter in "ABCDE":
        details[letter],scores[letter] = series(root,letter)
    report = dict(series=scores, code_sha256=sha(Path(__file__)), protocol_sha256=sha(Path(__file__).with_suffix(".md")))
    for group in ("AB","CD","CDE","ABCD","ABCDE"):
        report[group] = summary({p:v for s in group for p,v in details[s].items()})
    # F has its own protocol. Keep all A–E pooled metrics untouched.
    _, last = series(root, "F")
    final = last["metrics"]
    reference = final["traj_progress/2"]
    last["progress_pass"] = bool(reference["regret"] < min(final[m]["regret"] for m in
        ("reversal_split/2","early/2","direct_rp_fixed_14/2")) and reference["test_difference"] <= .005)
    report["cross"] = last
    a = [row["audit"] for row in scores.values()]+[last["audit"]]
    totals = {k:sum(r[k] for r in a) for k in ("runs","training_targets","screen_targets",
            "training_wall_s","screen_wall_s","test_wall_s","query_s","test_targets")}
    totals["training_reduction"] = 1-(totals["screen_wall_s"]+totals["query_s"])/totals["training_wall_s"]
    totals["stage_wall_s"] = sum(totals[k] for k in ("training_wall_s","test_wall_s","query_s"))
    report["accounting"] = totals
    report["notes"] = [
        "A/B selected challengers. C/D introduce transfer challenges. E repeats grid shifts within setting.",
        "Intervals resample setting means. Series share texts and models. These are descriptive comparisons.",
        "Only reversal_split with two completions ran in its own timed suffix. Numerical choices share the same prefixes.",
        "Use regret + lambda times training fraction. Lambda values are illustrative. Overheads are separate.",
    ]
    analysis.save(root/"followup.json",report)
    return report


def score_joint_paths(root):
    """Supply the missing import without altering F's hashed collection source."""
    from unittest.mock import patch
    from scripts import portfolio_cross
    from tdmodel import portfolio_trajectory

    with patch.object(portfolio_cross, "pt", portfolio_trajectory, create=True):
        portfolio_cross.score_paths(root / "F")


if __name__=="__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--score-paths":
        score_joint_paths(Path(sys.argv[2]))
    elif len(sys.argv) == 2:
        print(rollup(Path(sys.argv[1]))["accounting"])
    else:
        raise SystemExit("Expected [--score-paths] REPORT_ROOT")
