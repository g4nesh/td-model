"""Supplementary descriptive checks on the frozen forecasts. No fitted parameters or new rankings."""
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean
import sys

from scripts.reversal_onset import onset
from tdmodel.horizon_metrics import check, read
from tdmodel.reversal import is_reversal, METHODS, MARGIN
from tdmodel.trajectory_collect import write_json


def paired_signal(rows, labels, predictions):
    """Among seed pairs where exactly one run crosses the threshold, was it scored higher?"""
    cells = defaultdict(list)
    for i,r in rows.items():
        key = tuple(r[k] for k in ("dataset","architecture","train_bytes","steps","lr","schedule"))
        cells[key].append(i)
    check(all(len(g) == 2 and rows[g[0]]["seed"] != rows[g[1]]["seed"] for g in cells.values()),
          "Unmatched seeds")
    pairs = [(i,j) if labels[i] else (j,i) for i,j in cells.values() if labels[i] != labels[j]]
    results = {}
    for m in METHODS:
        deltas = [predictions[i][m]["risk"]-predictions[j][m]["risk"] for i,j in pairs]
        results[m] = dict(higher=sum(d>0 for d in deltas), equal=sum(d==0 for d in deltas),
                          lower=sum(d<0 for d in deltas))
    return dict(seed_pairs=len(cells), discordant=len(pairs), methods=results)


def diagnostics(plan, gate, curves):
    rows = plan["rows"]
    rankings = gate["rankings"]
    predictions = gate["predictions"]
    final = {i:v["validation"][-1] for i,v in curves.items()}
    cuts = {i:v["validation"][4] for i,v in curves.items()}
    event = {i:is_reversal(v["train"][4], cuts[i], v["train"][-1], final[i]) for i,v in curves.items()}
    signatures = {i:rows[i]["architecture"]=="ema_ssm" and
                  rows[i]["steps"]*512==20*rows[i]["train_bytes"] and rows[i]["lr"]>=.0026 for i in rows}
    alerts = {i:e["reversal"]["risk"]>=.5 for i,e in predictions.items()}
    switches = {m:Counter() for m in rankings}
    panels, groups = {}, defaultdict(list)
    for p, ids in plan["panels"].items():
        first = rankings["early"][p][0]
        winner = min(ids,key=final.get)
        row = rows[first]
        passes = row["steps"]*512//row["train_bytes"]
        for i in ids:
            groups[(passes,rows[i]["lr"])].append(i)
        margin = final[first]-final[winner]
        top = rankings["reversal"][p][0]
        panels[p] = dict(early=first,winner=winner,pick=top,early_regret=margin,
                         leader_event=event[first],regret=final[top]-final[winner],
                         improved_over_early=final[first]-final[top])
        for policy, order in rankings.items():
            choice = order[p][0]
            counts = switches[policy]
            counts["changed"] += int(choice != first)
            counts["improved"] += int(final[choice]<final[first])
            counts["harmed"] += int(final[choice]>final[first])
            counts["swapped_when_needed"] += int(choice != first and margin>MARGIN)
            counts["fixed_large_loss"] += int(margin>MARGIN and final[choice] <= final[winner]+MARGIN)
            counts["introduced_large_loss"] += int(margin<=MARGIN and final[choice]>final[winner]+MARGIN)
            counts["picked_overfit"] += int(event[choice])
            counts["picked_largest"] += int(rows[choice]["lr"]==.0064)
            counts["same_pick_as_primary"] += int(choice==top)
            counts["same_pair_as_primary"] += int(set(order[p][:2])==set(rankings["reversal"][p][:2]))
    grouped = []
    for (passes,lr),ids in sorted(groups.items()):
        grouped.append(dict(passes=passes,lr=lr,n=len(ids),early=mean(cuts[i] for i in ids),
                            final=mean(final[i] for i in ids), events=sum(event[i] for i in ids),
                            alerts=sum(alerts[i] for i in ids),
                            train_change=mean(curves[i]["train"][-1]-curves[i]["train"][4] for i in ids)))
    sustained = {i:onset(v["train"],v["validation"]) for i,v in curves.items()}
    # Forecast of event occurrence before seeing any of the fresh labels.
    base = 12/192
    return dict(by_rate=grouped, switches=switches, panels=panels,
                seed_signal=paired_signal(rows,event,predictions),
                overlap_leader_event_and_large_loss=sum(x["leader_event"] and x["early_regret"]>MARGIN
                                                        for x in panels.values()),
                fixed_rule_matches=sum(alerts[i]==signatures[i] for i in rows),
                forecast_alerts=sum(alerts.values()), historical_constant_brier=mean((base-y)**2 for y in event.values()),
                sustained_and_final=sum(event[i] and sustained[i] is not None for i in rows),
                conditional_warning_histogram=Counter(str(5*i) for i in sustained.values() if i is not None),
                description="Exploratory diagnostics. The equivalent alert rule was identified from sealed predictions. "
                            "Seed comparisons use two training seeds within a recipe pair. "
                            "A large loss exceeds 0.01 nats per byte over menu minimum.")


if __name__=="__main__":
    root=Path(sys.argv[1])
    load=lambda s:read(root/(s+".json"))
    check(load("audit")["status"]=="passed","Unverified results")
    result=diagnostics(load("plan"),load("gate"),load("trajectories"))
    votes = [read(root/"qwen"/(p+".json"))["records"] for p in load("plan")["panels"]]
    result["qwen"] = dict(argmax_letters=Counter(r["response"] for records in votes for r in records),
                          same_letter=sum(len({r["response"] for r in records})==1 for records in votes),
                          four_distinct=sum(len({r["query"]["ids"]["ABCD".index(r["response"])]
                                                 for r in records})==4 for records in votes))
    path=root/"diagnostics.json"
    if path.exists():
        check(read(path)==result,"Prior analysis differs")
    else:
        write_json(path,result)
