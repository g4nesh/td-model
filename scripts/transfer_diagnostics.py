"""Secondary generalization-gap audit, sensitivity and interactive replay."""
from pathlib import Path
from statistics import mean
import sys

from scripts.transfer_audit import GATE
from scripts.transfer_dashboard import render
from scripts.transfer_gap import compare
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json
from tdmodel.transfer_metrics import WEIGHTS


def generalization(root,data):
    panels=data["issued"]["panels"]
    check(file_sha(root/"gate.json")==GATE,"Wrong study")
    runs={}
    for i,y in data["truth"].items():
        x=read(root/"gap"/(i+".json"))
        a,b=x["prefix"],x["final"]
        check(x["gate"]==GATE and x["run_id"]==i and x["code"]==file_sha("scripts/transfer_gap.py")
              and x["delta"]==compare(a,b) and a["primary"]==y[4] and b["primary"]==y[-1] and
              b["validation"]==data["dense"][i],"Different diagnostics")
        for stage,row in (("prefix",a),("final",b)):
            check(row["checkpoint_sha256"]==read(root/stage/(i+".json"))["checkpoint_sha256"],"Model drift")
        runs[i]=x
    groups={}
    for p,ids in {**panels,"all":list(runs)}.items():
        groups[p]={k:{f:mean(runs[i][k][f] for i in ids)
                      for f in (("training_gain","validation_gain","gap_increase","primary_gain") if k=="delta"
                                else ("train","validation","gap","primary"))} for k in ("prefix","final","delta")}
        groups[p]["growing_gap"]=sum(runs[i]["delta"]["gap_increase"]>0 for i in ids)
        groups[p]["worsening_validation"]=sum(runs[i]["delta"]["validation_gain"]<0 for i in ids)
        groups[p]["predicted_gain"]=mean(data["truth"][i][4]-data["issued"]["predictions"]["blend_half"][i][-1] for i in ids)
        groups[p]["optimistic"]=sum(data["issued"]["predictions"]["blend_half"][i][-1]<data["truth"][i][-1] for i in ids)
    return dict(scope="Post-hoc descriptive. Train is 65,536 uniformly spaced byte targets in eval mode. "
                "Validation covers every complete non-overlapping chunk. No test data.",groups=groups,runs=runs)


def sensitivity(scores):
    policies=scores["policies"]
    results={}
    for setting in WEIGHTS:
        by_rule={}
        for name,s in policies.items():
            panel=s["per_panel"]
            values={p:r["tradeoff_scores"][setting]["value"] for p,r in panel.items()}
            if any(v is None for v in values.values()):
                continue
            by_rule[name]=dict(mean=mean(values.values()),omit={p:mean(v for q,v in values.items() if p!=q)
                                                                for p in values})
        def best(select):
            low=min(map(select,by_rule.values()))
            return dict(score=low,policies=[n for n,r in by_rule.items() if abs(select(r)-low)<1e-12])
        results[setting]=dict(all=best(lambda r:r["mean"]),omit={p:best(lambda r:r["omit"][p]) for p in "ABCD"})
    return results


def dashboard(report,data):
    page=render(data["issued"],data["truth"],read(report/"search.json"),data["dense"],data["llm"])
    with (report/"replay.html").open("x") as stream:
        stream.write(page)


if __name__=="__main__":
    report=Path(sys.argv[1])
    data=read(report/"replay-data.json")
    if len(sys.argv)==3:
        g=generalization(Path(sys.argv[2]),data)
        write_json(report/"gap.json",g)
        write_json(report/"sensitivity.json",sensitivity(read(report/"search.json")))
    dashboard(report,data)
