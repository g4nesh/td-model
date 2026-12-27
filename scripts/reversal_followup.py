"""Outcome-informed sanity checks, defined AFTER the reversal experiment. No independent validation."""
from itertools import combinations
from pathlib import Path
from statistics import mean
import sys

from tdmodel.horizon_metrics import check,read
from tdmodel.trajectory_collect import write_json

RATES = (.00167, .0026, .0041, .0064)


def pair(arch, passes, by_arch=True):
    """Candidate for a future study only. Its apparent fit here is in-sample."""
    check(passes in (5,20) and arch in ("causal_mixer","ema_ssm"), "Outside exploratory support")
    if passes == 5:
        return RATES[2:]
    if not by_arch:
        return (RATES[0],RATES[2])
    return RATES[1:3] if arch=="causal_mixer" else RATES[:2]


def evaluate(plan,gate,curves):
    rows=plan["rows"]
    def probe(i):
        return curves[i]["validation"][-1]
    def dense(i):
        return curves[i]["dense"]
    def summarize(policy):
        records=[]
        misses=[]
        for p,ids in plan["panels"].items():
            row=rows[ids[0]]
            passes=512*row["steps"]//row["train_bytes"]
            if policy in ("exposure","reversal_split"):
                keep=gate["rankings"][policy][p][:2]
            elif policy=="all":
                keep=ids
            else:
                rates=policy if type(policy)==tuple else pair(row["architecture"],passes,policy=="by_architecture")
                keep=[i for i in ids if rows[i]["lr"] in rates]
            check(len(set(keep))==(4 if policy=="all" else 2) and set(keep)<=set(ids),"Shortlist size")
            deploy=min(keep,key=probe)
            best=min(ids,key=probe)
            d=min(map(dense,ids))
            if probe(deploy)>probe(best):
                misses.append(p)
            records.append((probe(deploy)-probe(best), min(map(dense,keep))-d, dense(deploy)-d))
        return dict(probe_winners=sum(a==0 for a,b,c in records), missed=misses,
                    mean_probe_regret=mean(a for a,b,c in records),
                    dense_winner_included=sum(b==0 for a,b,c in records),
                    dense_winner_deployed=sum(c==0 for a,b,c in records),
                    dense_regret=mean(c for a,b,c in records))
    return dict(status="Retrospective diagnostic only. Both new rules were chosen after seeing this grid.",
                budget="Split and matched exposure use 60% of full training. Direct pairs use 50%. "
                       "Dense reuses validation text. Deploy using only the fixed validation probe.",
                controls={m:summarize(m) for m in ("all","exposure","reversal_split","by_passes","by_architecture")},
                fixed=[dict(rates=list(r),**summarize(r)) for r in combinations(RATES,2)])


if __name__=="__main__":
    folder=Path(sys.argv[1])
    load=lambda name:read(folder/(name+".json"))
    check(load("audit")["status"]=="passed","Require verified inputs")
    result=evaluate(load("plan"),load("gate"),load("trajectories"))
    path=folder/"followup.json"
    if path.exists():
        check(read(path)==result,"Preserve earlier results")
    else:
        write_json(path,result)
