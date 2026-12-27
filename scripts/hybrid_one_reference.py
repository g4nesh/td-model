"""Retrospective transfer with one completed 1,600-step run per model and schedule.

Fix the moderate .001093 learning rate and the first seed. Withhold the entire
donor rate, including its other seed, from the comparison. Never select a rate
or a donor based on performance. The same six references serve both horizons.
"""
import argparse
from pathlib import Path

import numpy as np

from scripts import hybrid_results as metric
from tdmodel import hybrid_study, double_collect
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha, write_json

DONOR_RATE=hybrid_study.RATES[3]
CONTROLS=("hybrid_primary","recipe_1600","reference_decay","reference_offset","frozen_20","pca")
ADJUST=("hybrid_primary","reference_decay","recipe_1600")
STEPS=np.arange(5.,21.)


def choose(rows):
    selected={}
    for r in rows:
        if r["lr"]!=DONOR_RATE or r["seed"]!=154030:
            continue
        key=r["architecture"],r["schedule"]
        check(key not in selected,"Duplicate reference")
        selected[key]=r
    check(len(selected)==6,"Expected one reference per architecture and schedule")
    return selected


def correct(donor, donor_predictions, visible, base, horizon):
    """The only completed curve available here belongs to one reference."""
    check(horizon in (1600,3200) and set(visible)==hybrid_study.VISIBLE,"Expected one prefix")
    check(all(donor[k]==visible[k] for k in ("architecture","schedule")),"Wrong donor")
    check(visible["lr"]!=DONOR_RATE and donor["lr"]==DONOR_RATE and donor["seed"]==154030,"Donor overlap or drift")
    y=metric.vector(donor["loss"],21,"donor",True)
    last=metric.vector(visible["loss"],5,"prefix",True)[4]
    out={m:metric.vector(base[m],16,m,True) for m in CONTROLS}
    for m in ADJUST:
        residual=y[5:]-metric.vector(donor_predictions[m],16,m,True)
        out["correct_"+m]=out[m]+residual
    # Equal progress vs equal elapsed steps. In the latter case there is no
    # observed donor past step 1600, so keep its estimated bias constant.
    out["donor_gain"]=last+y[5:]-y[4]
    donor_gap=y[5:]-donor_predictions["recipe_1600"]
    ratio=horizon//1600
    if ratio==2:
        out["doubled_lr_clock"]=metric.vector(base["doubled_lr_clock"],16,"clock",True)
        gap=np.interp(2*STEPS,STEPS,donor_gap)
        out["correct_clock"]=out["doubled_lr_clock"]+gap-donor_gap[3]*4/STEPS
    # Learn how much of the reference gain is realized. With little donor
    # movement, shrink the multiplier toward 1. No target curve enters the fit.
    source_drop=donor["loss"][4]-np.asarray(donor_predictions["reference_offset"])
    actual_drop=y[4]-y[5:]
    factor=np.clip((source_drop*actual_drop+.05**2)/(source_drop**2+.05**2),.25,2.)
    out["scale_gain"]=last-factor*(last-out["reference_offset"])
    return {name:np.maximum(0.,arr).tolist() for name,arr in out.items()}


def run(root,long,report,dest):
    check(read(report/"audit.json")["status"]=="passed","Need parent audit")
    stats=read(report/"metrics.json")
    double=read(report/"double.json")
    check(double["audit"]["status"]=="passed","Need long audit")
    def outcome(folder,meta,binding):
        path=folder/"targets"/(binding["run_id"]+".json")
        check(file_sha(path)==meta["provenance"]["target_sha256"][binding["run_id"]],"Outcome changed")
        return read(path)
    def seal(folder,binding):
        return read(folder/"locks"/(binding["run_id"]+"-"+str(binding["steps"]//5)+".json"))
    sources=choose(hybrid_study.design("targets"))
    donors={k:outcome(root,stats,r) for k,r in sources.items()}
    records=[]
    summary=dict(status="Exploratory offline calibration using one 1600-step donor per schedule and architecture",
                 donor_rate=DONOR_RATE,donor_ids=sorted(r["run_id"] for r in donors.values()),
                 additional_steps_per_cell=1600,additional_steps_all_cells=9600,
                 selection="Fixed seed 154030 and rate index 3. Exclude both seeds at this rate.",
                 source_sha256=file_sha(Path(__file__)),horizons={})
    for folder,horizon,meta,bindings in ((root,1600,stats,hybrid_study.design("targets")),
                                         (long,3200,double,double_collect.design())):
        panel=[b for b in bindings if b["lr"]!=DONOR_RATE]
        check(len(panel)==(60 if horizon==1600 else 24),"Incomplete panel")
        issued={}
        for b in panel:
            donor=donors[b["architecture"],b["schedule"]]
            shown=seal(folder,b)
            pred=correct(donor,seal(root,donor)["forecasts"],shown["visible"],shown["forecasts"],horizon)
            for name,values in pred.items():
                issued[b["run_id"],name]=np.array(values)
            records.append(dict(steps=horizon,run_id=b["run_id"],donor=donor["run_id"],forecasts=pred))
        rows=[outcome(folder,meta,b) for b in panel]
        for r in rows+list(donors.values()):
            source=folder if r["steps"]==horizon else root
            path=source/"locks"/(r["run_id"]+"-"+str(r["steps"]//5)+".json")
            check(file_sha(path)==r["seal"]["sha256"],"Changed seal")
        result={}
        for scope in ("gru","lstm","tcn","unseen"):
            group=[r for r in rows if metric.in_scope(r,scope)]
            result[scope]={}
            for m in sorted(pred):
                values=np.array([issued[r["run_id"],m] for r in group])
                truth=np.array([r["loss"][5:] for r in group])
                s=metric.score(values,truth)
                error=np.abs(values-truth).mean(1)
                result[scope][m]={k:s[k] for k in ("runs","trajectory_mae","late_mae","endpoint_mae","relative_perplexity_5pct")}
                result[scope][m]["trajectory_mae_by_rate"]={str(lr):float(np.mean([v for r,v in zip(group,error) if r["lr"]==lr])) for lr in sorted({r["lr"] for r in group})}
        summary["horizons"][str(horizon)]=result
    dest.mkdir(parents=True)
    write_json(dest/"one-predictions.json",records)
    summary["prediction_sha256"]=file_sha(dest/"one-predictions.json")
    write_json(dest/"one.json",summary)
    return dict(runs=len(records),donor_runs=len(donors))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","long","report","dest"):parser.add_argument(name,type=Path)
    print(run(**vars(parser.parse_args())))
