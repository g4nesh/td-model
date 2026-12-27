"""Retrospective analysis of the alignment limit, using sealed visible inputs only.

The grid was specified after seeing saturation on all eight 3200-step TCNs.
The original runs remain the only prospective evidence. Predictions, fitted
shifts and paired errors are embedded in the inspectable JSON report.
"""
import argparse
from pathlib import Path
import numpy as np

from tdmodel.double_collect import frozen
from tdmodel.hybrid_study import DONORS
from tdmodel.horizon_metrics import read,check
from tdmodel.trajectory_collect import file_sha,write_json
from scripts.double_results import paired
from scripts.hybrid_results import in_scope,score,vector

# Width in fractions of one 5% query interval. The original limit is 16/8.
LIMITS=(0,4,8,12,16,20,24,28)


def candidates(means,lr,schedule,loss):
    y=vector(loss,5,"Prefix",True)
    check(DONORS[0]<=lr<=DONORS[-1],"Outside support")
    rows=sorted((m for m in means if m["schedule"]==schedule),key=lambda m:m["lr"])
    check(tuple(r["lr"] for r in rows)==DONORS,"Missing rates")
    grid=np.unique(np.r_[np.linspace(np.log(DONORS[0]),np.log(DONORS[-1]),65),np.log(lr)])
    data=np.asarray([r["loss"] for r in rows])
    curves=np.array([np.interp(grid,np.log(DONORS),col) for col in data.T]).T
    shifts=np.arange(-max(LIMITS),max(LIMITS)+1)/8.
    ticks=np.arange(21.)
    x=ticks+shifts[:,None]*np.minimum(ticks/4.,(20.-ticks)/16.)
    check((np.diff(x)>0).all(),"Clock must be monotone")
    family=np.array([np.interp(x,ticks,c) for c in curves])
    distance=((family[:,:,2:5]-y[2:])**2)@np.array([.15,.30,.55])
    objective=distance+(.05*(grid[:,None]-np.log(lr)))**2+(.035*shifts)**2
    result={}
    for limit in LIMITS:
        i,j=np.unravel_index(np.where(abs(shifts)<=limit/8.,objective,np.inf).argmin(),objective.shape)
        curve=family[i,j]
        result[limit]=dict(effective_lr=float(np.exp(grid[i])),shift_eighths=int(8*shifts[j]),
                           prediction=np.maximum(0.,y[-1]+(curve[5:]-curve[4])).tolist())
    return result


def run(root,long,report):
    model,_=frozen(root)
    progress=read(root.with_name(root.name+"-progress")/"progress-predictions.json")
    check(read(report/"audit.json")["status"]==read(report/"double.json")["audit"]["status"]=="passed","Audit required")
    result=dict(status="Retrospective sensitivity after inspecting doubled trajectories, no fresh confirmation",
                limit_units="Eighths of one 5% query interval, symmetric. Original value 16 equals 10% of training length.",
                source_sha256=file_sha(Path(__file__)),horizons={})
    for base,steps,meta in [(root,1600,"metrics"),(long,3200,"double")]:
        summary=read(report/(meta+".json"))
        rows=read(base/"plan.json")["targets"]
        forecasts={}
        for r in rows:
            rid=r["run_id"]
            prefix=read(base/"locks"/f"{rid}-{steps//5}.json")
            x=prefix["visible"]
            variants=candidates(model["means"],x["lr"],x["schedule"],x["loss"])
            original=prefix["forecasts"] if steps==3200 else progress["predictions"][rid]["forecast"]
            np.testing.assert_allclose(variants[16]["prediction"],original["joint_offset"],atol=1e-10,rtol=0)
            np.testing.assert_allclose(variants[0]["prediction"],original["effective_rate_offset"],atol=1e-10,rtol=0)
            forecasts[rid]=variants
        truth={}
        for r in rows:
            rid=r["run_id"]
            path=base/"targets"/(rid+".json")
            check(file_sha(path)==summary["provenance"]["target_sha256"][rid],"Outcome mismatch")
            outcome=read(path)
            check(file_sha(base/"locks"/f"{rid}-{steps//5}.json")==outcome["seal"]["sha256"],"Prefix mismatch")
            truth[rid]=outcome["loss"][5:]
        tables={}
        for sc in ("gru","lstm","tcn","unseen"):
            group=[r for r in rows if in_scope(r,sc)]
            ids=[r["run_id"] for r in group]
            tables[sc]={}
            for k in LIMITS:
                scores=score([forecasts[r][k]["prediction"] for r in ids],[truth[r] for r in ids])
                tables[sc][k]=dict(steps_limit=steps*k//160,
                    hits_at_limit=sum(abs(forecasts[r][k]["shift_eighths"])==k for r in ids) if k else None,
                    **{key:v for key,v in scores.items() if not key.startswith("per_query")})
        analysis=dict(tables=tables,forecasts=forecasts)
        if steps==3200:
            rates=sorted({r['lr'] for r in rows})
            gains=[]
            for lr in rates:
                ids=[r['run_id'] for r in rows if r['lr']==lr and in_scope(r,"unseen")]
                def error(name):
                    return float(np.mean([np.abs(np.subtract(read(base/"locks"/(rid+"-640.json"))["forecasts"][name],truth[rid])) for rid in ids]))
                gains.append(error("reference_decay")-error("joint_offset"))
            analysis["joint_vs_decay_unseen"]=dict(rates=rates,**paired(gains))
        result["horizons"][str(steps)]=analysis
    write_json(report/"shift-sensitivity.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","long","report"):parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
