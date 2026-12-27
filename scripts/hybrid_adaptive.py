"""An exploratory routing rule designed after the alignment sensitivity study.

Use a wide time range only if the run is already ahead of the best GRU
reference at halfway. Otherwise restrict movement. No architecture-specific
coefficients. The only evidence here is a retrospective replay.
"""
from pathlib import Path
import argparse

import numpy as np

from scripts.hybrid_shift_sensitivity import candidates
from scripts.hybrid_results import in_scope, score, vector
from tdmodel.double_collect import frozen
from tdmodel.horizon_metrics import read,check
from tdmodel.trajectory_collect import file_sha, write_json


def adaptive(means,lr,schedule,loss):
    """Inputs must be five NLL measurements, a known schedule and a peak LR."""
    y=vector(loss,5,"prefix",True)
    options=candidates(means,lr,schedule,loss)
    threshold=min(m["loss"][10] for m in means if m["schedule"]==schedule)
    cap=24 if y[-1]<threshold else 12
    return dict(halfway_threshold=threshold,limit_eighths=cap,**options[cap])


def run(root,long,report):
    means=frozen(root)[0]["means"]
    ablations=read(report/"shift-sensitivity.json")
    out=dict(status="Exploratory only. Designed on these outcomes after inspecting both cohorts.",
             selection="Use a 15% cap if the 20% loss is below every same-schedule donor mean at 50%, otherwise 7.5%.",
             sources={str(p.name):file_sha(p) for p in (Path(__file__),Path(__file__).with_name("hybrid_shift_sensitivity.py"),
                                                         report/"shift-sensitivity.json")},horizons={})
    for base,h,key in ((root,1600,"metrics"),(long,3200,"double")):
        records=read(base/"plan.json")["targets"]
        expected=read(report/(key+".json"))["provenance"]["target_sha256"]
        horizon=ablations["horizons"][str(h)]
        variants={}
        for r in records:
            rid=r["run_id"]
            x=read(base/"locks"/(rid+f"-{h//5}.json"))["visible"]
            f=adaptive(means,x["lr"],x["schedule"],x["loss"])
            check(f["prediction"]==horizon["forecasts"][rid][str(f["limit_eighths"])]["prediction"],"Changed candidate")
            variants[rid]=f
        truth={}
        for rid in variants:
            path=base/"targets"/(rid+".json")
            check(file_sha(path)==expected[rid],"Changed target")
            y=read(path)
            check(file_sha(base/"locks"/(rid+f"-{h//5}.json"))==y["seal"]["sha256"],"Changed receipt")
            truth[rid]=y["loss"][5:]
        groups={}
        for scope in ("all","unseen","gru","lstm","tcn"):
            ids=[r["run_id"] for r in records if in_scope(r,scope)]
            scores=score([variants[rid]["prediction"] for rid in ids],[truth[rid] for rid in ids])
            scores["wide_count"]=sum(variants[rid]["limit_eighths"]==24 for rid in ids)
            scores["fixed_10pct_mae"]=float(np.mean([np.abs(np.subtract(truth[rid],horizon["forecasts"][rid]["16"]["prediction"])) for rid in ids]))
            groups[scope]=scores
        out["horizons"][str(h)]=dict(groups=groups,issued_offline=variants)
    write_json(report/"adaptive.json",out)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","long","report"):parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
