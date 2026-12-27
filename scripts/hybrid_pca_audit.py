"""Trace the legacy PCA transfer error by capping separate blocks of its design matrix.

Exploratory sensitivity analysis only. The comparisons leave the original
predictor, targets, training means, PCA coordinates and ridge fit untouched.
"""
import argparse
from pathlib import Path

import numpy as np

from scripts import hybrid_results as metrics
from tdmodel import meta_methods as mm, double_collect, hybrid_study
from tdmodel.horizon_metrics import read,check
from tdmodel.trajectory_collect import file_sha, write_json


def decompose(model,visible):
    hybrid_study.hybrid_fit.validate(visible)
    x={k:visible[k] for k in ("lr","schedule","loss","state")}
    x["cell"]="gru_large"
    ref=mm.tf._reference(model["means"],x["lr"],x["schedule"])
    features,_,_=mm.tf._features(x,ref,mm.STATE_NAMES)
    n=model["normalization"]
    z=((features-n["mean"])/n["scale"])*n["active"]
    p=model["pca"]
    state=z[p["state_columns"]]
    scores=(state @ np.asarray(p["basis"]).T)/p["score_scale"]*p["score_active"]
    loss=z[p["loss_columns"]]
    check(len(state)>0 and len(scores)>0 and len(loss)>0,"Missing PCA feature group")
    forecasts={}
    for method,left,right in (("pca",loss,scores),("clip_loss",np.clip(loss,-3,3),scores),
                       ("clip_pc",loss,np.clip(scores,-3,3)),("clip_both",np.clip(loss,-3,3),np.clip(scores,-3,3)),
                       ("neutral_loss",0*loss,scores),("neutral_pc",loss,0*scores)):
        raw=ref[5:]+mm._linear(p["ridge"],np.r_[left,right])
        forecasts[method]=np.maximum(raw,0).tolist()
    return dict(forecasts=forecasts,loss_z=loss.tolist(),state_z=state.tolist(),pc_z=scores.tolist())


def run(root,long,report,dest):
    check(read(report/"audit.json")["status"]=="passed","Missing main audit")
    model=double_collect.frozen(root)[1]["extra"]
    output=dict(scope="Exploratory sensitivity, designed after seeing 1600 results. No refitting.",
                cap=3.,source_sha256=file_sha(Path(__file__)),horizons={})
    records=[]
    for horizon,base,design,summary in ((1600,root,hybrid_study.design("targets"),"metrics"),
                                        (3200,long,double_collect.design(),"double")):
        source=read(report/(summary+".json"))
        if horizon==3200:check(source["audit"]["status"]=="passed","Missing long audit")
        predictions={}
        per_run={}
        for row in design:
            rid=row["run_id"]
            receipt=read(base/"locks"/f"{rid}-{horizon//5}.json")
            result=decompose(model,receipt["visible"])
            np.testing.assert_allclose(result["forecasts"]["pca"],receipt["forecasts"]["pca"],rtol=0,atol=1e-8)
            for method,curve in result["forecasts"].items():
                predictions[rid,method]=np.array(curve)
            per_run[rid]=result
            records.append(dict(steps=horizon,run_id=rid,**result))
        rows, hashes=metrics.read_targets(base,design)
        check(hashes==source["provenance"]["target_sha256"],"Changed targets")
        for row in rows:
            path=base/"locks"/(row["run_id"]+f"-{horizon//5}.json")
            check(file_sha(path)==row["seal"]["sha256"],"Changed seal")
        groups={}
        for scope in ("gru","lstm","tcn","unseen"):
            group=[r for r in rows if metrics.in_scope(r,scope)]
            fields={}
            for name in ("loss_z","state_z","pc_z"):
                values=np.abs([per_run[r["run_id"]][name] for r in group])
                fields[name]=dict(mean_abs=float(values.mean()),max_abs=float(values.max()),
                                  fraction_beyond_three=float((values>3.).mean()))
            methods=metrics.summarize(group,predictions,sorted(result["forecasts"]))
            groups[scope]=dict(fields=fields,methods={k:v["all"] for k,v in methods.items()})
        output["horizons"][str(horizon)]=groups
    dest.mkdir(parents=True)
    write_json(dest/"pca-replay.json",records)
    output["records_sha256"]=file_sha(dest/"pca-replay.json")
    write_json(dest/"pca-audit.json",output)
    return len(records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","long","report","dest"):parser.add_argument(arg,type=Path)
    print(run(**vars(parser.parse_args())))
