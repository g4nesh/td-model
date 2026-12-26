"""Lock blind architecture forecasts, or reproduce them from their saved fits."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import sklearn

from . import architecture_forecast as methods
from .architecture_collect import plan
from .forecast_run import predict as frozen_predict
from .horizon_collect import now, check_lock
from .horizon_metrics import read, check
from .long_transfer import MODEL
from .trajectory_collect import file_sha, write_json

FROZEN = ("anchor","blend","law_schedule_power","anchor_600","time_interp")
ROLES = {**{m:"Frozen small Transformer" for m in FROZEN},
         **{m:"Small Transformer history only" for m in methods.ZERO_METHODS},
         **{m:"Three matched calibration runs" for m in methods.DONOR_METHODS},
         "donor_middle_residual":"One matched calibration run",
         "donor_schedule_difference":"Three opposite-schedule calibration runs"}


def load(root,history):
    check(read(root/"plan.json")==plan("plan"),"Unexpected targets")
    check(file_sha(history/"predictor.json")==MODEL,"Wrong frozen model")
    hist,donors,targets=[],[],[]
    hashes={"prefix":{},"historical":{},"calibration":{}}
    historical_hashes=read(history/"metrics.json")["provenance"]["outcome_sha256_by_run"]
    for rid,digest in sorted(historical_hashes.items()):
        if "-800-flat-" in rid or "-800-cosine-" in rid:
            path=history/"outcomes"/(rid+".json")
            check(file_sha(path)==digest,"Historical source changed")
            item=dict(read(path),cell="transformer_small",params=136960)
            hist.append({k:item[k] for k in sorted(methods.COMPLETE)})
            hashes["historical"][rid]=digest
    check(len(hist)==40,"Wrong historical sample")
    for name,records in (("calibration",donors),("prefix",targets)):
        warmups={}
        for row in plan("plan" if name=="prefix" else name):
            rid=row["run_id"]
            path=root/name/(rid+".json")
            saved=read(path)
            check(saved["status"]=="completed" and all(saved[k]==v for k,v in row.items()),"Unbound row")
            check(saved["prefix_steps"]==[0,8,20,40],"Wrong cutoff")
            check(warmups.setdefault((row["cell"],row["seed"]),saved["prefix"])==saved["prefix"],"Warmups differ")
            if name=="prefix":
                check("future" not in saved,"Suffix in prefix")
                records.append((rid,{k:saved[k] for k in sorted(methods.VISIBLE)}))
            else:
                check(saved["future_steps"]==list(range(80,801,40)),"Calibration grid")
                records.append({k:saved[k] for k in sorted(methods.COMPLETE)})
            hashes[name][rid]=file_sha(path)
    for field in ("run_id","seed","lr"):
        check(not {r[field] for r in hist+donors}.intersection(r[field] for r in plan("plan")),"Overlap")
    return hist,donors,targets,hashes,read(history/"predictor.json")


def forecasts(x,model,portable):
    old=frozen_predict(portable,{k:x[k] for k in ("steps","lr","wd","schedule","prefix")})["trajectories"]
    return {**{k:old[k] for k in FROZEN}, **methods.predict(model,x)}


def sources():
    names=["architecture_collect","architecture_models","architecture_forecast","architecture_issue","branching",
           "forecast_run","horizon_anchor","horizon_laws","horizon_state","horizon_metrics","horizon_collect",
           "trajectory_collect","trajectory_gaps","long_transfer"]
    return {"tdmodel/"+n+".py":file_sha(Path(__file__).with_name(n+".py")) for n in names}


def execute(root,history,replay=False):
    start=time.monotonic()
    out=root/"forecasts"
    if not replay:
        check(not (root/"outcomes").exists() and not list((root/"prefix").glob("*.final.pt")),"Already resumed")
    hist,donors,targets,hashes,portable=load(root,history)
    bindings={k+"_sha256":v for k,v in hashes.items()}
    bindings.update(plan_sha256=file_sha(root/"plan.json"),source_sha256=sources(),model_sha256=MODEL)
    if replay:
        check_lock(root)
        manifest=read(out/"manifest.json")
        check(all(manifest[k]==v for k,v in bindings.items()),"Manifest changed")
        model=read(out/"parameters.json")
    else:
        model=methods.fit(hist,donors)
    rows=[]
    for rid,x in targets:
        vals=forecasts(x,model,portable)
        check(set(vals)==set(ROLES),"Method list mismatch")
        for m,pred in sorted(vals.items()):
            check(len(pred)==19 and np.isfinite(pred).all(),"Broken prediction")
            rows.append(dict(run_id=rid,method=m,prediction=pred))
    if replay:
        recorded=[json.loads(s) for s in (out/"predictions.jsonl").read_text().splitlines()]
        check(len(recorded)==len(rows),"Size mismatch")
        delta=0.
        for a,b in zip(rows,recorded):
            check((a["run_id"],a["method"])==(b["run_id"],b["method"]),"Prediction binding mismatch")
            delta=max(delta,float(np.max(abs(np.array(a["prediction"])-b["prediction"]))))
        check(delta<1e-9,"Prediction drift")
        return dict(status="passed",rows=len(rows),max_absolute_error=delta)
    out.mkdir()
    write_json(out/"parameters.json",model)
    with (out/"predictions.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    write_json(out/"manifest.json",dict(bindings,roles=ROLES,methods=sorted(ROLES),runs=len(targets),
               comparisons=[["blend","anchor"],["donor_curve","blend"]],numpy=np.__version__,
               sklearn=sklearn.__version__,elapsed_s=time.monotonic()-start,created_utc=now()))
    lock={n:file_sha(out/n) for n in ("manifest.json","predictions.jsonl","parameters.json")}
    write_json(out/"lock.json",dict(lock,locked_utc=now()))
    return dict(status="locked",rows=len(rows),digest=file_sha(out/"lock.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("history",type=Path)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    print(json.dumps(execute(args.root,args.history,args.replay)))
