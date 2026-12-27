"""A fresh 3,200-step stress test of the frozen 20% forecasts on the same GPU.

The only source data are the saved GRU fits. No 1,600-step target outcomes.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from scripts.hybrid_progress import project
from . import double_horizon, hybrid_study as study, hybrid_engine as engine
from .horizon_collect import now
from .horizon_metrics import check, read, number
from .trajectory_collect import file_sha, load_data, write_json, _save_checkpoint

RATES = (.000413, .000853, .001431, .002103)
GRID = list(range(0,3201,160))
PARENT = "703d7e06ea8b17be29180e591178584302d806d406960bee9093e2e3f175d5d9"
PROGRESS = ("effective_rate","effective_rate_decay","effective_rate_offset","clock_decay","joint_decay","joint_offset")
EXTRA = ("doubled_physical_flat","doubled_physical_log","doubled_lr_clock","doubled_blend")


def design():
    return [dict(run_id=f"x{j}-{arch}-{schedule}", architecture=arch,cell=arch,seed=159000+j,
                 lr=lr,wd=.075,schedule=schedule,steps=3200)
            for j,lr in enumerate(RATES) for arch in study.ARCHS for schedule in ("flat","cosine")]


def sources():
    return {**study.sources(),**{f:file_sha(f) for f in (
        "tdmodel/double_collect.py","tdmodel/double_horizon.py","scripts/hybrid_progress.py",
        "scripts/hybrid_results.py","scripts/double_stage.sh")}}


def methods():
    return sorted(study.methods()+list(PROGRESS)+list(EXTRA))


def predict(model, legacy, visible):
    result = study.predict(model,legacy,visible)
    shapes,_ = project(model["means"],visible["lr"],visible["schedule"],visible["loss"])
    physical = double_horizon.predict(model["means"],visible)
    check(set(shapes)==set(PROGRESS) and set(EXTRA)<=set(physical), "Changed comparison")
    result.update(shapes)
    result.update({k:physical[k] for k in EXTRA})
    check(sorted(result)==methods() and all(len(v)==16 and all(number(q) and q>=0 for q in v)
                                           for v in result.values()), "Invalid 3,200-step forecast")
    return result


def frozen(parent):
    check(file_sha(parent/"lock.json")==PARENT, "Unpinned parent")
    lock = read(parent/"lock.json")
    for field in ("model","legacy","plan"):
        check(file_sha(parent/(field+".json"))==lock[field], f"Changed {field}")
    check(read(parent/"plan.json")["sources"]==study.sources(), "Changed study code")
    return read(parent/"model.json"), read(parent/"legacy.json")


def prepare(parent,root):
    from scripts.verify_meta import check_freshness, prior_paths
    frozen(parent)
    fresh = check_freshness([*prior_paths(parent.parent),parent.parent/study.OLD/"plan.json",
                             parent/"plan.json"], design())
    root.mkdir(parents=True)
    write_json(root/"plan.json", dict(created=now(), parent_lock=PARENT, targets=design(), methods=methods(),
               sources=sources(), grid=GRID, cutoff=640, prefix_steps=GRID[:5], query_steps=GRID[5:], freshness=fresh,
               environment={f:file_sha(parent/f) for f in ["env.json",*[f"profile-{a}.json" for a in study.ARCHS]]},
               scope="Additional prospective stress test. Same matched architectures, new rates and four shared seeds. No re-fitting.",
               comparisons="Compare hybrid_primary with frozen_20, PCA, recipe_1600 and reference_decay. Compare doubled_lr_clock with reference_decay.",
               endpoint="Equal mean trajectory NLL MAE on LSTM and TCN, then steps >1600 and endpoint. Report all methods.",
               adaptation="Fractional transfer except doubled_* variants. All inputs through 640. No target peers.",
               exploratory="Offline only: two extreme rates from each 1600-step target architecture as reference curves, both seeds and schedules."))
    print(file_sha(root/"plan.json"),len(methods()))


def bound(parent,root,expected):
    model,legacy=frozen(parent)
    check(file_sha(root/"plan.json")==expected,"Changed plan")
    plan=read(root/"plan.json")
    check(plan["targets"]==design() and plan["parent_lock"]==PARENT and plan["sources"]==sources()
          and plan["methods"]==methods() and plan["grid"]==GRID and plan["cutoff"]==640,"3,200-step source drift")
    for name,sha in plan["environment"].items():
        check(file_sha(parent/name)==sha,"Changed preflight")
    for a in study.ARCHS:
        check(read(parent/f"profile-{a}.json")["checks"]=="passed","Missing preflight")
    return model,legacy


def one(root,model,legacy,r,worker,expected,data,metadata):
    start = time.monotonic()
    rid = r["run_id"]
    item = dict(r,stage="targets",started_utc=now(),worker=worker,config=engine.config(r),data=metadata,
                plan_sha256=expected,model_lock=PARENT)
    write_json(root/"attempts"/(rid+".json"),item)
    try:
        obj=engine.engine(item["config"],data)
        params=sum(p.numel() for p in obj.model.parameters())
        check(params==engine.SPECS[r["architecture"]]["parameters"],"Changed parameter count")
        state,ckpts=[],{}
        for step in GRID[1:]:
            obj.train_to(step)
            if step<=640:
                state.append(engine.measure(obj))
            if step in (640,3200):
                path=root/"checkpoints"/f"{rid}-{step}.pt"
                _save_checkpoint(path,obj.snapshot())
                ckpts[str(step)]=file_sha(path)
            if step==640:
                visible=dict(architecture=r["architecture"],lr=r["lr"],schedule=r["schedule"],
                             loss=[q["value"] for q in obj.curve],state=state)
                forecasts=predict(model,legacy,visible)
                seal=root/"locks"/(rid+"-640.json")
                write_json(seal,dict(run_id=rid,cutoff=640,visible=visible,forecasts=forecasts,
                                    model_lock=PARENT,checkpoint=ckpts["640"],issued_utc=now()))
                binding=dict(sha256=file_sha(seal),resume_utc=now())
        check([q["step"] for q in obj.curve]==GRID,"Missing evaluations")
        item.update(parameters=params,loss=[q["value"] for q in obj.curve],state=state,checkpoints=ckpts,
                    telemetry=obj.telemetry,seal=binding,status="completed",completed_utc=now(),elapsed_s=time.monotonic()-start)
        write_json(root/"targets"/(rid+".json"),item)
        print(rid,item["completed_utc"],item["elapsed_s"],flush=True)
    except BaseException as exc:
        write_json(root/"attempts"/(rid+".failed.json"),dict(item,error=str(exc),elapsed_s=time.monotonic()-start))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=("prepare","init","worker","finish"))
    p.add_argument("--expected")
    p.add_argument("--worker",type=int,choices=range(4))
    a=p.parse_args()
    if a.stage=="prepare":
        return prepare(a.parent,a.root)
    model,legacy=bound(a.parent,a.root,a.expected)
    if a.stage=="init":
        for name in ("attempts","checkpoints","targets","locks"):
            (a.root/name).mkdir()
    elif a.stage=="worker":
        check(a.worker is not None,"Missing worker")
        data,meta=load_data(Path("data/gpu-poc-text-20261120"))
        for r in design()[a.worker::4]:
            one(a.root,model,legacy,r,a.worker,a.expected,data,meta)
    else:
        for r in design():
            rid=r["run_id"]
            target=read(a.root/"targets"/(rid+".json"))
            check(target["status"]=="completed" and target["seal"]["sha256"]==
                  file_sha(a.root/"locks"/(rid+"-640.json")),"Missing seal")
        print("complete")


if __name__=="__main__":
    main()
