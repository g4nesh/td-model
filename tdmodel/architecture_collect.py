"""Matched architecture and scale transfer, two devices and immutable stage records."""
import argparse
from pathlib import Path
import time

from .branching import _assert_equal, _torch
from .horizon_collect import check_lock, now
from .horizon_metrics import read
from .trajectory_collect import (config_for, load_data, file_sha, write_json, observation_steps,
                                 _save_checkpoint, _core_state)

SPECS = {"transformer_small":(64,2), "gru_large":(270,4),
         "transformer_large":(192,4), "gru_small":(87,2)}
TARGETS = (.00042,.00068,.00135,.0021)
DONORS = (.0003,.0009,.0027)


def plan(stage):
    rows = []
    for j, lr in enumerate({"plan":TARGETS,"calibration":DONORS,"profile":(.001,)}[stage]):
        for cell, (width,layers) in SPECS.items():
            arch = cell.split("_")[0]
            n = (width*(578+layers*(12*width+13)) if arch=="transformer"
                 else width*(512+layers*(6*width+6)))
            for s in (("flat","cosine") if stage!="profile" else ("cosine",)):
                for rep in range(2 if stage=="plan" else 1):
                    recipe = {"plan":"r","calibration":"d","profile":"p"}[stage]+str(j)
                    rows.append(dict(run_id=f"{recipe}-{cell}-{s}-{rep}",recipe=recipe,cell=cell,
                                     schedule=s,steps=200 if stage=="profile" else 800,params=n,lr=lr,
                                     seed={"plan":94000,"calibration":95000,"profile":96000}[stage]+2*j+rep,
                                     wd=.075,width=width,layers=layers,architecture=arch))
    return rows


def config(r):
    c = config_for(r,"cuda")
    c["model"].update(width=r["width"],layers=r["layers"])
    c["metadata"].update(architecture=r["architecture"])
    return c


def setup(root):
    for name in ("profile","calibration","plan"):
        write_json(root/(name+".json"),plan(name))


def prefix(r, data, out):
    from .architecture_models import engine
    obj = engine(config(r), data)
    if sum(p.numel() for p in obj.model.parameters())!=r["params"]:
        raise ValueError("Parameter count differs from plan")
    steps,_ = observation_steps(r["steps"])
    for step in steps:
        obj.train_to(step)
    path=out/(r["run_id"]+".cutoff.pt")
    _save_checkpoint(path,obj.snapshot())
    return dict(prefix=[v["value"] for v in obj.curve],prefix_steps=steps,cutoff_sha256=file_sha(path))


def finish(r, data, out, before, verify):
    from .architecture_models import engine
    path=out/(r["run_id"]+".cutoff.pt")
    if file_sha(path)!=before["cutoff_sha256"]:
        raise ValueError("Changed cutoff")
    def restored():
        state=_torch().load(path,map_location="cpu",weights_only=False)
        return engine(config(r),data,state)
    def complete(obj):
        if obj.step!=r["steps"]//20 or [p["value"] for p in obj.curve]!=before["prefix"]:
            raise ValueError("Restored a different prefix")
        for step in after:
            obj.train_to(step)
        return obj.snapshot()
    _,after=observation_steps(r["steps"])
    final=complete(restored())
    _save_checkpoint(out/(r["run_id"]+".final.pt"),final)
    if verify:
        clean=engine(config(r),data)
        clean.train_to(r["steps"])
        _assert_equal(_core_state(final),_core_state(clean.snapshot()),0.)
        _assert_equal(final["curve"][-1],clean.curve[-1],0.)
        sibling=restored()
        sibling.action["lr_multiplier"]=.5
        sibling.train_to(after[0])
        _assert_equal(final,complete(restored()),0.)
    return dict(future=[p["value"] for p in final["curve"][-19:]],future_steps=after,
                final_sha256=file_sha(out/(r["run_id"]+".final.pt")),verified_replay=verify)


def run(root,stage,worker,workers):
    from .architecture_models import engine
    source="plan" if stage in ("prefix","outcomes") else stage
    rows=plan(source)
    p=root/(source+".json")
    if rows!=read(p) or not 0<=worker<workers:
        raise ValueError("Plan or worker mismatch")
    lock=None
    if stage=="outcomes":
        lock,hashes=check_lock(root)
    elif (root/"forecasts").exists():
        raise ValueError("Forecast already sealed")
    # Deal out cells round-robin, then rotate slots across blocks for load balance.
    cell_list=list(SPECS)
    rows.sort(key=lambda r:(r["recipe"],r["schedule"],r["seed"],cell_list.index(r["cell"])))
    data,meta=load_data(Path("data/gpu-poc-text-20261120"))
    folder=root/stage
    folder.mkdir(exist_ok=True)
    for idx,r in enumerate(rows):
        if (idx+idx//workers)%workers!=worker:
            continue
        start=time.monotonic()
        rid=r["run_id"]
        source_hash={s:file_sha(Path(__file__).with_name(s+".py")) for s in
                     ("architecture_collect","architecture_models","trajectory_collect","branching")}
        record={**r,"worker":worker,"workers":workers,"started_utc":now(),"stage":stage,
                "config":config(r),"data":meta,"source_sha256":source_hash,"forecast_lock":lock,
                "plan_sha256":file_sha(p)}
        write_json(folder/(rid+".attempt.json"),record)
        try:
            if stage=="outcomes":
                f=root/"prefix"/(rid+".json")
                if hashes[rid]!=file_sha(f):
                    raise ValueError("Unbound prefix")
                visible=read(f)
                if any(visible[k]!=v for k,v in r.items()) or visible["source_sha256"]!=source_hash:
                    raise ValueError("Binding mismatch")
                record.update({k:visible[k] for k in ("prefix","prefix_steps","cutoff_sha256")})
                record.update(finish(r,data,root/"prefix",record,False))
            else:
                record.update(prefix(r,data,folder))
                if stage!="prefix":
                    record.update(finish(r,data,folder,record,stage=="profile"))
            record.update(completed_utc=now(),elapsed_s=time.monotonic()-start,status="completed")
            write_json(folder/(rid+".json"),record)
            print(rid,record["completed_utc"],record["elapsed_s"],flush=True)
        except BaseException as e:
            write_json(folder/(rid+".failed.json"),dict(record,error=str(e),elapsed_s=time.monotonic()-start))
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",choices=("init","profile","prefix","calibration","outcomes"))
    parser.add_argument("--worker",type=int)
    parser.add_argument("--workers",type=int,default=4)
    a=parser.parse_args()
    if a.stage=="init":
        setup(a.root)
    else:
        run(a.root,a.stage,a.worker,a.workers)
