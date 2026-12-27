"""Matched 20% checkpoint census with a hard forecast barrier before any continuation."""
from itertools import product
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from scripts.gap_data import load_data, audit_dataset
from tdmodel import gap_engine as ge
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha, write_json, _save_checkpoint

ARCH=("causal_mixer","ema_ssm")
CORPORA=("war","lesmis")
WIDTH=(128,192)
HORIZON=(4800,9600)
RATES=(.000733,.002123)
SCHEDULE=("flat","cosine")
STAGES=("prefix","hybrid","llm_audit","remaining")
SOURCES=("scripts/gap_preflight.py","scripts/gap_collect.py","scripts/gap_data.py","tdmodel/gap_engine.py",
         "tdmodel/transfer_engine.py","tdmodel/branching.py","tdmodel/trajectory_collect.py",
         "tdmodel/horizon_collect.py","scripts/transfer_data.py","tdmodel/architecture_collect.py")


def design(sizes):
    panels,rows={},{}
    for j,(arch,data,width,h) in enumerate(product(ARCH,CORPORA,WIDTH,HORIZON)):
        for rep in range(2):
            panel=f"G{j:02d}{rep}"
            recipes=list(product(RATES,SCHEDULE))
            random.Random(319776+17*j+rep).shuffle(recipes)
            ids=[]
            for k,(lr,s) in enumerate(recipes):
                rid=panel+"abcd"[k]
                ids.append(rid)
                rows[rid]=dict(architecture=arch,cell=arch,dataset=data,width=width,steps=h,wd=.075,
                               seed=380000+2*j+rep,lr=lr,schedule=s,run_id=rid,
                               parameters=ge.parameters(arch,width),train_bytes=sizes[data])
            panels[panel]=ids
    return panels,rows


def plan_for(root):
    corpora={s:audit_dataset(s) for s in CORPORA}
    panels,rows=design({s:d["split_bytes"]["train"] for s,d in corpora.items()})
    checks={}
    for gpu,arch,w in product(range(2),ARCH,WIDTH):
        path=root/"preflight"/str(gpu)/f"{arch}-{w}.json"
        d=read(path)
        check(d["status"]=="passed" and d["atol"]==0 and d["parameters"]==ge.parameters(arch,w)
              and d["gpu"]==str(gpu) and d["engine"]==file_sha(ge.__file__)
              and d["curve"][-1]["value"]<d["curve"][0]["value"],"Preflight drift")
        checks[str(path.relative_to(root))]=file_sha(path)
    return dict(corpora=corpora,panels=panels,rows=rows,profiles=checks,
                sources={p:file_sha(p) for p in SOURCES},weights=file_sha(root/"weights.json"),
                contract=file_sha("scripts/gap_protocol.md"),stages=list(STAGES))


def allocation(plan,stage,decisions=None):
    """One worker per balanced stratum. Each device gets one replicate of every family."""
    out=[[] for _ in range(8)]
    for p,ids in sorted(plan["panels"].items()):
        family=int(p[1:3])
        worker=4*int(p[3])+family//4
        if stage=="prefix":
            tasks=ids
        else:
            a=decisions["primary"][p][0]
            b=decisions["llm"][p][0]
            check(a in ids and b in ids,"Decision outside panel")
            # When the two policies agree, audit the next LLM choice in the free slot.
            second=b if a!=b else decisions["llm"][p][1]
            check(second in ids and second!=a,"Invalid backup")
            tasks={"hybrid":[a],"llm_audit":[second],"remaining":[i for i in ids if i not in (a,second)]}[stage]
        out[worker].extend(tasks)
    for batch in out:
        random.Random(42991).shuffle(batch)
    return out


def validate(root,stage,sha):
    suffix=stage!="prefix"
    path=root/"plan.json"
    check(file_sha(root/("gate.json" if suffix else "plan.json"))==sha,"Digest mismatch")
    plan=read(path)
    for p,h in plan["sources"].items():
        check(file_sha(p)==h,"Source drift "+p)
    for p,h in plan["profiles"].items():
        check(file_sha(root/p)==h,"Changed profile")
    check(file_sha("scripts/gap_protocol.md")==plan["contract"],"Protocol drift")
    choices=None
    if suffix:
        gate=read(root/"gate.json")
        check(file_sha(path)==gate["plan"] and gate["issued"]==file_sha(root/"issued.json"),"Changed panel")
        for p,h in gate["bindings"].items():
            check(file_sha(root/p)==h,"Decision input drift "+p)
        choices=gate["rankings"]
    return plan,allocation(plan,stage,choices)


def train(root,row,stage,sha,data,metadata):
    import torch
    rid=row["run_id"]
    created,begin=now(),time.monotonic()
    suffix=stage!="prefix"
    cfg=ge.config(row)
    h=row["steps"]
    parent=None
    if suffix:
        src=root/"prefix"/(rid+".pt")
        parent=read(src.with_suffix(".json"))
        check(parent["row"]==row and parent["checkpoint_sha256"]==file_sha(src)
              and metadata==parent["data"] and parent["plan"]==file_sha(root/"plan.json"),"Wrong parent")
        obj=ge.engine(cfg,data,torch.load(src,map_location="cpu",weights_only=False))
        check(obj.step==h//5 and [p["value"] for p in obj.curve]==parent["validation"],"Resume mismatch")
        training=parent["train"].copy()
    else:
        obj=ge.engine(cfg,data)
        training=[obj.evaluate("train")]
    check(sum(p.numel() for p in obj.model.parameters())==row["parameters"],"Parameter drift")
    out=root/("final" if suffix else "prefix")/(rid+".pt")
    check(not out.exists() and not out.with_suffix(".json").exists(),"Existing result")
    start=obj.step
    t0=time.monotonic()
    stop=20 if suffix else 4
    for i in range(5 if suffix else 1,stop+1):
        obj.train_to(i*h//20)
        training.append(obj.evaluate("train"))
        if i%4==0:
            print(now(),stage,rid,obj.step,flush=True)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-t0
    check([p["step"] for p in obj.curve]==[i*h//20 for i in range(stop+1)] and len(training)==stop+1,"Grid drift")
    _save_checkpoint(out,obj.snapshot())
    write_json(out.with_suffix(".json"),dict(row=row,stage=stage,gate=sha if suffix else None,
               plan=file_sha(root/"plan.json"),data=metadata,checkpoint_sha256=file_sha(out),
               parent_sha256=parent["checkpoint_sha256"] if parent else None,
               validation=[p["value"] for p in obj.curve],train=training,telemetry=obj.telemetry,
               gpu=os.environ["CUDA_VISIBLE_DEVICES"],updates=obj.step-start,targets=(obj.step-start)*512,
               train_eval_s=elapsed,elapsed_s=time.monotonic()-begin,created=created,completed=now()))


def wave(root,stage,sha):
    plan,work=validate(root,stage,sha)
    target=root/("prefix" if stage=="prefix" else "final")
    target.mkdir(exist_ok=stage in STAGES[2:])
    start,created=time.monotonic(),now()
    procs=[]
    for i in range(8):
        with (root/"logs"/f"{stage}-{i}.log").open("x") as f:
            procs.append(subprocess.Popen([sys.executable,"-m","scripts.gap_collect",str(root),stage,sha,str(i)],
                 stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(i//4)}))
    codes=[proc.wait() for proc in procs]
    write_json(root/(stage+"-wave.json"),dict(work=work,codes=codes,seconds=time.monotonic()-start,devices=2,
               stage=stage,digest=sha,created=created,completed=now()))
    check(not any(codes),"Worker failed, preserve attempt")
    print(now(),stage,"complete",flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    stage=sys.argv[2]
    if stage=="plan":
        write_json(root/"plan.json",plan_for(root))
    elif len(sys.argv)==5:
        sha,i=sys.argv[3],int(sys.argv[4])
        check(os.environ["CUDA_VISIBLE_DEVICES"]==str(i//4),"Device mismatch")
        plan,work=validate(root,stage,sha)
        cache={}
        for rid in work[i]:
            row=plan["rows"][rid]
            name=row["dataset"]
            if name not in cache:
                cache[name]=load_data(name)
            data,meta=cache[name]
            check(meta["manifest_sha256"]==plan["corpora"][name]["manifest_sha256"],"Dataset mismatch")
            train(root,row,stage,sha,data,meta)
    elif stage=="prefix":
        wave(root,stage,sys.argv[3])
    elif stage=="finish":
        for s in STAGES[1:]:
            wave(root,s,sys.argv[3])
    else:
        raise ValueError("Expected plan, prefix or finish")
