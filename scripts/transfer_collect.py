"""Two GPUs, four workers per GPU. Stop at 20% until an external gate binds every decision."""
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.transfer_data import load_data
from tdmodel import transfer_engine as se
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha, write_json, _save_checkpoint

STAGES = ("prefix","live","audit1","audit2")


def groups(rows, stage, screen=None):
    check(stage in STAGES, "Bad stage")
    work=[]
    for panel in "ABCD":
        ids=sorted(i for i in rows if i.startswith(panel))
        check(ids==[panel+str(j) for j in range(1,7)], "Expected panel of six")
        if stage=="prefix":
            work.extend([ids[::2],ids[1::2]])
        else:
            keep=screen[panel]
            check(len(keep)==len(set(keep))==2 and set(keep)<=set(ids), "Bad screen")
            rest=[i for i in ids if i not in keep]
            selected={"live":keep,"audit1":rest[:2],"audit2":rest[2:]}[stage]
            work.extend([[i] for i in selected])
    return work


def validate(root, stage, digest):
    plan=read(root/"plan.json")
    check(plan["collector"]==file_sha(__file__) and plan["freeze"]==file_sha(root/"freeze.json"),"Plan drift")
    freeze=read(root/"freeze.json")
    for path, sha in freeze["sources"].items():
        check(file_sha(path)==sha,"Changed "+path)
    for path, sha in plan["profiles"].items():
        check(file_sha(root/path)==sha and read(root/path)["status"]=="passed","Invalid profile")
    for p, receipt in plan["proposals"].items():
        check(file_sha(root/"proposal"/(p+".json"))==receipt["sha256"],"Changed proposal")
    screen=None
    if stage=="prefix":
        check(digest==file_sha(root/"plan.json"),"Plan mismatch")
    else:
        check(file_sha(root/"gate.json")==digest, "Changed gate")
        gate=read(root/"gate.json")
        check(gate["plan"]==file_sha(root/"plan.json") and gate["issued"]==file_sha(root/"issued.json"),
              "Gate mismatch")
        for path,sha in gate["receipts"].items():
            check(file_sha(root/path)==sha,"Changed receipt")
        screen=gate["choices"]["uncertain2"]
        check(screen==read(root/"issued.json")["screen"],"Changed live screen")
    return plan["rows"],groups(plan["rows"],stage,screen)


def run_one(root, stage, row, digest):
    import torch
    rid=row["run_id"]
    start,created=time.monotonic(),now()
    data,metadata=load_data(row["dataset"])
    cfg=se.config(row)
    before=None
    if stage!="prefix":
        source=root/"prefix"/(rid+".pt")
        before=read(source.with_suffix(".json"))
        check(before["row"]==row and before["checkpoint_sha256"]==file_sha(source)
              and before["data"]==metadata and before["plan"]==file_sha(root/"plan.json"),"Parent mismatch")
        state=torch.load(source,map_location="cpu",weights_only=False)
        obj=se.engine(cfg,data,state)
        check(obj.step==row["steps"]//5 and [p["value"] for p in obj.curve]==before["loss"],"Resume drift")
    else:
        obj=se.engine(cfg,data)
    check(sum(p.numel() for p in obj.model.parameters())==se.SPECS[row["cell"]]["parameters"],"Model drift")
    path=root/("prefix" if before is None else "final")/(rid+".pt")
    check(not path.exists() and not path.with_suffix(".json").exists(),"Existing run")
    start_step=obj.step
    stop=20 if before else 4
    torch.cuda.synchronize()
    begin=time.monotonic()
    for i in range(5 if before else 1,stop+1):
        obj.train_to(i*row["steps"]//20)
        print(now(),stage,rid,obj.step,flush=True)
    torch.cuda.synchronize()
    training_s=time.monotonic()-begin
    check([p["step"] for p in obj.curve]==[i*row["steps"]//20 for i in range(stop+1)],"Wrong ticks")
    _save_checkpoint(path,obj.snapshot())
    sha=file_sha(path)
    write_json(path.with_suffix(".json"),dict(row=row,stage=stage,created=created,completed=now(),
        gate=digest if before else None,plan=file_sha(root/"plan.json"),checkpoint_sha256=sha,
        parent_sha256=before["checkpoint_sha256"] if before else None,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],data=metadata,training_s=training_s,elapsed_s=time.monotonic()-start,
        updates=obj.step-start_step,training_tokens=512*(obj.step-start_step),
        loss=[p["value"] for p in obj.curve],telemetry=obj.telemetry))


def wave(root,stage,digest):
    _,work=validate(root,stage,digest)
    out=root/("prefix" if stage=="prefix" else "final")
    out.mkdir(exist_ok=stage.startswith("audit"))
    start,created=time.monotonic(),now()
    procs=[]
    for i in range(len(work)):
        with (root/"logs"/f"{stage}{i}.log").open("x") as f:
            procs.append(subprocess.Popen([sys.executable,"-m","scripts.transfer_collect",str(root),stage,digest,str(i)],
                stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(i//4)}))
    codes=[p.wait() for p in procs]
    write_json(root/(stage+"-wave.json"),dict(stage=stage,digest=digest,work=work,codes=codes,created=created,
               completed=now(),seconds=time.monotonic()-start,devices=2))
    check(not any(codes),"Halted with one or more worker failures")
    print(stage,"complete",now(),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    phase,sha=sys.argv[2:4]
    if len(sys.argv)==5:
        i=int(sys.argv[4])
        rows,tasks=validate(root,phase,sha)
        check(os.environ["CUDA_VISIBLE_DEVICES"]==str(i//4),"Wrong worker")
        for rid in tasks[i]:
            run_one(root,phase,rows[rid],sha)
    elif phase=="prefix":
        wave(root,phase,sha)
    elif phase=="finish":
        for phase in STAGES[1:]:
            wave(root,phase,sha)
    else:
        raise ValueError("Expected prefix or finish")
