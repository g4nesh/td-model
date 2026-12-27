"""Separate two-trial proposal comparison. Keep these runs outside the sealed ranking pool."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.transfer_collect import run_one, validate
from scripts.transfer_dense import audit_one
from scripts.transfer_data import load_data
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


def extra_rows(gate):
    records=[v for d in gate["proposals"].values() for v in d.values() if not v["reuse"]]
    rows={v["row"]["run_id"]:v["row"] for v in records}
    check(len(rows)==len(records)==7,"Expected 7 distinct new runs")
    return rows


def main():
    root=Path(sys.argv[1])
    digest=sys.argv[2]
    validate(root,"live",digest)
    gate=read(root/"gate.json")
    check(gate["extra"]==file_sha(__file__) and gate["secondary"]["dense"]==file_sha("scripts/transfer_dense.py"),
          "Extra runner mismatch")
    rows=extra_rows(gate)
    stage=root/"extra"
    if len(sys.argv)==4:
        rid=sys.argv[3]
        worker=int(rid[0] in "CD")
        check(os.environ["CUDA_VISIBLE_DEVICES"]==str(worker),"Worker mapping")
        run_one(stage,"prefix",rows[rid],digest)
        run_one(stage,"proposal",rows[rid],digest)
        data,metadata=load_data(rows[rid]["dataset"])
        audit_one(stage,rid,rows[rid],digest,gate["plan"],data,metadata,worker)
        return
    check(read(root/"audit2-wave.json")["codes"]==[0]*8,"Complete primary audit first")
    stage.mkdir()
    for name in ("prefix","final","dense"):
        (stage/name).mkdir()
    for key in ("plan","gate"):
        shutil.copyfile(root/(key+".json"),stage/(key+".json"))
    start,created=time.monotonic(),now()
    procs={}
    for rid in rows:
        with (root/"logs"/f"extra{rid}.log").open("x") as f:
            procs[rid]=subprocess.Popen([sys.executable,"-m","scripts.transfer_extra",str(root),digest,rid],
                stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(int(rid[0] in "CD"))})
    codes={rid:p.wait() for rid,p in procs.items()}
    write_json(stage/"wave.json",dict(digest=digest,codes=codes,created=created,
               completed=now(),seconds=time.monotonic()-start,devices=2))
    check(not any(codes.values()),"Supplementary run failed")
    print("Additional proposals complete",now(),flush=True)


if __name__=="__main__":
    main()
