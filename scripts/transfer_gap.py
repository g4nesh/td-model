"""Post-hoc dropout-free train versus validation diagnostic. No refits or test split."""
from pathlib import Path
import os
import sys
import time

import numpy as np

from scripts.transfer_audit import GATE
from scripts.transfer_data import load_data
from scripts.transfer_dense import dense_loss
from tdmodel import transfer_engine as te
from tdmodel.horizon_metrics import read, check
from tdmodel.horizon_collect import now
from tdmodel.trajectory_collect import file_sha, write_json


def train_starts(n):
    # Sample uniformly spaced disjoint windows with approximately the same order of targets as validation.
    check(n>=1024*64+1,"Short training source")
    return np.linspace(0,n-65,num=1024,dtype=int).tolist()


def diagnostic(root,rid,row,stage):
    import torch
    path=root/stage/(rid+".pt")
    record=read(path.with_suffix(".json"))
    check(row==record["row"] and file_sha(path)==record["checkpoint_sha256"] and
          record["plan"]==file_sha(root/"plan.json"),"Different run")
    check(row["run_id"]==rid and ((stage=="prefix" and record["gate"] is None) or
          (stage=="final" and record["gate"]==GATE)),"Gate mismatch")
    data,info=load_data(row["dataset"])
    check(info==record["data"],"Changed dataset")
    state=torch.load(path,map_location="cpu",weights_only=False)
    obj=te.engine(te.config(row),data,state)
    check(obj.evaluate()==record["loss"][-1] and obj.step==row["steps"]//(5 if stage=="prefix" else 1),
          "Primary evaluation mismatch")
    validation=dense_loss(obj)
    if stage=="final":
        check(validation["loss"]==read(root/"dense"/(rid+".json"))["loss"],"Dense drift")
    obj.model.eval()
    total=0.
    starts=train_starts(len(data["train"]))
    with torch.inference_mode():
        for j in range(0,len(starts),8):
            x,y=obj._batch("train",starts[j:j+8])
            loss=torch.nn.functional.cross_entropy(obj.model(x).reshape(-1,256),y.reshape(-1),reduction="none")
            total+=float(loss.sum(dtype=torch.float64))
    train=total/(len(starts)*64)
    return dict(step=obj.step,train=train,validation=validation["loss"],primary=record["loss"][-1],
                training_eval_targets=len(starts)*64,validation_eval_targets=validation["count"],
                gap=validation["loss"]-train,checkpoint_sha256=record["checkpoint_sha256"])


def compare(a,b):
    return dict(training_gain=a["train"]-b["train"],validation_gain=a["validation"]-b["validation"],
                gap_increase=b["gap"]-a["gap"],primary_gain=a["primary"]-b["primary"])


def main(root,device):
    check(file_sha(root/"gate.json")==GATE and read(root/"gate.json")["plan"]==file_sha(root/"plan.json"),"Gate")
    check(device in ("0","1") and os.environ["CUDA_VISIBLE_DEVICES"]==device,"Device")
    for rid,row in read(root/"plan.json")["rows"].items():
        if str(int(rid[0] in "CD"))!=device:
            continue
        start=time.monotonic()
        a,b=(diagnostic(root,rid,row,s) for s in ("prefix","final"))
        write_json(root/"gap"/(rid+".json"),dict(prefix=a,final=b,delta=compare(a,b),run_id=rid,
            elapsed_s=time.monotonic()-start,gpu=device,code=file_sha(__file__),gate=GATE,completed=now()))
        print(rid,"diagnostic complete",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
