"""Exploratory missing-cell transfer. Only reference curves from the other three cells."""
import argparse
from pathlib import Path

import numpy as np

from tdmodel.architecture_collect import plan, SPECS
from tdmodel.architecture_forecast import donor_interpolation
from tdmodel.horizon_collect import now, check_lock
from tdmodel.horizon_metrics import check, read, score
from tdmodel.trajectory_collect import write_json, file_sha


def compose(cell, lr, schedule, donors):
    check(cell in SPECS and set(donors)==set(SPECS)-{cell}, "Require exactly the other three cells")
    arch, size = cell.split("_")
    opposite = "transformer" if arch=="gru" else "gru"
    other = "large" if size=="small" else "small"
    def curve(name):
        rows = donors[name]
        check(all(r["cell"]==name for r in rows), "Donor cell mismatch")
        return donor_interpolation(rows,lr,schedule)[4:]
    same_arch = curve(arch+"_"+other)
    same_size = curve(opposite+"_"+size)
    diagonal = curve(opposite+"_"+other)
    return {"same_architecture":same_arch,"same_size":same_size,
            "mean_neighbors":(same_arch+same_size)/2,
            "additive":same_arch+same_size-diagonal,
            "ratio":same_arch*same_size/diagonal}


def issue(root):
    sha,_=check_lock(root)
    manifest=read(root/"forecasts/manifest.json")
    donors=read(root/"forecasts/parameters.json")["donors"]
    records={}
    for target in plan("plan"):
        cell=target["cell"]
        other={k:v for k,v in donors.items() if k!=cell}
        for rows in other.values():
            for row in rows:
                rid=row["run_id"]
                path=root/"calibration"/(rid+".json")
                check(manifest["calibration_sha256"][rid]==file_sha(path),"Donor changed")
                source=read(path)
                check(all(source[k]==v for k,v in row.items()),"Reference source mismatch")
        pred=compose(cell,target["lr"],target["schedule"],other)
        records[target["run_id"]]={k:v.tolist() for k,v in pred.items()}
    result=dict(created_utc=now(),predictions=records,original_lock=sha,source_sha256=file_sha(Path(__file__)),
                status="Exploratory addition after training resumed. Target outcomes and prefixes are never inputs.")
    write_json(root/"composition.json",result)


def evaluate(root,path):
    result=read(root/"composition.json")
    check(result["source_sha256"]==file_sha(Path(__file__)) and check_lock(root)[0]==result["original_lock"],"Bad binding")
    scores={}
    for cell in SPECS:
        ids=[r["run_id"] for r in plan("plan") if r["cell"]==cell]
        y=np.array([read(root/"outcomes"/(rid+".json"))["future"] for rid in ids])
        by_id=result["predictions"]
        scores[cell]={m:score(np.asarray([by_id[rid][m] for rid in ids]),y) for m in by_id[ids[0]]}
    write_json(path,dict(status=result["status"],created_utc=result["created_utc"],metrics=scores,
                         predictions_sha256=file_sha(root/"composition.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--score",type=Path)
    args=parser.parse_args()
    if args.score:
        evaluate(args.root,args.score)
    else:
        issue(args.root)
