"""Offline prefix-only forecasting, blind matched Qwen queries and decision seal."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

from scripts.simulate_prefix import simulate, REPORT
from scripts.simulation_recalibrate import predict_one
from scripts.transfer_bayes import prospective
from scripts.transfer_freeze import make_plan
from scripts.transfer_qwen import ARMS, ORDERS, REV, ranking
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


def shortlist(ids, estimate, radius):
    order=sorted(ids,key=lambda i:(estimate[i],i))
    second=min(order[1:],key=lambda i:(estimate[i]-radius[i],i))
    upper=min(estimate[i]+radius[i] for i in ids)
    return [order[0],second],[i for i in order if estimate[i]-radius[i]<=upper]


def issue(root):
    plan=read(root/"plan.json")
    lock=read(root/"freeze.json")
    check(plan==make_plan(root) and lock["history"]=={p:file_sha(p) for p in lock["history"]},"Input drift")
    panels,visible,pred,radii,receipts=defaultdict(list),{},defaultdict(dict),{},{}
    for rid,row in sorted(plan["rows"].items()):
        path=root/"prefix"/(rid+".json")
        rec=read(path)
        check(rec["row"]==row and rec["plan"]==file_sha(root/"plan.json") and rec["gate"] is None
              and rec["stage"]=="prefix" and rec["updates"]==row["steps"]//5,"Bad prefix")
        receipts[str(path.relative_to(root))]=file_sha(path)
        visible[rid]=dict(loss=rec["loss"],**{k:row[k] for k in ("lr","schedule","steps")})
        panels[rid[0]].append(rid)
    start=time.monotonic()
    history=read(REPORT/"replay-data.json")
    donors=[dict(schedule=x["schedule"],cutoff=x["loss"][4],truth=x["loss"][5:],
                 adaptive=history["predictions"]["adaptive"][i]) for i,x in history["runs"].items()]
    for rid,x in visible.items():
        future=simulate(x)["trajectory_nll"]
        corrected=predict_one({k:x[k] for k in ("loss","schedule")},
                              {k:future[k] for k in ("adaptive","speed_area")},donors)
        for control in ("adaptive_schedule","schedule_mean"):
            future[control]=corrected[control]
        for m,y in future.items():
            check(len(y)==16 and all(math.isfinite(v) for v in y),"Nonfinite forecast")
            pred[m][rid]=y
        pred["current"][rid]=[x["loss"][-1]]*16
        radii[rid]=lock["replay"]["radius"][x["schedule"]]+.5*abs(future["adaptive"][-1]-future["speed_area"][-1])
    estimate={r:y[-1] for r,y in pred["blend_half"].items()}
    screen={p:shortlist(ids,estimate,radii)[0] for p,ids in panels.items()}
    return dict(freeze=file_sha(root/"freeze.json"),plan=file_sha(root/"plan.json"),panels=panels,
                visible=visible,predictions=pred,radii=radii,screen=screen,prefix=receipts,
                code=file_sha(__file__),cpu_wall_s=time.monotonic()-start,created=now())


def ranking_data(root,issued):
    llm={a:defaultdict(list) for a in ARMS}
    receipts={}
    for panel in issued["panels"]:
        for arm in ARMS:
            for order in ORDERS:
                path=root/"ranking"/f"{panel}-{arm}-{order}.json"
                rec=read(path)
                q=ranking(issued,panel,arm,order)
                check(rec["query"]==q and rec["revision"]==REV and rec["code"]==file_sha("scripts/transfer_qwen.py")
                      and rec["input_tokens"]>0 and rec["gpu_s"]>0 and rec["output_tokens"]==1+7*len(q["ids"]),
                      "Question drift or incomplete usage")
                y=json.loads(rec["response"])
                check(len(y)==len(q["ids"]) and all(0<=v<10 for v in y),"Bad endpoints")
                for rid,x in zip(q["ids"],y):
                    llm[arm][rid].append(x)
                receipts[str(path.relative_to(root))]=file_sha(path)
    return llm,receipts


def decide(plan,issued,llm):
    choices=defaultdict(dict)
    for p,ids in issued["panels"].items():
        proposal=plan["proposals"][p]
        choices["full"][p]=ids
        choices["default"][p]=[p+"2"]
        for name,source in (("design_qwen","chosen"),("design_draw","control")):
            suggestion=proposal[source]
            extra,=[i for i in ids if all(issued["visible"][i][k]==v for k,v in suggestion.items())]
            choices[name][p]=[extra,p+"2"]
        for m,curves in issued["predictions"].items():
            est={r:curves[r][-1] for r in ids}
            for k in (1,2,3):
                choices[f"{m}_{k}"][p]=sorted(ids,key=lambda i:(est[i],i))[:k]
            if m=="blend_half":
                pair,retain=shortlist(ids,est,issued["radii"])
                check(pair==issued["screen"][p],"Live rule drift")
                choices["uncertain2"][p]=pair
                choices["overlap"][p]=retain
            if m=="current":
                cosine=[i for i in ids if issued["visible"][i]["schedule"]=="cosine"]
                for k in (1,2):
                    choices[f"current_cosine_{k}"][p]=sorted(cosine,key=lambda i:(est[i],i))[:k]
        for arm,scores in llm.items():
            members=issued["screen"][p] if "short" in arm else ids
            check(all(len(scores[i])==len(ORDERS) for i in members),"Missing ordering")
            ranked=sorted(members,key=lambda i:(sum(scores[i])/len(ORDERS),i))
            choices[arm][p]=ranked[:1]
            choices[arm+"_2"][p]=ranked[:2]
    return dict(choices)


def seal(root):
    issued=read(root/"issued.json")
    check(all(issued[k]==v for k,v in issue(root).items() if k not in ("created","cpu_wall_s")),"Forecast drift")
    plan=read(root/"plan.json")
    llm,receipts=ranking_data(root,issued)
    receipts.update(issued["prefix"])
    receipts["prefix-wave.json"]=file_sha(root/"prefix-wave.json")
    return dict(created=now(),plan=file_sha(root/"plan.json"),issued=file_sha(root/"issued.json"),receipts=receipts,
                llm=llm,choices=decide(plan,issued,llm),code=file_sha(__file__),
                proposals=prospective(plan),extra=file_sha("scripts/transfer_extra.py"),recalibration=file_sha("scripts/simulation_recalibrate.py"),
                staged="Keep 3/6 at 20%, then 1/3 at 50% by current loss or the frozen hybrid shortlist followed by current loss. Tie by ID.",
                secondary=dict(dense=file_sha("scripts/transfer_dense.py"),
                  design="Repeat validation endpoint on all complete 64-byte chunks. Report ranking sensitivity and "
                  "loss incurred by actually deploying the primary-selected run. Keep the original primary."))


if __name__=="__main__":
    root=Path(sys.argv[1])
    check(not (root/"final").exists(),"Only issue decisions before suffixes")
    if sys.argv[2]=="issue":
        write_json(root/"issued.json",issue(root))
    elif sys.argv[2]=="seal":
        write_json(root/"gate.json",seal(root))
    else:
        raise ValueError("Expected issue or seal")
