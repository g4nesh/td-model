"""Run two prospective GPU panels and audit the choices on untouched bytes.

python -m scripts.portfolio_run runs/portfolio-2026-12-27 A
Each suffix is bound to the full set of rankings issued before any continuation.
"""
from itertools import product
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from scripts import gap_collect, gap_dense, transfer_dense, portfolio_text as text
from tdmodel import gap_engine as ge, gap_forecast as gf, reversal, rate_portfolio as rp
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

RATES = (.00167, .00260, .00410, .00640)
FROZEN = Path("reports/reversal-2026-12-27/fitted.json")
SHA = "17d3af722c91d91ddfba5c0826ef4b6a96a6b2840d577c1016b70aa61962a65c"
SOURCES = (*gap_collect.SOURCES, "scripts/portfolio_run.py", "scripts/portfolio.md",
           "scripts/portfolio_text.py", "scripts/gap_dense.py", "scripts/transfer_dense.py",
           "tdmodel/rate_portfolio.py", "tdmodel/reversal.py", "tdmodel/gap_forecast.py",
           "tdmodel/horizon_metrics.py")
STAGES = ("prefix", "selected", "rest", "test")


def design(series):
    data, width, seed = {"A": (("monte","david"),128,720000),
                         "B": (("darwin","python"),192,730000)}[series]
    panels, rows = {}, {}
    for j,(arch,name,h,n) in enumerate(product(("causal_mixer","ema_ssm"), data,(2560,5120),(5,20))):
        for rep in (0,1):
            p = f"{series}{j:02d}{rep}"
            ids = panels[p] = [p+c for c in "abcd"]
            rates = list(RATES)
            random.Random(seed+2*j+rep).shuffle(rates)
            for i,lr in zip(ids,rates):
                rows[i] = dict(run_id=i, dataset=name, architecture=arch, cell=arch,
                               steps=h, width=width, parameters=ge.parameters(arch,width),
                               train_bytes=512*h//n, seed=seed+2*j+rep, lr=lr, wd=.075, schedule="cosine")
                ge.config(rows[i])
    return panels, rows


def profiles(root):
    result = {}
    for gpu,arch,w in product(("0","1"),("causal_mixer","ema_ssm"),(128,192)):
        p = root/"preflight"/gpu/f"{arch}-{w}.json"
        d = read(p)
        check(d["status"]=="passed" and d["atol"]==0 and d["gpu"]==gpu
              and d["engine"]==file_sha(ge.__file__) and d["parameters"]==ge.parameters(arch,w)
              and d["curve"][-1]["value"]<d["curve"][0]["value"]
              and d["checkpoint_sha256"]==file_sha(p.with_suffix(".pt")), "Invalid profile")
        result[str(p.relative_to(root))] = file_sha(p)
    return result


def prepare(folder):
    panels,rows = design(folder.name)
    check(file_sha(FROZEN)==SHA, "Original fits changed")
    write_json(folder/"fit.json", dict(old=read(FROZEN),new=rp.fit()))
    write_json(folder/"plan.json",dict(panels=panels,rows=rows,
        profiles=profiles(folder.parent), frozen=SHA, fit=file_sha(folder/"fit.json"),
        sources={f:file_sha(f) for f in SOURCES},
        corpora={s:text.audit_dataset(s) for s in sorted({r["dataset"] for r in rows.values()})},
        created=now()))


def rank(model, panel, arch):
    """Only the recipe and paired loss measurements up to 20% enter ranking."""
    ids = sorted(panel, key=lambda i:panel[i]["lr"])
    row = panel[ids[0]]
    low = row["steps"]*512 < 10*row["train_bytes"]
    # Use ascending order within the high-reuse pairs. A new family gets the middle two.
    order = (3,2,1,0) if low else ((0,1,2,3) if arch=="ema_ssm" else (1,2,0,3))
    orders = rp.predict(model["new"],panel)
    orders["three_case"] = [ids[j] for j in order]
    orders["early"] = sorted(ids,key=lambda i:panel[i]["validation"][-1])
    preds = {}
    for i,x in panel.items():
        check(len(x["train"])==len(x["validation"])==5,"Suffix not allowed")
        preds[i] = {**reversal.predict(model["old"]["model"],x),**gf.predict(model["old"]["gap"],x)}
    for name in preds[ids[0]]:
        orders[name] = sorted(ids,key=lambda i:preds[i][name]["validation"])
    for key, base in {
        "borda":("reversal_split","reversal_no_reuse","rp_paired","rp_local","gap_ratio"),
        "guarded":("three_case","three_case","reversal_split","rp_paired","early"),
        "speed_vote":("rp_gain","rp_rank","rp_relative","rp_shrink","rp_local_curves")}.items():
        orders[key] = sorted(ids,key=lambda i:sum(orders[m].index(i) for m in base))
    check(all(sorted(v)==sorted(ids) for v in orders.values()), "Invalid ranking")
    return orders, preds


def seal(folder, plan):
    check(not (folder/"final").exists(),"No continuations before issue")
    model = read(folder/"fit.json")
    digest = file_sha(folder/"plan.json")
    inputs, forecasts, bindings, rankings = {},{},{},{}
    start = time.monotonic()
    for p,ids in plan["panels"].items():
        panel = {}
        for i in ids:
            src = folder/"prefix"/(i+".json")
            row = plan["rows"][i]
            rec = read(src)
            check(rec["row"]==row and rec["plan"]==digest and rec["stage"]=="prefix"
                  and rec["updates"]*5==row["steps"] and rec["gate"] is None, "Invalid observation")
            panel[i] = dict(train=rec["train"], validation=rec["validation"],
                            **{k:row[k] for k in gf.INPUT_KEYS-{"train","validation"}})
            bindings[i] = file_sha(src)
        orders, est = rank(model,panel,plan["rows"][ids[0]]["architecture"])
        for m,order in orders.items():
            rankings.setdefault(m,{})[p] = order
        forecasts.update(est)
        inputs.update(panel)
    write_json(folder/"issued.json",dict(inputs=inputs,forecasts=forecasts,seconds=time.monotonic()-start))
    write_json(folder/"gate.json",dict(rankings=rankings,plan=digest,prefix=bindings,
                                     issued=file_sha(folder/"issued.json"),created=now()))


def allocation(plan,stage,gate=None):
    work = [[] for _ in range(8)]
    for p,ids in sorted(plan["panels"].items()):
        j,rep = int(p[1:3]),int(p[-1])
        chosen = ids
        if stage!="prefix":
            order = gate["rankings"]["reversal_split"][p]
            check(sorted(order)==sorted(ids),"Missing or repeated candidates")
            chosen = {"selected":order[:2],"rest":order[2:],"test":ids}[stage]
        work[4*rep+((j%4)^(j//4))].extend(chosen)
    for n,batch in enumerate(work):
        random.Random(893+n).shuffle(batch)
    return work


def worker(folder, stage, idx, digest):
    check(os.environ["CUDA_VISIBLE_DEVICES"]==str(idx//4), "Wrong GPU")
    plan = read(folder/"plan.json")
    check(all(file_sha(k)==v for k,v in plan["sources"].items()),"Source drift")
    gate = None
    if stage!="prefix":
        gate = read(folder/"gate.json")
        check(gate["plan"]==file_sha(folder/"plan.json") and gate["issued"]==file_sha(folder/"issued.json"),
              "Gate mismatch")
    check(digest==file_sha(folder/("gate.json" if gate else "plan.json")),"Stage drift")
    cache = {}
    for i in allocation(plan,stage,gate)[idx]:
        row = plan["rows"][i]
        key = row["dataset"],row["train_bytes"]
        if key not in cache:
            cache[key] = text.load_subset(row)
        data,meta = cache[key]
        check(meta["manifest_sha256"]==plan["corpora"][key[0]]["manifest_sha256"],"Wrong data")
        if gate:
            check(file_sha(folder/"prefix"/(i+".json"))==gate["prefix"][i],"Prefix changed")
        if stage=="test":
            evaluate_test(folder,row,digest,data,meta)
        else:
            gap_collect.train(folder,row,stage,digest,data,meta)


def evaluate_test(folder,row,digest,data,meta):
    import torch
    i = row["run_id"]
    path = folder/"final"/(i+".pt")
    final = read(path.with_suffix(".json"))
    check(final["checkpoint_sha256"]==file_sha(path) and final["gate"]==digest
          and final["data"]==meta and row==final["row"],"Invalid checkpoint")
    obj = ge.engine(ge.config(row),data,torch.load(path,map_location="cpu",weights_only=False))
    v,t = gap_dense.replay_endpoints(obj,final,row)
    obj.data = dict(data,validation=text.load_test(row["dataset"]))
    score = transfer_dense.dense_loss(obj)
    write_json(folder/"test"/(i+".json"),dict(gate=digest, checkpoint=file_sha(path),
               validation=v,train=t,test=score,completed=now()))


def wave(folder,stage,plan):
    start,created = time.monotonic(),now()
    gate = None if stage=="prefix" else read(folder/"gate.json")
    digest = file_sha(folder/("gate.json" if gate else "plan.json"))
    work = allocation(plan,stage,gate)
    if stage!="rest":
        (folder/("final" if stage=="selected" else stage)).mkdir()
    procs = []
    for idx in range(8):
        with (folder/"logs"/f"{stage}-{idx}.log").open("x") as f:
            procs.append(subprocess.Popen([sys.executable,"-m","scripts.portfolio_run",str(folder),stage,
                                         str(idx),digest],stdout=f,stderr=subprocess.STDOUT,
                                         env={**os.environ,"CUDA_VISIBLE_DEVICES":str(idx//4)}))
    codes = [p.wait() for p in procs]
    write_json(folder/(stage+"-wave.json"),dict(created=created,completed=now(),work=work,codes=codes,
                                               seconds=time.monotonic()-start,digest=digest))
    check(codes==[0]*8,"Worker failed. Inspect logs before retrying")
    print(now(),folder,stage,"complete",flush=True)


def run(folder):
    folder.mkdir()
    (folder/"logs").mkdir()
    prepare(folder)
    plan = read(folder/"plan.json")
    for stage in STAGES:
        check(file_sha(folder/"fit.json")==plan["fit"],"Fit drift")
        wave(folder,stage,plan)
        if stage=="prefix":
            seal(folder,plan)


if __name__=="__main__":
    if len(sys.argv)==5:
        worker(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
    else:
        for name in sys.argv[2:]:
            run(Path(sys.argv[1])/name)
