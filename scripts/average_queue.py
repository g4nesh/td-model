"""Test a calibrated single optimizer with rolling checkpoint averages."""
import fcntl
import math
from pathlib import Path
import random
from statistics import fmean
import subprocess
import sys
import time
import traceback

from scripts import cold_queue as cold, retained_queue as retained
from scripts.overnight_dev import check, engine, parallel, read, row, save, sha
from scripts.retained_policy import WIDE

books = cold.books
ROOT = Path("runs/average-2026-12-30")
SOURCES = ["scripts/average_queue.py", "docs/averaged-checkpoints.md"]
NAMES = ("single", "singleAvg", "defaultAvg", "wide6", "wideAvg")


def cases(dev=False):
    out = []
    for c in cold.cases(dev):
        if c["rep"] == 2:
            continue
        seed = c["seed"]+230000
        names = list(NAMES)
        random.Random(seed).shuffle(names)
        out.append(dict(c, width=512, depth=8, seed=seed, train_bytes=180000, order=names,
                        key="average-"+c["key"]))
    random.Random(3902).shuffle(out)
    return out


def contract(source):
    return dict(source=source, files={p:sha(p) for p in SOURCES}, development=cases(True),
                confirmation=cases(), primary="singleAvg", references=["wide6","wideAvg"],
                margin=.005, one_sided_alpha=.05, prior=sha(cold.ROOT/"freeze.json"))


def freeze():
    subprocess.run(["git","diff","--exit-code","HEAD","--",*SOURCES], check=True)
    subprocess.run(["git","ls-files","--error-unmatch","--",*SOURCES], check=True, stdout=subprocess.DEVNULL)
    save(ROOT/"freeze.json",contract(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(sha(ROOT/"freeze.json"))


def settings():
    check(read(ROOT/"freeze.json")==contract(read(ROOT/"freeze.json")["source"]), "Changed protocol")
    cold.settings()


def indices(c, name, rate):
    check(name in NAMES and rate in WIDE, "Invalid policy")
    pool = WIDE if name.startswith("wide") else [.0026 if name=="defaultAvg" else rate]
    return [next(i for i,r in enumerate(c["configs"]) if r["lr"]==lr) for lr in pool]


def stop(curve):
    # Raw validations including initialization. The earliest minimum wins.
    p = len(curve)-1
    return p==20 or p-curve.index(min(curve[1:]),1)>=2


def paths(c,name):
    return [ROOT/f"{k}/{c['key']}/{name}.json" for k in ("picks","scores")]


def smoother(trial, recent, raw):
    """Leave optimizer buffers and parameters intact for the next update."""
    model = trial.model
    recent.append(raw)
    del recent[:-3]
    if len(recent)<2:
        return
    torch = engine._torch()
    try:
        for n in range(2,len(recent)+1):
            with torch.no_grad():
                for key, p in model.named_parameters():
                    p.copy_(torch.stack([state[key] for state in recent[-n:]]).mean(0))
            yield n, (trial._score(trial.probes).view(2,128).mean(1)/64).tolist()[1]
    finally:
        model.load_state_dict(raw)


def snapshot(trial):
    return {k:v.detach().clone() for k,v in trial.model.state_dict().items()}


def run_one(c,name,rate=None,dev=False):
    start,tick = time.time(),time.perf_counter()
    data = books.load_subset(c)[0]
    receipts, extra, live = {},{},{}
    best,weights = (math.inf,-1,-1,-1), None
    try:
        for i in indices(c,name,rate):
            trial = live[i] = engine.Live(row(c,i),data)
            recent = []
            for pct in range(5,101,5):
                rec = receipts[str(i)] = trial.advance(pct)
                point = rec["validation"][-1],i,pct,1
                if point < best:
                    best = point
                    if not dev:
                        weights = snapshot(trial)
                if name.endswith("Avg"):
                    for n,loss in smoother(trial,recent,snapshot(trial)):
                        check(0 < loss < math.inf, "Invalid averaged model")
                        extra[f"{i}-{pct}-{n}"] = loss
                        if (loss,i,pct,n) < best:
                            best,weights = (loss,i,pct,n),snapshot(trial)
                if name.startswith("wide") and stop(rec["validation"]):
                    break
        if not dev:
            pick,score = paths(c,name)
            value,i,pct,n = best
            winner = live[i]
            winner.model.load_state_dict(weights)
            check((winner._score(winner.probes).view(2,128).mean(1)/64).tolist()[1]==value,
                  "Selected model validation changed")
            save(pick,dict(binding=sha(ROOT/"freeze.json"), key=c["key"], name=name,
                           receipts=receipts, extra=extra, best=best, start=start,
                           weights=engine.kernel._digest(winner.model.state_dict()),locked=time.time()))
            test = books.load_test(c["dataset"])
            loss = retained.Inference(winner,pct).test_prefix(test,pct)
            digest = engine.train._bytes_sha(test)
            del weights,recent
    finally:
        for trial in live.values():
            trial.close()
        engine.train._sync("cuda")
    seconds = time.perf_counter()-tick
    if dev:
        save(calibration_file(c),dict(dataset=c["dataset"],key=c["key"],receipts=receipts,
                                      seconds=seconds,ended=time.time()))
    else:
        save(score,dict(pick=sha(pick),loss=loss,test_sha=digest,seconds=seconds,end=time.time()))
    print(c["gpu"],c["key"],name,round(seconds,3),time.time(),flush=True)


def validate(c, name, rate, receipts, extra, seconds, shared):
    raw = books.load_subset(c)[0]
    hashes = {k:engine.train._bytes_sha(v) for k,v in raw.items()}
    expected = indices(c,name,rate)
    check(set(receipts)==set(map(str,expected)) and
          0<sum(r["elapsed_s"] for r in receipts.values())<=seconds+.001 and seconds<math.inf,
          "Invalid receipts or timing")
    options,keys = [],set()
    for key,r in receipts.items():
        i = int(key)
        vals = r["validation"]
        m = len(vals)-1
        check(1<=m<=20 and r["row"]==row(c,i) and r["grid"]==list(range(0,80*m+1,80))
              and r["updates"]==80*m and r["targets"]==163840*m and r["eval_targets"]==16384*(1+m)
              and r["runtime"]["backend"]=="cuda" and r["runtime"]["gpu"]==str(c["gpu"])
              and r["parameters"]==engine.parameters("swiglu",512,8) and len(r["telemetry"])==m
              and r["data_sha256"]==hashes and "test_loss" not in r and len(r["train"])==m+1
              and all(0<x<math.inf for x in vals+r["train"]), "Invalid fit")
        for j,v in enumerate(vals):
            pair = v,r["train"][j]
            check(shared.setdefault((i,j),pair)==pair, "Raw curve drift")
            if j:
                check((stop(vals[:j+1]) if name.startswith("wide") else j==20)==(j==m),
                      "Incorrect stopping point")
                options.append((v,i,j*5,1))
                if name.endswith("Avg"):
                    for n in range(2,min(j,3)+1):
                        k=f"{i}-{5*j}-{n}"
                        keys.add(k)
                        a=extra[k]
                        check(0<a<math.inf and shared.setdefault(k,a)==a, "Average drift")
                        options.append((a,i,j*5,n))
    check(set(extra)==keys,"Unaccounted evaluations")
    return min(options)


def calibration_file(c):
    return ROOT/f"dev/{c['key']}.json"


def fit(values):
    tables=[]
    for r in values:
        table = {v["row"]["lr"]:min(v["validation"][1:]) for v in r["receipts"].values()}
        check(set(table)==set(WIDE), "Incomplete calibration")
        tables.append(table)
    check(len(tables)==2 and len({r["dataset"] for r in values})==2,"Missing calibration work")
    return min(WIDE,key=lambda lr:(fmean(tab[lr] for tab in tables),lr))


def selectors(write=False):
    paths_by_rep = [[calibration_file(c) for c in cases(True) if c["rep"]==rep] for rep in range(2)]
    inputs={str(p):sha(p) for group in paths_by_rep for p in group}
    for c in cases(True):
        r=read(calibration_file(c))
        check(r["dataset"]==c["dataset"] and r["key"]==c["key"],"Wrong calibration")
        validate(c,"wide6",WIDE[0],r["receipts"],{},r["seconds"],{})
    p=ROOT/"selectors.json"
    if write and not p.exists():
        check(not (ROOT/"picks").exists(), "Late fit")
        results=[]
        for group in paths_by_rep:
            t=time.perf_counter()
            rate=fit([read(v) for v in group])
            results.append(dict(lr=rate,fit_seconds=time.perf_counter()-t))
        save(p,dict(ended=time.time(),frozen=sha(ROOT/"freeze.json"),inputs=inputs,results=results))
    lock=read(p)
    check(lock["inputs"]==inputs and lock["frozen"]==sha(ROOT/"freeze.json") and len(lock["results"])==2,
          "Changed calibration")
    overhead=[]
    for rep,record in enumerate(lock["results"]):
        data=[read(v) for v in paths_by_rep[rep]]
        check(record["lr"]==fit(data) and record["fit_seconds"]>0 and
              all(r["ended"]<=lock["ended"] for r in data),"Invalid selector")
        charges=[v for r in data for v in r["receipts"].values()]
        overhead.append(dict(rep=rep,seconds=sum(r["seconds"] for r in data)+record["fit_seconds"],
                             targets=sum(v["targets"] for v in charges),
                             eval_targets=sum(v["eval_targets"] for v in charges)))
    return lock,overhead


def worker(phase,g):
    settings()
    for opt in ("adam","adamw"):
        f = dict(row(cases(True)[0],0),optimizer=opt,wd=.075 if opt=="adamw" else .0001)
        out = engine.preflight(f)
        p = ROOT/f"profile/{phase}-{g}-{opt}.json"
        if not p.exists():
            save(p,dict(out,config=f))
    if phase=="calibrate":
        for c in cases(True):
            if c["gpu"]==g and not calibration_file(c).exists():
                run_one(c,"wide6",WIDE[0],dev=True)
        return
    lock,_=selectors()
    for c in cases():
        if c["gpu"]!=g:
            continue
        for name in c["order"]:
            pick,score=paths(c,name)
            if score.exists():
                continue
            if pick.exists():
                dest = ROOT/f"attempts/{time.time_ns()}-{pick.stem}.json"
                dest.parent.mkdir(exist_ok=True)
                pick.rename(dest)
            run_one(c,name,lock["results"][c["rep"]]["lr"])


def audit():
    settings()
    for phase in ("calibrate","evaluate"):
        for opt in ("adam","adamw"):
            prof=[read(ROOT/f"profile/{phase}-{g}-{opt}.json") for g in (0,1)]
            check(all(v["status"]=="passed" and v["runtime"]["gpu"]==str(g)
                      for g,v in enumerate(prof)) and prof[0]["state_sha256"]==prof[1]["state_sha256"],
                  "Preflight drift")
    lock,overhead=selectors()
    rows,files=[],{}
    last=[lock["ended"]]*2
    for c in cases():
        test=books.load_test(c["dataset"])
        digest=engine.train._bytes_sha(test)
        shared={}
        rate=lock["results"][c["rep"]]["lr"]
        for name in c["order"]:
            pick,score=paths(c,name)
            r,v=read(pick),read(score)
            check(r["binding"]==sha(ROOT/"freeze.json") and r["key"]==c["key"] and r["name"]==name
                  and v["pick"]==sha(pick) and v["test_sha"]==digest and 0<v["loss"]<math.inf
                  and last[c["gpu"]] <= r["start"] <= r["locked"] <= v["end"]
                  and abs(v["end"]-r["start"]-v["seconds"])<1 and len(r["weights"])==64,
                  "Drift or overlapping jobs")
            last[c["gpu"]]=v["end"]
            best=validate(c,name,rate,r["receipts"],r["extra"],v["seconds"],shared)
            pair=r["weights"],v["loss"]
            check(list(best)==r["best"] and shared.setdefault(best,pair)==pair,"Changed winner")
            value,i,pct,n=best
            rs=r["receipts"]
            rows.append(dict(dataset=c["dataset"], name=name, rep=c["rep"], seed=c["seed"], gpu=c["gpu"],
                             seconds=v["seconds"],targets=sum(a["targets"] for a in rs.values()),
                             eval_targets=sum(a["eval_targets"] for a in rs.values())+
                             16384*(1+len(r["extra"]))+64*((len(test)-1)//64),
                             test_loss=v["loss"],choice=i,pct=pct,window=n,lr=c["configs"][i]["lr"],
                             fits=len(rs),weights=r["weights"],validation=value))
            for p in (pick,score):
                files[str(p.relative_to(ROOT))]=sha(p)
    check(len(files)==sum(len(list((ROOT/k).glob("*/*.json"))) for k in ("picks","scores")),
          "Unexpected files")
    save(ROOT/"sealed.json",dict(files=files,selectors=sha(ROOT/"selectors.json")))
    save(ROOT/"verified.json",dict(sealed=sha(ROOT/"sealed.json"),ledger=retained.q.fingerprint(rows)))
    print("Verified",len(rows),sha(ROOT/"verified.json"),flush=True)
    return rows,overhead


def run():
    with (ROOT/"controller.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings()
        check(read(cold.ROOT/"verified.json")["sealed"]==sha(cold.ROOT/"sealed.json"),"Pending jobs")
        for book in books.CORPORA:
            books.audit_dataset(book)
        if not (ROOT/"selectors.json").exists():
            parallel("scripts.average_queue","calibrate")
        selectors(write=True)
        parallel("scripts.average_queue","evaluate")
        audit()


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd in ("calibrate","evaluate"):
        worker(cmd,int(sys.argv[2]))
    elif cmd=="freeze":
        freeze()
    elif cmd=="audit":
        audit()
    elif cmd=="run":
        try:
            run()
        except Exception:
            save(ROOT/f"attempts/{time.time_ns()}.json",dict(when=time.time(),error=traceback.format_exc()))
            raise
    else:
        raise ValueError(cmd)
