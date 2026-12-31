"""Prospective test of the checkpoint-aware optimizer ranker on two GPUs."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import subprocess
import sys
import time
import traceback

from scripts import matched_text as books, overnight_fit as engine
from scripts.average_replay import table
from tdmodel.horizon_metrics import check, read, sha

ROOT = Path("runs/matched-2026-12-30")
MODELS = {"s640": ("swiglu", 640, 8), "g768": ("gelu", 768, 10)}
SOURCES = sorted(set(engine.train.SOURCES) | {
    "scripts/"+p+".py" for p in ("matched_queue", "matched_text", "matched_report", "average_report",
                                  "average_replay", "check_direct_costs", "scale_text", "portfolio_text",
                                  "overnight_fit", "scale_kernel", "long_text", "retrieval_fast", "transfer_data")
} | {"docs/matched-search.md", "catalog/matched-text-20261230/sources.json"})
WIDE = (.0002, .00055, .00075, .0026, .00175, .0031)
PRIOR = (.00175, .0031)
FIXED = (.0002, .0031)
PRIMARY = "matched2"
REFS = ("fixed2", "wide6")
ARMS = (PRIMARY, "matched1", "capped1", "capped2", "raw2", "prior1", "prior2", "early1", *REFS)
REPS = (0, 1)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
    if path.exists():
        check(path.read_bytes() == buf, f"Receipt changed {path}")
        return
    tmp = path.with_suffix(f".{time.time_ns()}.json")
    tmp.write_bytes(buf)
    os.replace(tmp, path)


def cases(dev=False):
    jobs = []
    for book in books.DEVELOPMENT if dev else books.CONFIRMATION:
        j = books.CORPORA.index(book)
        for m, (model, (arch, width, depth)) in enumerate(MODELS.items()):
            for rep in REPS:
                seed = 1630000 + j*100 + m*10 + rep
                names = list(ARMS)
                random.Random(seed).shuffle(names)
                jobs.append(dict(model=model, architecture=arch, width=width, depth=depth,
                                 key=f"{book}-{model}-{rep}", dataset=book, order=names,
                                 steps=1600, train_bytes=180000, seed=seed, rep=rep, gpu=(j+m+rep)%2))
    random.Random(8819).shuffle(jobs)
    return jobs


def row(c, i):
    lr = WIDE[i]
    return dict(run_id=f"{c['key']}-{i}", optimizer="adam" if i<2 else "adamw",
                wd=.0001 if i<2 else (.075 if i<4 else .2), lr=lr, batch=32,
                **{k: c[k] for k in ("dataset","architecture","width","depth","seed","train_bytes","steps")})


def contract(source):
    check(sha("scripts/average_replay.py") ==
          "fdc32852fc26d79dcdeb46880115f66947c9ced2aaf9886e998e1f290c9bc6af", "Changed replay rule")
    return dict(source=source, files={p: sha(p) for p in SOURCES}, development=cases(True),
                confirmation=cases(), primary=PRIMARY, references=list(REFS), rates=list(WIDE),
                names=list(ARMS), margin=.005, one_sided_alpha=.05)


def freeze():
    subprocess.run(["git","diff","--exit-code","HEAD","--",*SOURCES], check=True)
    subprocess.run(["git","ls-files","--error-unmatch","--",*SOURCES], check=True, stdout=subprocess.DEVNULL)
    check(not (ROOT/"dev").exists(), "Calibration has started")
    save(ROOT/"freeze.json", contract(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(sha(ROOT/"freeze.json"))


def settings():
    f = read(ROOT/"freeze.json")
    check(f == contract(f["source"]), "Source or preregistration drift")


def fit(records):
    """Both books contribute equally. Rank by validation only, then by lower rate."""
    check(len(records)==2 and len({r["dataset"] for r in records})==2, "Need two calibration works")
    panels = [table(d) for d in records]
    check(all(t.keys() == set(WIDE) for t in panels), "Calibration menu changed")

    def rank(obj):
        return sorted(WIDE, key=lambda r: (fmean(t[r][obj][0] for t in panels), r))

    ranking = rank("averaged")
    caps = [min(100, 5 + max(t[r]["averaged"][2] for t in panels)) for r in ranking]
    return dict(ranking=ranking, raw=rank("raw"), caps=caps)


def plan(name, policy):
    check(name in ARMS, "Unknown arm")
    menus = {"wide6": WIDE, "fixed2": FIXED, "prior1": PRIOR[:1], "prior2": PRIOR, "early1": PRIOR[:1]}
    rates = menus.get(name)
    if rates is None:
        rates = policy["raw" if name=="raw2" else "ranking"][:int(name[-1])]
    limits = policy["caps"] if name.startswith("capped") else [50 if name=="early1" else 100]*len(rates)
    return {WIDE.index(r): limits[j] for j,r in enumerate(rates)}


def stop(curve):
    m = len(curve)-1
    return m==20 or m-curve.index(min(curve[1:]),1)>=2


def paths(c,name):
    return [ROOT/f"{k}/{c['key']}/{name}.json" for k in ("picks","scores")]


def calibration_file(c):
    return ROOT/f"dev/{c['key']}.json"


class Inference:
    """Expose the selected checkpoint to the same scorer with no training API."""
    _score = engine.Live._score
    test_prefix = engine.Live.test_prefix

    def __init__(self, winner, pct):
        self.model, self.device = winner.model, winner.device
        self.hashes, self.row = winner.hashes, winner.row
        self.step = self.row["steps"]*pct//100
        self.closed = False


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


def run_one(c, name, policy=None, dev=False):
    start, tick = time.time(), time.perf_counter()
    data = books.load_subset(c)[0]
    receipts, extra, live = {}, {}, {}
    best, weights = (math.inf,-1,-1,-1), None
    try:
        for i,limit in plan(name,policy).items():
            trial = live[i] = engine.Live(row(c,i), data)
            recent = []
            for pct in range(5,limit+1,5):
                rec = receipts[str(i)] = trial.advance(pct)
                current = snapshot(trial)
                point = rec["validation"][-1],i,pct,1
                if point < best:
                    best, weights = point, current
                for n,loss in smoother(trial,recent,current):
                    check(0 < loss < math.inf, "Invalid average")
                    extra[f"{i}-{pct}-{n}"] = loss
                    if (loss,i,pct,n) < best:
                        best, weights = (loss,i,pct,n), snapshot(trial)
                if stop(rec["validation"]):
                    break
        info = dict(binding=sha(ROOT/"freeze.json"), key=c["key"], dataset=c["dataset"],
                    name=name, receipts=receipts, extra=extra, best=best, start=start)
        if not dev:
            pick, score = paths(c,name)
            value,i,pct,n = best
            winner = live[i]
            winner.model.load_state_dict(weights)
            check((winner._score(winner.probes).view(2,128).mean(1)/64).tolist()[1]==value,
                  "Selected validation changed")
            save(pick,dict(info, selector=sha(ROOT/"selectors.json"),
                           weights=engine.kernel._digest(winner.model.state_dict()), locked=time.time()))
            test = books.load_test(c["dataset"])
            loss = Inference(winner,pct).test_prefix(test,pct)
            digest = engine.train._bytes_sha(test)
    finally:
        for trial in live.values():
            trial.close()
        engine.train._sync("cuda")
    seconds = time.perf_counter()-tick
    if dev:
        save(calibration_file(c),dict(info, seconds=seconds, ended=time.time()))
    else:
        save(score,dict(pick=sha(pick),loss=loss,test_sha=digest,seconds=seconds,end=time.time()))
    print(c["gpu"],c["key"],name,round(seconds,3),time.time(),flush=True)


def validate(c, name, policy, record, seconds, shared):
    raw = books.load_subset(c)[0]
    hashes = {k:engine.train._bytes_sha(v) for k,v in raw.items()}
    expected = plan(name, policy)
    receipts, extra = record["receipts"], record["extra"]
    check(record["name"]==name and record["dataset"]==c["dataset"] and record["key"]==c["key"]
          and record["binding"]==sha(ROOT/"freeze.json") and set(receipts)==set(map(str,expected))
          and 0<sum(r["elapsed_s"] for r in receipts.values())<=seconds+.001 and seconds<math.inf,
          "Invalid receipts or timing")
    options,keys = [],set()
    for key,r in receipts.items():
        i = int(key)
        vals = r["validation"]
        m = len(vals)-1
        check(1<=m<=20 and r["row"]==row(c,i) and r["grid"]==list(range(0,80*m+1,80))
              and r["updates"]==80*m and r["targets"]==163840*m and r["eval_targets"]==16384*(1+m)
              and r["runtime"]["backend"]=="cuda" and r["runtime"]["gpu"]==str(c["gpu"])
              and r["parameters"]==engine.parameters(*MODELS[c["model"]]) and len(r["telemetry"])==m
              and r["data_sha256"]==hashes and "test_loss" not in r and len(r["train"])==m+1
              and all(0<x<math.inf for x in vals+r["train"]), "Invalid fit")
        for j,v in enumerate(vals):
            pair = v,r["train"][j]
            check(shared.setdefault((i,j),pair)==pair, "Raw curve drift")
            if j:
                check((stop(vals[:j+1]) or j*5==expected[i])==(j==m), "Incorrect stop")
                options.append((v,i,j*5,1))
                for n in range(2,min(j,3)+1):
                    k=f"{i}-{5*j}-{n}"
                    keys.add(k)
                    a=extra[k]
                    check(0<a<math.inf and shared.setdefault(k,a)==a, "Average drift")
                    options.append((a,i,j*5,n))
    check(set(extra)==keys and list(min(options))==record["best"],"Unpaid or altered selection")
    return min(options)


def costs(r):
    fits = list(r["receipts"].values())
    return dict(targets=sum(d["targets"] for d in fits),
                eval_targets=sum(d["eval_targets"] for d in fits)+16384*len(r["extra"]))


def selectors(write=False):
    groups = {}
    inputs = {}
    for c in cases(True):
        p = calibration_file(c)
        r = read(p)
        validate(c,"wide6",None,r,r["seconds"],{})
        check(0<r["seconds"] and abs(r["ended"]-r["start"]-r["seconds"])<1, "Calibration timing")
        inputs[str(p)] = sha(p)
        groups.setdefault((c["model"],c["rep"]),[]).append(p)
    path = ROOT/"selectors.json"
    if write and not path.exists():
        check(not (ROOT/"picks").exists(), "Late calibration")
        results = []
        for (model,rep),paths_ in sorted(groups.items()):
            tick = time.perf_counter()
            rule = fit([read(p) for p in paths_])
            results.append(dict(model=model, rep=rep, **rule, fit_seconds=time.perf_counter()-tick))
        save(path, dict(frozen=sha(ROOT/"freeze.json"), inputs=inputs, results=results, ended=time.time()))
    lock = read(path)
    check(lock["inputs"]==inputs and lock["frozen"]==sha(ROOT/"freeze.json")
          and len(lock["results"])==len(groups)==4, "Changed selector inputs")
    overhead = []
    for (model,rep),record in zip(sorted(groups),lock["results"],strict=True):
        data = [read(p) for p in groups[model,rep]]
        check(record==dict(model=model,rep=rep,**fit(data),fit_seconds=record["fit_seconds"])
              and 0<record["fit_seconds"]<math.inf and all(r["ended"]<=lock["ended"] for r in data),
              "Changed ranking")
        overhead.append(dict(model=model,rep=rep,seconds=sum(r["seconds"] for r in data)+record["fit_seconds"],
                             **{k:sum(costs(r)[k] for r in data) for k in ("targets","eval_targets")}))
    return lock, overhead


def rule_for(lock,c):
    return next(v for v in lock["results"] if (v["model"],v["rep"])==(c["model"],c["rep"]))


def profile_path(model,g,opt):
    return ROOT/f"profile/{model}-{g}-{opt}.json"


def fixture(model,opt):
    c = next(c for c in cases(True) if c["model"]==model)
    return row(c,0 if opt=="adam" else 2)


def profiles():
    for model in MODELS:
        for opt in ("adam","adamw"):
            prof = [read(profile_path(model,g,opt)) for g in (0,1)]
            check(all(v["status"]=="passed" and v["runtime"]["gpu"]==str(g)
                      and v["config"]==fixture(model,opt) and v["rtol"]==v["atol"]==0
                      for g,v in enumerate(prof)) and prof[0]["state_sha256"]==prof[1]["state_sha256"],
                  "CUDA preflight drift")


def worker(phase,g):
    settings()
    if phase=="profile":
        for model in MODELS:
            for opt in ("adam","adamw"):
                f = fixture(model,opt)
                out = engine.preflight(f)
                p = profile_path(model,g,opt)
                if not p.exists():
                    save(p,dict(out,config=f))
                check(read(p)["state_sha256"]==out["state_sha256"], "Preflight changed on restart")
                print(g,model,opt,out["status"],out["projected_fit_s"],flush=True)
        return
    profiles()
    if phase=="calibrate":
        for c in cases(True):
            if c["gpu"]==g and not calibration_file(c).exists():
                run_one(c,"wide6",dev=True)
        return
    check(phase=="evaluate", "Unknown phase")
    lock,_ = selectors()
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
            run_one(c,name,rule_for(lock,c))


def audit():
    settings()
    profiles()
    lock, overhead = selectors()
    rows, files = [], {}
    last = [lock["ended"]]*2
    for c in cases():
        test = books.load_test(c["dataset"])
        digest = engine.train._bytes_sha(test)
        shared = {}
        for name in c["order"]:
            pick,score = paths(c,name)
            r,v = read(pick),read(score)
            check(v["pick"]==sha(pick) and v["test_sha"]==digest and 0<v["loss"]<math.inf
                  and r["selector"]==sha(ROOT/"selectors.json")
                  and last[c["gpu"]] <= r["start"] <= r["locked"] <= v["end"]
                  and abs(v["end"]-r["start"]-v["seconds"])<1 and len(r["weights"])==64,
                  "Receipt drift or overlapping jobs")
            last[c["gpu"]] = v["end"]
            best = validate(c,name,rule_for(lock,c),r,v["seconds"],shared)
            pair = r["weights"],v["loss"]
            check(shared.setdefault(best,pair)==pair, "Winner drift")
            value,i,pct,n = best
            usage = costs(r)
            usage["eval_targets"] += 16384+64*((len(test)-1)//64)
            rows.append(dict(model=c["model"],dataset=c["dataset"],name=name,rep=c["rep"],
                             seed=c["seed"],gpu=c["gpu"],seconds=v["seconds"],**usage,
                             test_loss=v["loss"],choice=i,pct=pct,window=n,lr=WIDE[i],
                             fits=len(r["receipts"]),weights=r["weights"],validation=value))
            for p in (pick,score):
                files[str(p.relative_to(ROOT))] = sha(p)
    check(len(files)==1920==sum(len(list((ROOT/k).glob("*/*.json"))) for k in ("picks","scores"))
          and len(list((ROOT/"dev").glob("*.json")))==8, "Wrong file count")
    save(ROOT/"sealed.json",dict(files=files, selectors=sha(ROOT/"selectors.json")))
    ledger = hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest()
    save(ROOT/"verified.json",dict(sealed=sha(ROOT/"sealed.json"),ledger=ledger))
    print("Verified",len(rows),sha(ROOT/"verified.json"),flush=True)
    return rows,overhead


def parallel(phase):
    jobs = [subprocess.Popen([sys.executable,"-Bu","-m","scripts.matched_queue",phase,str(g)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),OPENBLAS_NUM_THREADS="1",
                     MKL_NUM_THREADS="1",OMP_NUM_THREADS="2",CUBLAS_WORKSPACE_CONFIG=":4096:8"))
            for g in range(2)]
    codes = [p.wait() for p in jobs]
    check(codes==[0,0], f"{phase} failed {codes}")


def run():
    with (ROOT/"controller.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings()
        for book in books.CORPORA:
            books.audit_dataset(book)
        parallel("profile")
        profiles()
        if not (ROOT/"selectors.json").exists():
            parallel("calibrate")
        selectors(write=True)
        parallel("evaluate")
        audit()


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd in ("profile","calibrate","evaluate"):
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
