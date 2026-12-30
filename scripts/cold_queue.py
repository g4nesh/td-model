"""Fresh campaign using a two-work calibration budget and no historical fit."""
import fcntl
from importlib import util
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from scripts import cold_policy as policy, cold_text as books, retained_queue as retained
from scripts.overnight_dev import check, context, engine, parallel, read, row, save, sha

ROOT = Path("runs/cold-2026-12-30")
SOURCES = ["scripts/cold_"+name+".py" for name in ("queue","policy","text","stats")] + [
    "docs/cold-search.md", "catalog/cold-text-20261230/sources.json"]

# Bind the exact measured checkpoint routine to this study's policy and roots
# in a private module namespace. Leave the original source and globals intact.
_spec = util.find_spec("scripts.retained_queue")
live = util.module_from_spec(_spec)
_spec.loader.exec_module(live)
live.ROOT, live.WIDTH, live.DEPTH = ROOT,384,6
live.policy, live.q = policy, SimpleNamespace(books=books,row=row)


def cases(dev=False):
    worklist = books.DEVELOPMENT if dev else books.CONFIRMATION
    out = []
    for j, work in enumerate(worklist):
        for rep in range(3):
            seed = 950000 + 100*books.CORPORA.index(work) + rep
            rng = random.Random(seed)
            c = context(retained.q.books.DEVELOPMENT[0],"swiglu","optimizer",0)
            groups = [c["configs"][i:i+4] for i in (0,4,8)]
            rng.shuffle(groups)
            order = list(policy.NAMES)
            rng.shuffle(order)
            out.append(dict(c,configs=sum(groups,[]),rep=rep,seed=seed,train_bytes=60000,dataset=work,
                            key=f"cold-{work}-{rep}",gpu=(j+rep)%2,order=order))
    random.Random(395).shuffle(out)
    return out


def contract(source):
    return dict(source=source,files={p:sha(p) for p in SOURCES}, development=cases(True),
                confirmation=cases(), primary="paired", reference="wide6", margin=.005,
                one_sided_alpha=.05,prior=retained.SELECTORS,retained=sha(retained.ROOT/"freeze.json"))


def freeze():
    subprocess.run(["git","diff","--exit-code","HEAD","--",*SOURCES], check=True)
    subprocess.run(["git","ls-files","--error-unmatch","--",*SOURCES], check=True, stdout=subprocess.DEVNULL)
    save(ROOT/"freeze.json",contract(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(sha(ROOT/"freeze.json"))


def settings():
    check(read(ROOT/"freeze.json")==contract(read(ROOT/"freeze.json")["source"]), "Changed protocol")
    return retained.settings()


def calibration_file(c):
    return ROOT/f"dev/{c['key']}.json"


def calibrate(c):
    tick = time.perf_counter()
    data = books.load_subset(c)[0]
    receipts, calls, trials = {},[],{}
    def peek(i,pct):
        if i not in trials:
            trials[i] = engine.Live(row(c,i),data)
        r = receipts[str(i)] = trials[i].advance(pct)
        calls.append([i,pct])
        return {k:list(r[k]) for k in ("train","validation")}
    try:
        policy.decide("wide6",c,peek,None)
    finally:
        for t in trials.values():
            t.close()
        engine.train._sync("cuda")
    save(calibration_file(c),dict(dataset=c["dataset"],key=c["key"],receipts=receipts,calls=calls,
                                  seconds=time.perf_counter()-tick,ended=time.time()))
    print("Calibration",c["key"],time.time(),flush=True)


def read_calibration(c):
    x = read(calibration_file(c))
    rs, calls, paid = x["receipts"],[],{}
    hashes = {k:engine.train._bytes_sha(v) for k,v in books.load_subset(c)[0].items()}
    def peek(i,p):
        calls.append([i,p])
        paid[str(i)]=p
        return {k:rs[str(i)][k][:1+p//5] for k in ("train","validation")}
    policy.decide("wide6",c,peek,None)
    check(len(rs)==6 and calls==x["calls"] and paid.keys()==rs.keys()
          and x["key"]==c["key"] and x["dataset"]==c["dataset"]
          and sum(v["elapsed_s"] for v in rs.values())<=x["seconds"]+.001, "Bad calibration cost")
    for i,v in rs.items():
        check(v["row"]==row(c,int(i)) and v["targets"]==32768*paid[i] and
              v["updates"]==16*paid[i] and v["data_sha256"]==hashes and v["runtime"]["backend"]=="cuda"
              and v["runtime"]["gpu"]==str(c["gpu"]) and v["eval_targets"]==(1+paid[i]//5)*16384
              and len(v["validation"])==1+paid[i]//5 and "test_loss" not in v, "Bad calibration")
    return x


def selectors(write=False):
    inputs = {str(calibration_file(c)):sha(calibration_file(c)) for c in cases(True)}
    binding = sha(ROOT/"freeze.json")
    p = ROOT/"selectors.json"
    if write and not p.exists():
        check(not (ROOT/"picks").exists(), "Late lock")
        for c in cases(True):
            read_calibration(c)
        results = []
        for rep in range(3):
            pair_files = [calibration_file(c) for c in cases(True) if c["rep"]==rep]
            t = time.perf_counter()
            pair = policy.fit([read(f) for f in pair_files])
            results.append(dict(pair=pair,fit_seconds=time.perf_counter()-t))
        save(p,dict(ended=time.time(),frozen=binding,inputs=inputs,results=results))
    lock = read(p)
    check(lock["inputs"]==inputs and lock["frozen"]==binding and len(lock["results"])==3,
          "Calibration changed")
    overhead = []
    for rep,record in enumerate(lock["results"]):
        data = [read_calibration(c) for c in cases(True) if c["rep"]==rep]
        check(record["pair"]==policy.fit(data) and record["fit_seconds"]>0 and
              all(r["ended"]<=lock["ended"] for r in data), "Calibration mismatch")
        charges = [v for r in data for v in r["receipts"].values()]
        overhead.append(dict(rep=rep,seconds=sum(r["seconds"] for r in data)+record["fit_seconds"],
                             targets=sum(v["targets"] for v in charges),
                             eval_targets=sum(v["eval_targets"] for v in charges)))
    return lock,overhead


def worker(phase,g):
    prior = settings()
    for opt in ("adam","adamw"):
        f = dict(row(cases(True)[0],0),optimizer=opt,wd=.075 if opt=="adamw" else .0001)
        out = engine.preflight(f)
        p = ROOT/f"profile/{phase}-{g}-{opt}.json"
        if not p.exists():
            save(p,dict(out,config=f))
    if phase=="calibrate":
        for c in cases(True):
            if c["gpu"]==g and not calibration_file(c).exists():
                calibrate(c)
        return
    lock,_=selectors()
    for c in cases():
        if c["gpu"] != g:
            continue
        for name in c["order"]:
            pick,score=live.paths(c,name)
            if score.exists():
                continue
            if pick.exists():
                dest = ROOT/f"attempts/{time.time_ns()}-{pick.stem}.json"
                dest.parent.mkdir(exist_ok=True)
                pick.rename(dest)
            pair = lock["results"][c["rep"]]["pair"]
            inputs = dict(prior=prior) if name=="probe3pat" else dict(pair=pair) if name in ("paired","single") else {}
            live.run_one(c,name,inputs)


def audit():
    prior = settings()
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
        hashes = {k:engine.train._bytes_sha(v) for k,v in books.load_subset(c)[0].items()}
        test=books.load_test(c["dataset"])
        digest=engine.train._bytes_sha(test)
        shared={}
        for name in c["order"]:
            pick,score=live.paths(c,name)
            check(read(pick)["start"]>=last[c["gpu"]], "Overlapping jobs or early access")
            last[c["gpu"]]=read(score)["end"]
            model=dict(prior=prior,pair=lock["results"][c["rep"]]["pair"])
            record=live.checked(c,name,model,hashes,digest,64*((len(test)-1)//64),shared)
            rows.append(dict(record,rep=c["rep"]))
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
        check(read(retained.ROOT/"verified.json")["sealed"]==sha(retained.ROOT/"sealed.json"), "Pending jobs")
        for book in books.CORPORA:
            books.audit_dataset(book)
        if not (ROOT/"selectors.json").exists():
            parallel("scripts.cold_queue","calibrate")
        selectors(write=True)
        parallel("scripts.cold_queue","evaluate")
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
