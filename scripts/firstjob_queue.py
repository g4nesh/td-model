"""One required six-fit job, then one recipe per subsequent book."""
from __future__ import annotations

import fcntl
import hashlib
from importlib import util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from scripts import firstjob_text as books
from tdmodel.horizon_metrics import check, read, sha

# Keep yesterday's averaging engine and receipt validator byte-for-byte unchanged.
_spec = util.find_spec("scripts.matched_queue")
base = util.module_from_spec(_spec)
_spec.loader.exec_module(base)
ROOT = base.ROOT = Path("runs/firstjob-2026-12-31")
base.books = books
base.MODELS = {"g768": base.MODELS["g768"]}
save = base.save
SOURCES = sorted(set(base.SOURCES) | {"scripts/firstjob_queue.py", "scripts/firstjob_text.py",
                 "tests/test_firstjob_queue.py", "docs/firstjob.md", "catalog/firstjob-text-20261231/sources.json"})
ARMS = ("pilot", "fixed2", "wide6", "default")
ADMIT_SECONDS = 5610


def cases(campaign="main"):
    check(campaign in ("main", "stress"), "Unexpected campaign")
    stress = int(campaign == "stress")
    names = books.CORPORA
    check(len(set(names)) == len(names) == 24, "Corpus size")
    if stress:
        names = names[13:] + names[12:13]
    jobs = []
    for j, dataset in enumerate(names):
        seed = 1770000 + stress*100+j
        order = list(ARMS)
        random.Random(seed).shuffle(order)
        if j < 2:
            order.remove("pilot")
            order.insert(0 if j == 0 else 3, "pilot")
        jobs.append(dict(model="g768", architecture="gelu", width=768, depth=10, steps=1600,
                         train_bytes=60000 if stress else 180000, seed=seed, gpu=(j+stress)%2,
                         dataset=dataset, order=order, key=f"{campaign}-{dataset}",
                         ordinal=j, campaign=campaign))
    return jobs


def plan(name, policy=None):
    check(name in ARMS, "Arm")
    if name == "pilot" and policy is not None:
        check(type(policy) is int and policy in range(6), "Route")
        return {policy: 100}
    indices = {"default": [2], "fixed2": [0,5]}.get(name, range(6))
    return {i: 100 for i in indices}


def fixture(model, opt):
    return base.row(cases()[0], 0 if opt == "adam" else 2)


base.plan, base.fixture = plan, fixture


def contract(source):
    return dict(source=source, files={p: sha(p) for p in SOURCES}, main=cases(), stress=cases("stress"),
                primary="pilot", comparisons=["fixed2","wide6"], diagnostic="default", rates=list(base.WIDE),
                savings=.5, margin=0, stress_admit_s=ADMIT_SECONDS)


def settings():
    f = read(ROOT/"freeze.json")
    check(f == contract(f["source"]), "Study drift")


def freeze():
    subprocess.run(["git","diff","--exit-code","HEAD","--",*SOURCES], check=True)
    subprocess.run(["git","ls-files","--error-unmatch","--",*SOURCES], check=True, stdout=subprocess.DEVNULL)
    check(not (ROOT/"started.json").exists(), "Already started")
    save(ROOT/"freeze.json", contract(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(sha(ROOT/"freeze.json"))


def selector():
    return dict(frozen=sha(ROOT/"freeze.json"), rule="first_validation_winner", campaigns=["main","stress"])


def route_path(c):
    return ROOT/(c["campaign"]+"-route.json")


def lock_route(c, pick):
    check(c["ordinal"] == 0 and pick == base.paths(c,"pilot")[0], "Only first pilot may route")
    r = read(pick)
    check(r["name"] == "pilot" and set(r["receipts"]) == set("012345"), "Incomplete pilot")
    save(route_path(c), dict(pick=sha(pick), choice=r["best"][1], frozen=sha(ROOT/"freeze.json"), locked=time.time()))


def route(c):
    p = base.paths(cases(c["campaign"])[0],"pilot")[0]
    r = read(route_path(c))
    check(r["pick"] == sha(p) and r["choice"] == read(p)["best"][1]
          and r["frozen"] == sha(ROOT/"freeze.json"), "Invalid route")
    return r


def timing(c, name):
    return ROOT/f"timing/{c['key']}/{name}.json"


def measure(c, name):
    pick, score = base.paths(c,name)
    check(not any(p.exists() for p in (pick, score, timing(c,name))), "Duplicate attempt")
    if name == "pilot" and c["ordinal"]:
        end = time.monotonic()+600
        while not route_path(c).exists():
            check(time.monotonic() < end, "First pilot missing")
            time.sleep(.25)
    start, tick = time.time(), time.perf_counter()
    policy, routing = None, 0.
    if name == "pilot" and c["ordinal"]:
        policy = route(c)["choice"]
        routing = time.perf_counter()-tick

    def capture(path, obj):
        nonlocal routing
        save(path, obj)
        if path == pick and name == "pilot" and not c["ordinal"]:
            t = time.perf_counter()
            lock_route(c, pick)  # Inside run_one, before load_test.
            routing = time.perf_counter()-t

    base.save = capture
    try:
        base.run_one(c,name,policy)
    finally:
        base.save = save
    digest = sha(route_path(c)) if name == "pilot" else None
    save(timing(c,name), dict(score=sha(score), start=start, route=digest, routing_s=routing,
                              seconds=time.perf_counter()-tick, end=time.time()))


def worker(phase,g,index):
    settings()
    if phase == "profile":
        for opt in ("adam","adamw"):
            f = fixture("g768",opt)
            out = base.engine.preflight(f)
            save(base.profile_path("g768",g,opt),dict(out,config=f))
            print(g,opt,out["status"],out["projected_fit_s"],flush=True)
        return
    base.profiles()
    check(read(ROOT/"selectors.json") == selector(), "Missing freeze")
    for c in cases(phase):
        if c["gpu"] == g and (phase == "main" or index <= c["ordinal"] < index+2):
            for name in c["order"]:
                measure(c,name)


def audit():
    settings()
    base.profiles()
    for dataset in books.CORPORA:
        books.audit_dataset(dataset)
    check(read(ROOT/"selectors.json") == selector(), "Selector drift")
    started, done = read(ROOT/"started.json"), read(ROOT/"completion.json")
    k = done["stress"]
    check(k in range(0,13,2) and len(done["admissions"]) == k//2
          and all(0 <= t < ADMIT_SECONDS for t in done["admissions"])
          and (k == 12 or done["elapsed"] >= ADMIT_SECONDS), "Stress schedule")
    rows, paths = [], []
    last = [started["start"]]*2
    for c in cases()+cases("stress")[:k]:
        test = books.load_test(c["dataset"])
        digest = base.engine.train._bytes_sha(test)
        shared, g = {}, c["gpu"]
        for name in c["order"]:
            pick, score = base.paths(c,name)
            clock = timing(c,name)
            paths.extend([pick, score, clock])
            a, b, t = read(pick), read(score), read(clock)
            check(b["pick"] == sha(pick) and b["test_sha"] == digest and 0 < b["loss"] < math.inf
                  and t["score"] == sha(score) and a["selector"] == sha(ROOT/"selectors.json")
                  and last[g] <= t["start"] <= a["start"] <= a["locked"] <= b["end"] <= t["end"] <= done["end"]
                  and abs(b["end"]-a["start"]-b["seconds"]) < 1 and len(a["weights"]) == 64
                  and abs(t["end"]-t["start"]-t["seconds"]) < 1
                  and 0 < b["seconds"] <= t["seconds"] < math.inf, "Receipt or timing drift")
            last[g] = t["end"]
            policy = None
            if name == "pilot":
                r = route(c)
                check(t["route"] == sha(route_path(c)) and 0 < t["routing_s"] < t["seconds"], "Routing costs")
                if c["ordinal"]:
                    check(r["locked"] <= t["start"], "Premature transfer")
                    policy = r["choice"]
                else:
                    check(a["locked"] <= r["locked"] <= b["end"], "Late lock")
            else:
                check(t["route"] is None and t["routing_s"] == 0, "Routed control")
            best = base.validate(c,name,policy,a,b["seconds"],shared)
            pair = a["weights"], b["loss"]
            check(shared.setdefault(best,pair) == pair, "Different deployments")
            value,i,pct,n = best
            cost = base.costs(a)
            cost["eval_targets"] += 16384+64*((len(test)-1)//64)
            rows.append(dict(campaign=c["campaign"], ordinal=c["ordinal"], dataset=c["dataset"], name=name,
                             seed=c["seed"],gpu=g,seconds=t["seconds"],routing_s=t["routing_s"],**cost,
                             test_loss=b["loss"],choice=i,pct=pct,window=n,lr=base.WIDE[i],
                             fits=len(a["receipts"]),weights=a["weights"],validation=value))
    check(len(paths) == 12*(24+k) == sum(len(list((ROOT/d).glob("*/*.json")))
                                        for d in ("picks","scores","timing")), "Unexpected attempts")
    paths.extend(ROOT/p for p in ("freeze.json","selectors.json","started.json","main-route.json","completion.json"))
    if k:
        paths.append(ROOT/"stress-route.json")
    paths.extend((ROOT/"profile").glob("*.json"))
    save(ROOT/"sealed.json",dict(files={str(p.relative_to(ROOT)): sha(p) for p in paths}))
    ledger = hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest()
    save(ROOT/"verified.json",dict(sealed=sha(ROOT/"sealed.json"), ledger=ledger))
    print("Verified",len(rows),sha(ROOT/"verified.json"),flush=True)
    return rows


def parallel(phase,index=0):
    jobs = [subprocess.Popen([sys.executable,"-Bu","-m","scripts.firstjob_queue",phase,str(g),str(index)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),OPENBLAS_NUM_THREADS="1",
                     MKL_NUM_THREADS="1",OMP_NUM_THREADS="2",CUBLAS_WORKSPACE_CONFIG=":4096:8"))
            for g in range(2)]
    codes = [p.wait() for p in jobs]
    check(codes == [0,0], f"{phase} failed {codes}")


def run():
    with (ROOT/"controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings()
        start = time.monotonic()
        save(ROOT/"started.json",dict(start=time.time()))
        for dataset in books.CORPORA:
            books.audit_dataset(dataset)
        parallel("profile")
        base.profiles()
        save(ROOT/"selectors.json", selector())
        parallel("main")
        admissions = []
        for j in range(0,12,2):
            elapsed = time.monotonic()-start
            if elapsed >= ADMIT_SECONDS:
                break
            admissions.append(elapsed)
            parallel("stress",j)
        save(ROOT/"completion.json",dict(stress=2*len(admissions),admissions=admissions,
                                        elapsed=time.monotonic()-start,end=time.time()))
        audit()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("profile","main","stress"):
        worker(cmd,int(sys.argv[2]),int(sys.argv[3]))
    elif cmd == "freeze":
        freeze()
    elif cmd == "audit":
        audit()
    elif cmd == "run":
        try:
            run()
        except Exception:
            save(ROOT/f"attempts/{time.time_ns()}.json",dict(when=time.time(),error=traceback.format_exc()))
            raise
    else:
        raise ValueError(cmd)
