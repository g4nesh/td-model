"""Locked two-GPU 60% elimination study. No provider or power actions."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

from scripts import regret_policy as policy, regret_text as books, scale_queue as q
from scripts.scale_plan import kernel, read, check, file_sha, write_json
from tdmodel.horizon_collect import now

ROOT = Path("runs/regret-2026-12-29")
SOURCES = ("scripts/regret_queue.py", "scripts/regret_text.py", "scripts/regret_policy.py",
           "scripts/regret_estimators.py", "scripts/scale_queue.py", "docs/regret-search.md",
           "catalog/regret-text-20261229/sources.json", str(policy.MODEL),
           "configs/branch_smoke.json", str(q.plan.PRIOR), q.plan.HISTORY, q.plan.WEIGHTS)


def contexts():
    items = {}
    for tier, width, replicas, cap in (("rates",320,2,360), ("shift",1152,1,1200)):
        for b, book in enumerate(books.CORPORA):
            sizes = books.TRAIN_BYTES if tier == "rates" else (60_000,180_000)
            for k, size in enumerate(sizes):
                for rep in range(replicas):
                    key = f"{tier}-{book}-{size//1000}k-{rep}"
                    seed = 950000 + 2*b + rep + 100*(tier == "shift")
                    items[key] = dict(key=key, tier=tier, dataset=book, seed=seed, deploy_seed=seed+10000,
                                      train_bytes=size, width=width, parameters=kernel.parameters(width),
                                      gpu=(b+rep+k)%2, configs=policy.configs(tier == "shift",b%3),
                                      cap=cap, reserve=cap/4)
    check(len(items) == 48 and sum(c["gpu"] for c in items.values()) == 24, "Unbalanced study")
    return items


ITEMS = contexts()


def lock(source):
    old = read(q.plan.PRIOR)
    sources = {**q.plan.check_sources(), **{f:file_sha(f) for f in SOURCES}}
    check(old["revision"] == policy.lm.REV == read(q.plan.WEIGHTS)["revision"], "Wrong Qwen revision")
    return dict(source=source, items=ITEMS, policies=list(policy.METHODS), primary=policy.PRIMARY,
                sources=sources, targets=6*policy.FULL, model=policy.lm.MODEL,
                revision=policy.lm.REV, usd_per_second=4.39/7200)


def verify():
    frozen = read(ROOT/"freeze.json")
    check(frozen == lock(frozen["source"]), "Plan changed")
    return file_sha(ROOT/"freeze.json")


def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    source = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    run = lock(source)
    paths = [f for f in run["sources"] if not f.startswith("runs/")]
    subprocess.run(["git","diff","--exit-code","HEAD","--",*paths],check=True)
    subprocess.run(["git","ls-files","--error-unmatch","--",*paths],stdout=subprocess.DEVNULL,check=True)
    write_json(ROOT/"freeze.json",run)
    print(verify(), len(ITEMS), len(policy.METHODS))


@contextmanager
def location():
    # The original row factory takes an explicit plan. Only redirect its I/O.
    with patch.multiple(q, ROOT=ROOT, books=books):
        yield


def load(c,i,deploy,binding):
    with location():
        return q.load_curve(c,i,deploy,binding)


def replay(c,bank,selector,llm=None):
    with patch.multiple(q, ROOT=ROOT, policy=policy):
        acts = q.replay(c,bank,selector,c["gpu"],llm)
    policy.check_pairs(acts,c)
    return acts


def fixtures():
    for j,(wd,batch,opt) in enumerate(policy.BUNDLES):
        yield j, dict(width=320 if j == 0 else 1152, steps=policy.FULL//(batch*64),
                      batch=batch, optimizer=opt, lr=.00062, wd=wd, schedule="cosine")


def precheck():
    bindings = {}
    binding = verify()
    for j, row in fixtures():
        ref = None
        for gpu in (0,1):
            path = ROOT/"profile"/str(gpu)/f"{j}.json"
            r = read(path)
            check(r["binding"]==binding and r["status"]=="passed" and r["rtol"]==r["atol"]==0
                  and r["row"] == row and r["runtime"]["gpu"]==str(gpu)
                  and 0 < r["projected_fit_s"] < 40 and r["profile_validation"] < 5.55,
                  "Bad preflight")
            check(ref is None or ref == r["profile_validation"], "Device mismatch")
            ref = r["profile_validation"]
            bindings[str(path)] = file_sha(path)
    return bindings


def worker(phase,gpu):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")==str(gpu),"Wrong GPU")
    binding = verify()
    if phase == "profile":
        path = ROOT/"profile"/str(gpu)
        path.mkdir(parents=True,exist_ok=True)
        for j,row in fixtures():
            dest = path/f"{j}.json"
            if not dest.exists():
                write_json(dest,dict(row=row,binding=binding,**kernel.preflight(row)))
            print(now(),j,read(dest)["status"],read(dest)["projected_fit_s"],flush=True)
        return
    check(read(ROOT/"profiles.json") == precheck(), "Missing GPU checks")
    if phase == "select":
        selector = policy.frozen.build(read(q.plan.HISTORY))
        policy.model()
        llm = policy.lm.Qwen(ROOT,q.QWEN,gpu)
    if phase == "deploy":
        sealed = read(ROOT/"sealed.json")
        check(sealed["binding"]==binding, "Binding changed")
        binding = file_sha(ROOT/"sealed.json")
    for key,c in ITEMS.items():
        if c["gpu"] != gpu:
            continue
        if phase == "search":
            ids = list(range(12))
            random.Random(c["seed"]+c["train_bytes"]).shuffle(ids)
            with location():
                q.train(c,ids,False,binding)
        elif phase == "select":
            replay(c,[load(c,i,False,binding) for i in range(12)],selector,llm)
            print(now(),key,"selected",flush=True)
        elif phase == "deploy":
            choices = sealed["choices"][key]
            save = choices[policy.PRIMARY] if key == next(iter(ITEMS)) else None
            with location():
                q.train(c,sorted(set(choices.values())),True,binding,save)
        else:
            raise ValueError(phase)


def seal():
    binding = verify()
    selector = policy.frozen.build(read(q.plan.HISTORY))
    choices, hashes = {}, {}
    for key,c in ITEMS.items():
        bank = [load(c,i,False,binding) for i in range(12)]
        acts = replay(c,bank,selector)
        choices[key] = {n:r["choice"] for n,r in acts.items()}
        hashes[key] = policy.lm.digest([bank,acts])
    q.ensure(ROOT/"sealed.json",dict(binding=binding,choices=choices,hashes=hashes,
                                   profiles=precheck(),weights=file_sha(ROOT/"weights.json")))
    return file_sha(ROOT/"sealed.json")


def audit():
    binding = seal()
    choices = read(ROOT/"sealed.json")["choices"]
    deployments = {k:{str(i):policy.lm.digest(load(c,i,True,binding))
                      for i in sorted(set(choices[k].values()))} for k,c in ITEMS.items()}
    q.ensure(ROOT/"verified.json",dict(sealed=binding,deployments=deployments))


def launch():
    verify()
    for b in books.CORPORA:
        books.audit_dataset(b)
    with (ROOT/"queue.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(shutil.disk_usage(ROOT).free>1_000_000_000,"Storage reserve")
        q.ensure(ROOT/"weights.json",read(q.plan.WEIGHTS))
        for d in ("actions","curves","logs"):
            (ROOT/d).mkdir(exist_ok=True)
        tag = str(time.time_ns())
        with (ROOT/"logs"/f"gpu-{tag}.csv").open("x") as out:
            sampler = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,index,utilization.gpu,memory.used",
                                        "--format=csv,noheader,nounits","-l","10"],stdout=out)
            try:
                for phase in ("profile","search","select","deploy"):
                    if phase == "search":
                        q.ensure(ROOT/"profiles.json",precheck())
                    if phase == "deploy":
                        print(now(),"sealed",seal(),flush=True)
                    if (ROOT/f"{phase}.done.json").exists():
                        continue
                    print(now(),phase,flush=True)
                    jobs = []
                    for gpu in (0,1):
                        with (ROOT/"logs"/f"{phase}-{gpu}-{tag}.log").open("x") as log:
                            jobs.append(subprocess.Popen([sys.executable,"-B","-u","-m","scripts.regret_queue",phase,str(gpu)],
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,
                                pass_fds=(lease.fileno(),)))
                    codes = [j.wait() for j in jobs]
                    check(codes==[0,0], f"Inspect {phase} failures {codes}")
                    write_json(ROOT/f"{phase}.done.json",dict(completed=now(),codes=codes))
                audit()
                print(now(),"verified",flush=True)
            finally:
                sampler.terminate()
                sampler.wait()


if __name__=="__main__":
    cmd = sys.argv[1]
    if cmd in ("freeze","launch","audit"):
        {"freeze":freeze,"launch":launch,"audit":audit}[cmd]()
    else:
        worker(cmd,int(sys.argv[2]))
