"""Fresh initialization sensitivity to truncating the audited 12-fit search traces.

Exploratory follow-up on the six width-320 books. No new model prompts.
All choices at all four ceilings are locked before the first new test.
    python -m scripts.retrieval_limits runs/retrieval-2026-12-29
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

from scripts import agent_bank as bank, retrieval_study as study, retrieval_report as report
from scripts.retrieval_queue import link
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

CAPS = (3, 6, 9, 12)
NAMES = tuple(f"pair{i}" for i in range(3))
METHODS = tuple(p for p in study.rules.POLICIES if p != "grid")
SOURCE = Path(__file__)


def deployment(dataset, index, deploy=False):
    r = study.row(dataset, index, deploy)
    # Independent of both the original search seed and the first test seed.
    return dict(r, seed=r["seed"]+1000) if deploy else r


@contextmanager
def independent():
    # exposure_bank._assignment and agent_bank._plan both see the same mapping.
    with patch.object(study.bank, "row", deployment), patch.object(bank, "row", deployment):
        yield


def static_rates(size):
    tape = study.rules.TAPE
    start = 0 if report.FULL >= 32*size else 1
    return [i for j in range(0,20,4) for i in sorted(tape[j:j+4])[start:start+2]]


def decision(trace, records, k):
    check(k in CAPS, "Unexpected limit")
    if trace is None:
        ids = static_rates(records[0]["row"]["train_bytes"])[:k]
        seconds = sum(records[i]["elapsed_s"] for i in ids)
        inputs = outputs = 0
        targets = len(ids)*report.FULL
        name = "reuse_32"
    else:
        name = trace["policy"]
        check(name in METHODS, "Unknown policy")
        turns = []
        for r in trace["rounds"]:
            if r["cumulative_targets"] > k*report.FULL or r["cumulative_s"] > report.CAP:
                break
            turns.append(r)
        check(turns and len(turns)==(k if name=="grid_full" else 5*k//12),
              "Unexpected funded round count")
        ids = [p["index"] for r in turns for p in r["observed"] if p["seen"] == 100]
        inputs, outputs, targets = (sum(r[t] for r in turns)
                                   for t in ("input_tokens","output_tokens","targets"))
        seconds = turns[-1]["cumulative_s"]
        check(targets==turns[-1]["cumulative_targets"] and math.isclose(seconds,
              sum(r[t] for r in turns for t in ("worker_s","extra_io_s","lm_s","numeric_s"))),
              "Incorrect search charges")
    check(len(ids)==len(set(ids)) and 0 < seconds <= report.CAP and
          0 < targets <= k*report.FULL, "Invalid rate set or budget")
    winner = min(ids, key=lambda i:(records[i]["validation"][-1],i))
    check(trace is None or winner==turns[-1]["best"], "Truncated incumbent drift")
    rec = records[winner]
    return dict(policy=name, cap=k, index=winner, lr=rec["row"]["lr"],
                validation=rec["validation"][-1], search_seed=rec["row"]["seed"],
                search_s=seconds, input_tokens=inputs, output_tokens=outputs, targets=targets)


def seal(root):
    study.verify(root)
    study.fast.check_profiles(root)
    previous = study.seal(root, audit=True)
    out = root/"limits"
    out.mkdir(exist_ok=True)
    link(root/"freeze.json", out/"freeze.json")
    rows, selected = [], {}
    for g in (0,1):
        rel = Path("search")/f"complete{g}.json"
        link(root/rel, out/rel)
        for f in ("profile.json", "verify.json", "resumed/prefix/fixture.pt"):
            rel = Path(f"profile{g}")/f
            link(root/rel, out/rel)
        receipt = study.search.validate(root,g)
        for d in study.bank.shard(g):
            recs = study.search.load_bank(root,receipt,d)
            selected[d] = {}
            for name in (*METHODS,"reuse_32"):
                trace = None
                if name != "reuse_32":
                    path = root/"agent"/str(g)/f"{d}-{name}.json"
                    check(file_sha(path)==previous["traces"][path.name], "Changed trace")
                    trace = read(path)
                    check(trace["dataset"]==d and trace["policy"]==name, "Wrong trace")
                for k in CAPS:
                    r = decision(trace,recs,k)
                    if name != "reuse_32" and k==12:
                        check(r["index"]==previous["selected"][d][name], "Final choice changed")
                    selected[d][f"{name}@{k}"] = r["index"]
                    job = deployment(d,r["index"],True)
                    rows.append(dict(r, dataset=d, **study.bank.metadata(d), deploy_seed=job["seed"]))
    value = dict(freeze=file_sha(root/"freeze.json"), parent=file_sha(root/"choices.json"),
                 source=file_sha(SOURCE), selected=selected, rows=rows)
    path = out/"choices.json"
    if not path.exists():
        write_json(path,value)
    check(read(path)==value, "Changed decision plan")
    print(now(), root.name, file_sha(path), len(rows), "decisions", flush=True)
    return sum(len(set(p.values())) for p in selected.values())


def check_plan(root):
    out = root/"limits"
    plan = read(out/"choices.json")
    check(plan["source"]==file_sha(SOURCE) and plan["parent"]==file_sha(root/"choices.json")
          and plan["freeze"]==file_sha(root/"freeze.json")==file_sha(out/"freeze.json"),
          "Unbound deployment")
    for g in (0,1):
        p = Path("search")/f"complete{g}.json"
        check(file_sha(out/p)==file_sha(root/p), "Stale search reference")
    return plan


def audit(root):
    out = root/"limits"
    plan = check_plan(root)
    binding = file_sha(out/"choices.json")
    results = {}
    with independent():
        for g in (0,1):
            receipt = read(out/"deploy"/f"complete{g}.json")
            jobs = bank._assignment(g,plan["selected"])
            check(receipt["status"]=="completed" and not receipt["interrupted"]
                  and receipt["binding"]==binding and receipt["gpu"]==g and
                  set(receipt["records"])=={j["run_id"] for j in jobs}, "Incomplete deployment")
            for job in jobs:
                d = job["dataset"]
                rid = job["run_id"]
                report._verify_fit(out,"deploy",g,receipt,job,bank.text.load_subset(job))
                scored = report.results.deployment(out,d,bank.RATES.index(job["lr"]),binding)
                results[rid] = dict(test=scored["test"],deploy_s=scored["deploy_s"])
    rows = []
    for r in plan["rows"]:
        job = deployment(r["dataset"],r["index"],True)
        check(r["deploy_seed"]==job["seed"] and r["search_seed"]+2000==job["seed"],
              "Unmatched seed")
        rows.append(dict(r,**results[job["run_id"]]))
    value = dict(choices=binding, rows=rows, deployments=len(results))
    path = out/"outcomes.json"
    if not path.exists():
        write_json(path,value)
    check(read(path)==value, "Changed outcomes")
    print(now(),root.name,"deployments",len(results),"over reserve",
          sum(v["deploy_s"]>report.RESERVE for v in results.values()),file_sha(path),flush=True)


def worker(base,g):
    for name in NAMES:
        root=base/name
        with study.binding(name):
            study.verify(root)
            study.fast.check_profiles(root)
            check_plan(root)
            with independent():
                bank.run(root/"limits","deploy",g)


def spawn(base,g,stamp):
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g),CUBLAS_WORKSPACE_CONFIG=":4096:8",
             OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    with (base/"main"/f"limits-gpu-{g}-{stamp}.log").open("xb") as log:
        subprocess.run([sys.executable,"-B","-u","-m","scripts.retrieval_limits",str(base),
                        "--gpu",str(g)],env=env,stdin=subprocess.DEVNULL,stdout=log,
                       stderr=subprocess.STDOUT,check=True)


def run(base):
    with (base/"queue.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check((base/"scale"/"summary.json").is_file(),"Wait for original queue")
        stamp=time.time_ns()
        n=0
        for name in NAMES:
            with study.binding(name):
                n+=seal(base/name)
        size=(base/"pair0"/"profile0"/"candidate"/"final"/"fixture.pt").stat().st_size
        check(shutil.disk_usage(base).free>=n*(size+200000)+3000000000,"Insufficient space")
        print(now(),"Starting",n,"new fits",flush=True)
        with (base/f"gpu-{stamp}.csv").open("xb") as stream:
            sampler=subprocess.Popen(["nvidia-smi","-l","10",
                "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
                "--format=csv,nounits"],stdout=stream,stderr=subprocess.STDOUT)
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    tasks=[pool.submit(spawn,base,g,stamp) for g in (0,1)]
                    for t in tasks:
                        t.result()
            finally:
                if sampler.poll() is None:
                    sampler.terminate()
                sampler.wait()
        for name in NAMES:
            with study.binding(name):
                seal(base/name)
                audit(base/name)
        print(now(),"All limits verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("--gpu",type=int,choices=(0,1))
    args=parser.parse_args()
    run(args.base) if args.gpu is None else worker(args.base,args.gpu)
