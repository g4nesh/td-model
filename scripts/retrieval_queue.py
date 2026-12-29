"""Detached two-GPU queue. Run from project root, with completed paired pilots.

python -m scripts.retrieval_queue runs/retrieval-2026-12-29
No timeout kills an active phase. Checkpoints and all receipts stay on disk.
"""
from __future__ import annotations

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts import retrieval_fast as fast, retrieval_report as report, retrieval_study as study
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


def link(src, dst):
    check(not src.is_symlink() and src.is_file(), f"Bad input {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        check(not dst.is_symlink() and file_sha(src) == file_sha(dst), "Input changed")
    else:
        os.link(src, dst)


def prepare(root, pilots, weights):
    spec = read(root/"freeze.json")
    width = study.STUDIES[spec["study"]][1]
    profile = pilots/f"pilot-{spec['mode']}-{width}"
    fast.check_profiles(profile, spec["mode"])
    for g in (0, 1):
        folder = profile/f"profile{g}"
        c = read(folder/"comparison.json")
        check(c["row"]["width"] == width and c["row"]["steps"] == study.bank.STEPS
              and 0 < c["candidate"]["full_s"] < study.RESERVE, "Pilot incompatible with budget")
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                link(f, root/f.relative_to(profile))
    link(weights, root/"weights.json")
    check(read(weights)["revision"] == study.qwen.REV, "Wrong Qwen revision")


def capacity(root, stage, pending):
    """Reserve space for the actual next phase. Never delete previous results."""
    n = (root/"profile0/candidate/final/fixture.pt").stat().st_size
    required = (n+200_000)*pending+1_500_000_000
    remaining = shutil.disk_usage(root).free
    print(now(), root.name, stage, "free", remaining, "need", required, flush=True)
    check(remaining >= required, "Insufficient disk for next phase")


def child(root, phase, gpu, folder):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-B", "-m", "scripts.retrieval_study", str(root), phase,
           "--gpu", str(gpu), "--folder", str(folder)]
    logs = root/"logs"
    logs.mkdir(exist_ok=True)
    path = logs/f"{phase}-{gpu}-{time.time_ns()}.log"
    with path.open("xb") as log:
        print(now(), "start", path, flush=True)
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
    print(now(), "exit", path, result.returncode, flush=True)
    check(result.returncode == 0, f"Inspect {path}")


def paired(root, phase, folder):
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(child, root, phase, g, folder) for g in (0, 1)]
        for task in tasks:
            task.result()


def run_study(root, folder, pilots, weights):
    spec = read(root/"freeze.json")
    check(root.name == spec["study"], "Study path mismatch")
    with study.binding(root.name, spec["mode"]):
        study.verify(root)
        prepare(root, pilots, weights)
        if (root/"summary.json").exists():
            report.summarize(root)
            return
        check(not any(root.rglob("*.failed.json")), "Review prior failure")
        if not (root/"inference-lock.json").exists():
            check(not (root/"agent").exists(), "Unbound prompts")
            write_json(root/"inference-lock.json", dict(created=now(), inputs=study.search.lock_inputs(root)))
        study.search.verify_lock(root)
        pending = sum(not (root/"search/final"/(job["run_id"]+".pt")).is_file()
                      for g in (0, 1) for job in study.bank._assignment(g))
        capacity(root, "search", pending + 8*len(study.rules.POLICIES))
        paired(root, "search", folder)
        for g in (0, 1):
            study.search.validate(root, g)
        if not (root/"choices.json").exists():
            paired(root, "infer", folder)
            study.seal(root)
        plan = study.seal(root, audit=True)
        capacity(root, "deploy", sum(len(set(d.values())) for d in plan["selected"].values()))
        paired(root, "deploy", folder)
        summary = report.summarize(root)
        print(now(), "Audited", root.name, summary["deployment"], flush=True)


def run(base, folder, pilots, weights):
    # Acquiring a process lock prevents duplicate launches after a notebook disconnect.
    with (base/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in study.STUDIES:
            spec = read(base/name/"freeze.json")
            with study.binding(name, spec["mode"]):
                study.verify(base/name)
        telemetry = base/f"gpu-{time.time_ns()}.csv"
        with telemetry.open("xb") as stream:
            sampler = subprocess.Popen(["nvidia-smi", "-l", "10",
                "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
                "--format=csv,nounits"], stdout=stream, stderr=subprocess.STDOUT)
            try:
                for name in study.STUDIES:
                    run_study(base/name, folder, pilots, weights)
                    if name == "pair2":
                        report.merge([base/f"pair{i}" for i in range(3)], base/"main")
            finally:
                if sampler.poll() is None:
                    sampler.terminate()
                sampler.wait()
        print(now(), "Finished. All results retained. Pod left running.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("/workspace/q32"))
    parser.add_argument("--pilots", type=Path, default=Path("."))
    parser.add_argument("--weights", type=Path, default=Path("weights.json"))
    run(**vars(parser.parse_args()))
