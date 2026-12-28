"""Queue independent Qwen shards after training, verify choices and run fresh seeds.

Run on a dedicated two-GPU host after starting both search bank processes.
Deliberately leaves the pod up for the artifact download and local verification.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts import agent_search
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


def wait_for_shard(root, gpu, deadline):
    target = root/"search"/f"complete{gpu}.json"
    while not target.is_file():
        check(time.monotonic() < deadline, "Search shard timeout")
        check(not any((root/"search"/"final").glob("*.failed.json")), "Search job failed")
        time.sleep(10)
    agent_search.validate(root, gpu)


def run_child(root, gpu, phase, command):
    path = root/"logs"/f"{phase}-{gpu}.log"
    begin = time.monotonic()
    print(now(), "start", phase, gpu, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    created = now()
    with path.open("x") as out:
        status = subprocess.run([sys.executable, "-u", "-m", *command],
                                env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    rec = dict(phase=phase, gpu=gpu, created=created, completed=now(), elapsed_s=time.monotonic()-begin,
               exit=status, log=file_sha(path))
    write_json(path.with_suffix(".json"), rec)
    check(status == 0, f"Failed {phase} shard {gpu}")
    print(now(), "complete", phase, gpu, flush=True)


def audit_deploy(root):
    plan = read(root/"choices.json")
    binding = file_sha(root/"choices.json")
    seconds = {}
    for gpu in (0, 1):
        rec = read(root/"deploy"/f"complete{gpu}.json")
        check(rec["binding"] == binding and rec["status"] == "completed" and
              not rec["interrupted"], "Deployment interrupted or binding mismatch")
        expected = {r["run_id"] for r in agent_search.bank._assignment(gpu, plan["selected"])}
        check(set(rec["records"]) == expected, "Wrong deployment coverage")
        for key, v in rec["records"].items():
            for part in ("final", "test"):
                check(file_sha(root/"deploy"/part/(key+".json")) == v[part], "Changed deployment")
            seconds[key] = v["elapsed_s"] + v["test_s"]
    return dict(choices=binding, deployments=len(seconds), max_s=max(seconds.values()),
                over_reserve={k: v for k, v in seconds.items() if v > agent_search.RESERVE})


def run(root, folder):
    path = root/"inference-lock.json"
    write_json(path, dict(created=now(), inputs=agent_search.lock_inputs(root)))
    deadline = time.monotonic()+3*3600

    def propose(gpu):
        wait_for_shard(root, gpu, deadline)
        run_child(root, gpu, "agent", ["scripts.agent_search", str(root), "--gpu", str(gpu),
                                       "--folder", str(folder)])

    def deploy(gpu):
        run_child(root, gpu, "deploy", ["scripts.agent_bank", str(root), "--gpu", str(gpu),
                                        "--phase", "deploy"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        print(now(), "Inference locked", file_sha(path), flush=True)
        list(pool.map(propose, (0, 1)))
        agent_search.seal(root)
        list(pool.map(deploy, (0, 1)))
    receipt = audit_deploy(root)
    write_json(root/"deployment-budget.json", receipt)
    print(now(), "Deployment complete", receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("/workspace/q32"))
    args = parser.parse_args()
    run(args.root, args.folder)
