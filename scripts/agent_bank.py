"""Collect the complete learning-rate bank, then evaluate committed rates on a new seed.

Run these commands on the same pod for each phase, one process per physical GPU.

    CUDA_VISIBLE_DEVICES=0 python -m scripts.agent_bank ROOT --gpu 0 --phase search
    CUDA_VISIBLE_DEVICES=1 python -m scripts.agent_bank ROOT --gpu 1 --phase search

Run scripts.agent_train with --width 320 --probe30 in ROOT/profile0 and
ROOT/profile1 first. Search reads train and validation only. After both search
shards complete and choices.json is sealed, repeat with --phase deploy.
A restart verifies completed work. Preserve any unclosed attempt separately
before one exact retry. Explicit failures and integrity errors block the shard.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

from scripts import agent_text as text, agent_train as train
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


CORPORA = text.CORPORA
RATES = (.00024, .00032, .0004, .0005, .00062, .00075, .00088, .001,
         .00115, .0013, .00145, .0016, .0018, .002, .00225, .0025,
         .0028, .00315, .0035, .004, .0045, .005, .0057, .0064)
WIDTH, STEPS = 320, 6400
TRAIN_BYTES = (800000, 120000, 400000, 60000) * 2
SOURCES = (*train.SOURCES, "scripts/agent_bank.py", "scripts/agent_text.py",
           "scripts/long_text.py", "scripts/portfolio_text.py", "scripts/transfer_data.py")


def row(dataset, index, deploy=False):
    """A zero-based rate index. Within a corpus only lr and run_id vary."""
    check(type(index) is int and 0 <= index < len(RATES), "Invalid rate index")
    check(type(deploy) is bool, "deploy must be boolean")
    i = CORPORA.index(dataset)
    return dict(run_id=f"{dataset}-{index:02d}", dataset=dataset, architecture="causal_mixer",
                width=WIDTH, parameters=train.parameters(WIDTH), train_bytes=TRAIN_BYTES[i],
                steps=STEPS, seed=(897000 if deploy else 896000)+i,
                lr=RATES[index], wd=.075, schedule="cosine")


def _assignment(gpu, selected=None):
    check(type(gpu) is int and gpu in (0, 1), "Expected GPU 0 or 1")
    if selected is not None:
        check(isinstance(selected, dict) and set(selected) == set(CORPORA), "Incomplete deployment choices")
        for dataset, policies in selected.items():
            check(isinstance(policies, dict) and policies and all(k.strip() for k in policies)
                  and policies.keys() == selected[CORPORA[0]].keys(), "Inconsistent policy set")
            for index in policies.values():
                row(dataset, index, True)
    jobs = []
    for dataset in CORPORA[4*gpu:4*gpu+4]:
        if selected is None:
            indices = list(range(len(RATES)))
            random.Random(851300+CORPORA.index(dataset)).shuffle(indices)
        else:
            indices = sorted(set(selected[dataset].values()))
        jobs.extend(row(dataset, i, selected is not None) for i in indices)
    return jobs


def _profiles(root, worker):
    """Verify both restoration and timing receipts, including actual local sources."""
    hashes = {}
    for gpu in (0, 1):
        folder = root / f"profile{gpu}"
        p = read(folder/"profile.json")
        v = read(folder/"verify.json")
        runtime = p["runtime"]
        check(v["status"] == p["status"] == "passed" and v["atol"] == v["rtol"] == 0
              and v["probe30"] is p["probe30"] is True and p["fixture_only"] is True
              and v["runtime"] == runtime and runtime["gpu"] == str(gpu)
              and runtime["backend"] == "cuda" and runtime["fused_adamw"] is True
              and v["row"]["width"] == p["row"]["width"] == WIDTH
              and v["row"]["parameters"] == p["row"]["parameters"] == train.parameters(WIDTH)
              and p["sources"] == v["sources"] == worker.sources
              and p["verify_sha256"] == file_sha(folder/"verify.json")
              and v["checkpoint_sha256"] == file_sha(folder/"resumed"/"prefix"/"fixture.pt")
              and len(p["validation"]) == 7 and p["validation"][-1] < p["validation"][0]
              and p["prefix_s"] > 0 and p["suffix_s"] > 0, f"Invalid GPU {gpu} preflight")
        if runtime["gpu"] == os.environ["CUDA_VISIBLE_DEVICES"]:
            check(runtime == train._runtime("cuda"), "Runtime changed since preflight")
        hashes[str(gpu)] = file_sha(folder/"profile.json")
    return hashes


def _plan(root, phase, gpu, worker):
    check(phase in ("search", "deploy"), "Unknown collection phase")
    freeze = file_sha(root/"freeze.json")
    lock = read(root/"freeze.json")
    check(isinstance(lock, dict) and lock, "Invalid freeze")
    profiles = _profiles(root, worker)
    sources = {f: file_sha(Path(__file__).resolve().parents[1]/f) for f in SOURCES}
    selected = None
    binding = freeze
    if phase == "deploy":
        for i in (0, 1):
            receipt = read(root/"search"/f"complete{i}.json")
            expected = {r["run_id"] for r in _assignment(i)}
            check(receipt["status"] == "completed" and receipt["phase"] == "search"
                  and receipt["binding"] == freeze and receipt["profiles"] == profiles
                  and receipt["sources"] == sources and receipt["gpu"] == i
                  and set(receipt["records"]) == expected, "Incomplete search bank")
        binding = file_sha(root/"choices.json")
        choices = read(root/"choices.json")
        selected = choices["selected"]
        check(choices["freeze"] == freeze and selected is not None, "Unbound choices")
    jobs = _assignment(gpu, selected)
    return jobs, dict(phase=phase, gpu=gpu, binding=binding, freeze=freeze, profiles=profiles, sources=sources)


def _check_binding(root, plan):
    check(file_sha(root/"freeze.json") == plan["freeze"], "Freeze changed")
    if plan["phase"] == "deploy":
        check(file_sha(root/"choices.json") == plan["binding"], "Choices changed")


def _recover(worker, recipe, data, stage, binding):
    """A hard kill can leave the immutable attempt marker without any outcome."""
    rid = recipe["run_id"]
    folder = worker.root/stage
    attempt = folder/(rid+".attempt.json")
    check(not (folder/(rid+".failed.json")).exists() and not (folder/(rid+".failed.pt")).exists(),
          f"Recorded failure for {rid}. Inspect before retrying")
    path = folder/(rid+".json")
    if not attempt.exists():
        check(not path.exists() and not path.with_suffix(".pt").exists(), f"Orphaned result for {rid}")
        return False
    rec = read(attempt)
    cfg, _ = train._prepare(recipe, data, worker.device)
    expected = "full" if stage == "final" else "test"
    check(rec["status"] == "started" and rec["row"] == recipe and rec["config"] == cfg
          and rec["stage"] == expected and rec["binding"] == binding
          and rec["sources"] == worker.sources and rec["gpu"] == os.environ["CUDA_VISIBLE_DEVICES"],
          f"Changed attempt for {rid}")
    if path.exists():
        return True
    # The exclusive GPU lock ensures that no earlier worker is still writing.
    archive = worker.root/"interrupted"/stage/rid
    archive.mkdir(parents=True, exist_ok=False)
    for old in (path.with_suffix(".pt"), attempt):
        if old.exists():
            old.rename(archive/old.name)
    write_json(archive/"event.json", dict(run_id=rid, detected=now(), incurred_s=None,
               note="Unclosed attempt. Costs unresolved. Replaying identical task once."))
    return False


def _verified(worker, recipe, data, stage, binding, cached, final=None):
    rid = recipe["run_id"]
    path = worker.root/stage/(rid+".json")
    record = read(path)
    expected = "full" if stage == "final" else "test"
    cfg, _ = train._prepare(recipe, data, worker.device)
    check(record["status"] == "completed" and record["row"] == recipe
          and record["binding"] == binding and record["stage"] == expected
          and record["sources"] == worker.sources and record["config"] == cfg
          and record["gpu"] == os.environ["CUDA_VISIBLE_DEVICES"] and record["elapsed_s"] > 0,
          f"Invalid receipt for {rid}")
    if stage == "final":
        grid = [STEPS*j//20 for j in (0, 1, 2, 3, 4, 6, 20)]
        segs = record["segments"]
        check(record["updates"] == STEPS and record["targets"] == STEPS*train.TARGETS
              and record["eval_targets"] == 14*train.PROBES*train.CONTEXT
              and record["grid"] == grid and len(record["train"]) == len(record["validation"]) == 7
              and all(math.isfinite(v) and v >= 0 for v in record["train"] + record["validation"])
              and "test" not in record and [s["start"] for s in segs] == [0, *grid[:-1]]
              and [s["stop"] for s in segs] == grid and all(s["elapsed_s"] > 0 for s in segs)
              and path.with_suffix(".pt").stat().st_size == record["checkpoint_bytes"],
              f"Invalid training or cost grid for {rid}")
        if cached:
            state = train._load(path.with_suffix(".pt"), record["checkpoint_sha256"])
            check(state["row"] == recipe and state["binding"] == binding and state["stage"] == "full"
                  and state["config_hash"] == train._hash(cfg) and state["scheduler"]["step"] == STEPS
                  and state["train"] == record["train"] and state["telemetry"] == record["telemetry"]
                  and [p["value"] for p in state["curve"]] == record["validation"]
                  and [p["step"] for p in state["curve"]] == grid, f"Cached checkpoint drift for {rid}")
    else:
        info = text.expected_manifest(recipe["dataset"])["files"]["test.txt"]
        count = (info["bytes"]-1)//train.CONTEXT * train.CONTEXT
        check(record["checkpoint_sha256"] == record["parent_sha256"] == final["checkpoint_sha256"]
              and record["parent_binding"] == binding and record["validation"] == final["validation"][-1]
              and record["updates"] == record["targets"] == 0 and record["test_targets"] == count
              and record["test_sha256"] == info["sha256"] and record["test_bytes"] == info["bytes"]
              and record["test"] == record["test_sum"]/count and math.isfinite(record["test"])
              and record["test"] >= 0, f"Invalid test for {rid}")
    return record, file_sha(path)


def _run(root, phase, gpu):
    start = time.monotonic()
    worker = train.Worker(root/phase, "cuda", probe30=True)
    jobs, plan = _plan(root, phase, gpu, worker)
    output = worker.root/f"complete{gpu}.json"
    old = read(output) if output.exists() else None
    records = {}
    fresh = reused = 0
    elapsed = 0.
    current = None
    for job in jobs:
        _check_binding(root, plan)
        dataset, rid = job["dataset"], job["run_id"]
        if dataset != current:
            data, metadata = text.load_subset(job)
            current = dataset
            test_array = None
        binding = plan["binding"]
        cached = _recover(worker, job, data, "final", binding)
        check(cached or old is None, "Missing completed job")
        if not cached:
            worker.run(job, data, "full", binding)
            fresh += 1
        else:
            reused += 1
        final, digest = _verified(worker, job, data, "final", binding, cached)
        rec = dict(final=digest, checkpoint=final["checkpoint_sha256"], manifest=metadata["manifest_sha256"],
                   train_eval_s=final["train_eval_s"], elapsed_s=final["elapsed_s"], targets=final["targets"])
        elapsed += final["elapsed_s"]
        if phase == "deploy":
            _check_binding(root, plan)
            tested = _recover(worker, job, data, "test", binding)
            check(tested or old is None, "Missing completed test")
            if not tested:
                if test_array is None:
                    test_array = text.load_test(dataset)
                worker.test(job, data, test_array, binding)
            result, test_sha = _verified(worker, job, data, "test", binding, tested, final)
            rec.update(test=test_sha, test_s=result["elapsed_s"], test_targets=result["test_targets"])
            elapsed += result["elapsed_s"]
        records[rid] = rec
        n = len(records)
        if n == 1 or n % 4 == 0 or n == len(jobs):
            print(now(), phase, "gpu", gpu, f"{n}/{len(jobs)}", f"fresh={fresh}", f"reused={reused}",
                  f"{n*STEPS/elapsed:.2f} updates/s", f"{n*STEPS*train.TARGETS/elapsed:.0f} targets/s",
                  f"mean={elapsed/n:.2f}s", f"ETA={(len(jobs)-n)*elapsed/n/60:.1f}m", flush=True)
    _check_binding(root, plan)
    check(all(file_sha(Path(__file__).resolve().parents[1]/f) == h for f, h in plan["sources"].items()),
          "Implementation changed during collection")
    interrupted = [str(p.relative_to(worker.root)) for p in sorted((worker.root/"interrupted").glob("*/*/event.json"))
                   if p.parent.name in records]
    summary = dict(plan, records=records, status="completed", interrupted=interrupted, execution_s=elapsed,
                   targets=len(jobs)*STEPS*train.TARGETS)
    if old is not None:
        check(all(old[k] == v for k, v in summary.items()), "Completion receipt changed")
        return old
    result = dict(summary, completed=now(), process_s=time.monotonic()-start, fresh=fresh, reused=reused)
    write_json(output, result)
    return result


def run(root, phase, gpu):
    check(phase in ("search", "deploy") and type(gpu) is int and gpu in (0, 1), "Invalid bank shard")
    check(os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu)) == str(gpu), "GPU mismatch")
    root = Path(root)
    (root/phase).mkdir(exist_ok=True, parents=True)
    with (root/phase/f"gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(root, phase, gpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gpu", required=True, type=int, choices=(0, 1))
    parser.add_argument("--phase", required=True, choices=("search", "deploy"))
    args = parser.parse_args()
    run(args.root, args.phase, args.gpu)
