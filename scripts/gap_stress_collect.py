"""Secondary stress collection: smaller training subsets, four rates, fresh seeds.

python -m scripts.gap_stress_collect ROOT plan
python -m scripts.gap_stress_collect ROOT prefix PLAN_SHA
python -m scripts.gap_stress_collect ROOT finish GATE_SHA

Both waves execute every original candidate. Forecasts are sealed between
waves. Uses the frozen gap collector's training/checkpoint implementation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from itertools import product
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np

from scripts import gap_collect
from scripts.gap_data import load_data
from tdmodel import gap_engine as ge
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


ARCH = ("causal_mixer", "ema_ssm")
CORPORA = ("war", "lesmis")
SIZES = (65536, 524288)
RATES = (.00167, .00260, .00410, .00640)
PRIMARY_ROOT = Path("runs/gap-match-2026-12-27")
PROTOCOL = Path("scripts/gap_stress.md")
SOURCES = tuple(dict.fromkeys((*gap_collect.SOURCES, "scripts/gap_stress_collect.py",
    "scripts/gap_stress_gate.py", "scripts/gap_stress.md", "scripts/gap_stress_dense.py", "scripts/gap_gate.py")))


def design():
    panels, rows = {}, {}
    for j, (arch, dataset, size) in enumerate(product(ARCH, CORPORA, SIZES)):
        for rep in (0, 1):
            panel = f"S{j:02d}{rep}"
            rates = list(RATES)
            random.Random(482193+17*j+rep).shuffle(rates)
            ids = []
            for letter, rate in zip("abcd", rates):
                rid = panel+letter
                ids.append(rid)
                rows[rid] = dict(architecture=arch, cell=arch, dataset=dataset, width=128, steps=3200,
                                 wd=.075, lr=rate, schedule="cosine", seed=482000+2*j+rep,
                                 run_id=rid, parameters=ge.parameters(arch, 128), train_bytes=size)
            panels[panel] = ids
    return panels, rows


def load_subset(row):
    """Read verified parent splits, then copy an in-memory train prefix.

The train path still names the original file; parent_* fields identify its
unsliced bytes. The new sha256 describes only the declared prefix selection.
Validation arrays and metadata remain unchanged; no test text is opened.
"""
    size = row["train_bytes"]
    check(row["dataset"] in CORPORA and type(size) is int and size in SIZES, "Unsupported training subset")
    arrays, original = load_data(row["dataset"])
    check(set(arrays) == {"train", "validation"} and len(arrays["train"]) >= size,
          "Parent training corpus is too short or has unexpected splits")
    metadata = copy.deepcopy(original)
    parent = original["train"]
    check(parent["bytes"] == len(arrays["train"]), "Parent train byte count mismatch")
    subset = arrays["train"][:size].copy()
    digest = hashlib.sha256(np.asarray(subset, dtype=np.uint8).tobytes()).hexdigest()
    metadata["train"].update(bytes=size, sha256=digest, source_end=parent["source_start"]+size,
                             parent_sha256=parent["sha256"], parent_bytes=parent["bytes"],
                             parent_source_end=parent["source_end"],
                             selection="first train_bytes bytes of the original train file; path is the parent file")
    return {"train":subset, "validation":arrays["validation"]}, metadata


def subset_binding(metadata):
    """Portable split identity; runtime receipts retain their machine-local path."""
    return {key:value for key,value in metadata.items() if key != "path"}


def _profiles(parent_plan):
    profiles = {}
    for gpu, arch in product(range(2), ARCH):
        relative = f"preflight/{gpu}/{arch}-128.json"
        path = PRIMARY_ROOT/relative
        record = read(path)
        check(file_sha(path) == parent_plan["profiles"][relative], "Original profile binding changed")
        check(record["status"] == "passed" and record["atol"] == 0 and record["gpu"] == str(gpu)
              and record["parameters"] == ge.parameters(arch, 128) and record["engine"] == file_sha(ge.__file__),
              "Original profile is incompatible")
        cfg = record["config"]
        check(cfg["model"]["width"] == 128 and cfg["model"]["layers"] == 2
              and cfg["metadata"]["architecture"] == arch, "Wrong original profile model")
        checkpoint = path.with_suffix(".pt")
        check(file_sha(checkpoint) == record["checkpoint_sha256"], "Original preflight checkpoint changed")
        profiles[str(path)] = file_sha(path)
        profiles[str(checkpoint)] = record["checkpoint_sha256"]
    return profiles


def plan_for(root):
    parent_plan = read(PRIMARY_ROOT/"plan.json")
    for path, digest in parent_plan["sources"].items():
        check(file_sha(path) == digest, "Original training source changed: "+path)
    check(file_sha(root/"weights.json") == file_sha(PRIMARY_ROOT/"weights.json") == parent_plan["weights"],
          "Original Qwen weights receipt changed")
    panels, rows = design()
    corpora = {}
    for dataset in CORPORA:
        previous = parent_plan["corpora"][dataset]
        corpora[dataset] = copy.deepcopy(previous)
        corpora[dataset]["subsets"] = {}
        for size in SIZES:
            arrays, metadata = load_subset(dict(dataset=dataset, train_bytes=size))
            check(metadata["manifest_sha256"] == previous["manifest_sha256"]
                  and metadata["source_sha256"] == previous["source_sha256"]
                  and len(arrays["validation"]) == previous["split_bytes"]["validation"], "Original data binding changed")
            corpora[dataset]["subsets"][str(size)] = subset_binding(metadata["train"])
            corpora[dataset]["validation"] = subset_binding(metadata["validation"])
    return dict(status="secondary prospective stress pilot", panels=panels, rows=rows, corpora=corpora,
                sources={path:file_sha(path) for path in SOURCES}, weights=file_sha(root/"weights.json"),
                profiles=_profiles(parent_plan), contract=file_sha(PROTOCOL), stages=["prefix", "finish"],
                parent=dict(root=str(PRIMARY_ROOT), plan=file_sha(PRIMARY_ROOT/"plan.json"),
                            weights=file_sha(PRIMARY_ROOT/"weights.json")))


def allocation(plan):
    """Eight equally sized workers; each worker crosses architectures and books."""
    expected_panels, expected_rows = design()
    check(plan["panels"] == expected_panels and plan["rows"] == expected_rows, "Stress design changed")
    work = [[] for _ in range(8)]
    for panel, ids in sorted(plan["panels"].items()):
        family, rep = int(panel[1:3]), int(panel[3])
        slot = (family % 4) ^ (2*(family//4))
        work[4*rep+slot].extend(ids)
    for i, batch in enumerate(work):
        random.Random(52991+i).shuffle(batch)
    return work


def validate(root, stage, sha):
    check(stage in ("prefix", "finish"), "Expected prefix or finish stage")
    check(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha), "Invalid stage digest")
    path = root/"plan.json"
    check(file_sha(root/("plan.json" if stage == "prefix" else "gate.json")) == sha, "Stage digest mismatch")
    plan = read(path)
    check(plan["sources"] == {name:file_sha(name) for name in SOURCES}, "Stress source drift")
    check(plan["contract"] == file_sha(PROTOCOL), "Stress protocol changed")
    check(plan["parent"]["root"] == str(PRIMARY_ROOT) and plan["parent"]["plan"] == file_sha(PRIMARY_ROOT/"plan.json"),
          "Original plan changed")
    check(plan["weights"] == file_sha(root/"weights.json") == plan["parent"]["weights"] == file_sha(PRIMARY_ROOT/"weights.json"),
          "Weights receipt changed")
    check(plan["profiles"] == _profiles(read(PRIMARY_ROOT/"plan.json")), "Original preflight changed")
    if stage == "finish":
        gate = read(root/"gate.json")
        check(gate["plan"] == file_sha(path) and gate["issued"] == file_sha(root/"issued.json"), "Forecast binding changed")
        check(isinstance(gate["bindings"], dict) and gate["bindings"], "Missing forecast bindings")
        for name, digest in gate["bindings"].items():
            relative = Path(name)
            check(not relative.is_absolute() and ".." not in relative.parts, "Unsafe binding path")
            check(file_sha(root/relative) == digest, "Decision input changed: "+name)
    return plan, allocation(plan)


def worker(root, stage, sha, index):
    check(type(index) is int and 0 <= index < 8 and os.environ.get("CUDA_VISIBLE_DEVICES") == str(index//4),
          "Worker/device mismatch")
    plan, work = validate(root, stage, sha)
    cache = {}
    for rid in work[index]:
        row = plan["rows"][rid]
        key = row["dataset"], row["train_bytes"]
        if key not in cache:
            cache[key] = load_subset(row)
        data, metadata = cache[key]
        bound = plan["corpora"][row["dataset"]]
        check(metadata["manifest_sha256"] == bound["manifest_sha256"]
              and metadata["source_sha256"] == bound["source_sha256"]
              and subset_binding(metadata["train"]) == bound["subsets"][str(row["train_bytes"])]
              and subset_binding(metadata["validation"]) == bound["validation"], "Subset provenance changed")
        check(int(rid[3]) == index//4, "Seed replicate moved devices")
        gap_collect.train(root, row, stage, sha, data, metadata)


def wave(root, stage, sha):
    _, work = validate(root, stage, sha)
    logs = root/"logs"
    logs.mkdir(exist_ok=True)
    check(not (root/(stage+"-wave.json")).exists()
          and all(not (logs/f"{stage}-{i}.log").exists() for i in range(8)), "Preserve existing wave receipts/logs")
    (root/("prefix" if stage == "prefix" else "final")).mkdir()
    started, created = time.monotonic(), now()
    processes, errors = {}, {}
    for i in range(8):
        with (logs/f"{stage}-{i}.log").open("x") as stream:
            try:
                processes[i] = subprocess.Popen([sys.executable, "-m", "scripts.gap_stress_collect", str(root),
                    stage, sha, str(i)], stdout=stream, stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES":str(i//4)})
            except OSError as exc:
                errors[str(i)] = str(exc)
                stream.write(str(exc)+"\n")
    codes = [processes[i].wait() if i in processes else -1 for i in range(8)]
    receipt = dict(work=work, codes=codes, seconds=time.monotonic()-started, devices=2, stage=stage,
                   digest=sha, created=created, completed=now())
    if errors:
        receipt["launch_errors"] = errors
    write_json(root/(stage+"-wave.json"), receipt)
    check(not any(codes), "Worker failed; preserve failed wave")
    print(now(), stage, "complete", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("plan", "prefix", "finish"))
    parser.add_argument("digest", nargs="?")
    parser.add_argument("worker", nargs="?", type=int)
    args = parser.parse_args(argv)
    if args.stage == "plan":
        check(args.digest is None and args.worker is None, "Plan accepts no digest/worker")
        write_json(args.root/"plan.json", plan_for(args.root))
    elif args.worker is not None:
        worker(args.root, args.stage, args.digest, args.worker)
    else:
        wave(args.root, args.stage, args.digest)


if __name__ == "__main__":
    main()
