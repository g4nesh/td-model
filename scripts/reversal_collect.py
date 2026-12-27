"""Matched reversal study on fresh novels at two horizons and two exposure levels.

python -m scripts.reversal_collect ROOT plan
python -m scripts.reversal_collect ROOT prefix PLAN_SHA
python -m scripts.reversal_collect ROOT finish GATE_SHA

Both waves execute every original candidate. Forecasts are sealed between
waves. Uses the frozen gap collector's training/checkpoint implementation.
"""
from __future__ import annotations

import argparse
from itertools import product
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

from scripts import gap_collect
from scripts.reversal_text import CORPORA, audit_dataset, load_subset
from tdmodel import gap_engine as ge
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


ARCH = ("causal_mixer", "ema_ssm")
HORIZONS = (2560, 5120)
PASSES = (5, 20)
SIZES = tuple(sorted(h*512//p for h, p in product(HORIZONS, PASSES)))
RATES = (.00167, .00260, .00410, .00640)
# SHA-256 of reports/gap-match-2026-12-27/weights.json, checked in the test suite.
WEIGHTS_SHA256 = "567de5170cc5c2b7ab0ff6d147540822ed1786d8d75fffeeba750276d9c13c86"
PROTOCOL = Path("scripts/reversal.md")
SOURCES = (*gap_collect.SOURCES, "scripts/reversal_collect.py", "scripts/reversal_dense.py",
           "scripts/reversal_gate.py", "scripts/reversal_text.py", "scripts/reversal.md",
           "scripts/reversal_score.py", "scripts/simulation_local.py",
           "tdmodel/reversal.py", "tdmodel/gap_forecast.py", "tdmodel/horizon_metrics.py",
           "scripts/gap_gate.py", "scripts/gap_qwen.py", "scripts/transfer_qwen.py",
           "scripts/gap_stress_dense.py", "scripts/gap_dense.py", "scripts/transfer_dense.py")


def design():
    """Pair all four learning rates within an initialization and sampling seed."""
    panels, rows = {}, {}
    cells = product(ARCH, CORPORA, HORIZONS, PASSES)
    for j, (arch, dataset, steps, passes) in enumerate(cells):
        for rep in (0, 1):
            panel = f"R{j:02d}{rep}"
            rates = list(RATES)
            random.Random(620193+17*j+rep).shuffle(rates)
            ids = []
            for letter, rate in zip("abcd", rates):
                rid = panel+letter
                ids.append(rid)
                rows[rid] = dict(architecture=arch, cell=arch, dataset=dataset, width=128, steps=steps,
                                 wd=.075, lr=rate, schedule="cosine", seed=620000+2*j+rep,
                                 run_id=rid, parameters=ge.parameters(arch, 128), train_bytes=steps*512//passes)
                ge.config(rows[rid])
            panels[panel] = ids
    return panels, rows


def subset_binding(metadata):
    """Portable split identity; runtime receipts retain their machine-local path."""
    return {key:value for key,value in metadata.items() if key != "path"}


def _profiles(root):
    profiles = {}
    for gpu, arch, width in product(range(2), ARCH, ge.WIDTHS):
        relative = f"preflight/{gpu}/{arch}-{width}.json"
        path = root/relative
        record = read(path)
        check(record["status"] == "passed" and record["atol"] == 0 and record["gpu"] == str(gpu)
              and record["parameters"] == ge.parameters(arch, width) and record["engine"] == file_sha(ge.__file__)
              and record["curve"][-1]["value"] < record["curve"][0]["value"]
              and {"resume", "A-B-A", "parent", "gradients", "snapshot", "train-eval"} <= set(record["checks"]),
              "Incompatible preflight")
        cfg = record["config"]
        check(cfg["model"]["width"] == width and cfg["model"]["layers"] == 2
              and cfg["metadata"]["architecture"] == arch, "Wrong preflight model")
        check(file_sha(path.with_suffix(".pt")) == record["checkpoint_sha256"], "Preflight checkpoint changed")
        profiles[relative] = file_sha(path)
    return profiles


def plan_for(root):
    check(file_sha(root/"weights.json") == WEIGHTS_SHA256, "Original Qwen weights receipt changed")
    panels, rows = design()
    corpora = {}
    for dataset in CORPORA:
        parent = audit_dataset(dataset)
        check(parent["status"] == "passed" and parent["dataset"] == dataset, "Corpus audit failed")
        subsets = {}
        for size in SIZES:
            arrays, metadata = load_subset(dict(dataset=dataset, train_bytes=size))
            check(metadata["manifest_sha256"] == parent["manifest_sha256"]
                  and metadata["source_sha256"] == parent["source_sha256"]
                  and len(arrays["train"]) == size
                  and len(arrays["validation"]) == parent["split_bytes"]["validation"], "Data binding changed")
            subsets[str(size)] = subset_binding(metadata["train"])
        corpora[dataset] = dict(parent, subsets=subsets, validation=subset_binding(metadata["validation"]))
    return dict(status="prospective reversal pilot", panels=panels, rows=rows, corpora=corpora,
                sources={path:file_sha(path) for path in SOURCES}, weights=WEIGHTS_SHA256,
                profiles=_profiles(root), contract=file_sha(PROTOCOL), stages=["prefix", "finish"])


def allocation(plan):
    """Four processes per GPU. Each sees both books, architectures, horizons and exposure levels."""
    expected_panels, expected_rows = design()
    check(plan["panels"] == expected_panels and plan["rows"] == expected_rows, "Reversal design changed")
    work = [[] for _ in range(8)]
    for panel, ids in sorted(plan["panels"].items()):
        family, rep = int(panel[1:3]), int(panel[3])
        # XOR the (architecture, book) and (horizon, exposure) indices to balance updates.
        slot = (family % 4) ^ (family // 4)
        work[4*rep+slot].extend(ids)
    for i, batch in enumerate(work):
        random.Random(62991+i).shuffle(batch)
    return work


def validate(root, stage, sha):
    check(stage in ("prefix", "finish"), "Expected prefix or finish stage")
    check(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha), "Invalid stage digest")
    path = root/"plan.json"
    check(file_sha(root/("plan.json" if stage == "prefix" else "gate.json")) == sha, "Stage digest mismatch")
    plan = read(path)
    check(plan["sources"] == {name:file_sha(name) for name in SOURCES}, "Reversal source drift")
    check(plan["contract"] == file_sha(PROTOCOL), "Reversal protocol changed")
    check(plan["weights"] == file_sha(root/"weights.json") == WEIGHTS_SHA256, "Weights receipt changed")
    check(plan["profiles"] == _profiles(root), "Preflight changed")
    if stage == "finish":
        gate = read(root/"gate.json")
        check(gate["plan"] == file_sha(path), "Forecast binding changed")
        check(isinstance(gate["rankings"], dict) and gate["rankings"], "No sealed rankings")
        for ranking in gate["rankings"].values():
            check(isinstance(ranking, dict) and ranking.keys() == plan["panels"].keys(), "Missing ranked panel")
            for panel, candidates in plan["panels"].items():
                order = ranking[panel]
                check(isinstance(order, list) and sorted(order) == sorted(candidates), "Invalid ranked candidates")
        if "issued" in gate:
            check(gate["issued"] == file_sha(root/"issued.json"), "Issued forecasts changed")
        for name, digest in gate.get("bindings", {}).items():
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
                processes[i] = subprocess.Popen([sys.executable, "-m", "scripts.reversal_collect", str(root),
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
