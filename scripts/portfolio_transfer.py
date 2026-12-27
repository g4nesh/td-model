"""Prospective architecture and long-horizon panels, isolated from the A/B CLI.

Run python -m scripts.portfolio_transfer runs/portfolio-2026-12-27 C D
after verifying the two sets of per-device restoration profiles.
"""
from itertools import product
from pathlib import Path
import os
import random
import subprocess
import sys
import time

from scripts import gap_collect, long_text, portfolio_run as pr, portfolio_text
from tdmodel import gap_engine, portfolio_engine as pe, portfolio_trajectory as pt
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


SOURCES = (*pr.SOURCES, "scripts/portfolio_transfer.py", "scripts/portfolio_transfer.md",
           "scripts/long_text.py", "tdmodel/portfolio_engine.py", "tdmodel/portfolio_trajectory.py")
_BASE_RANK = pr.rank


def corpus(series):
    check(series in ("C", "D"), "Expected transfer panel C or D")
    return portfolio_text if series == "C" else long_text


def design(series):
    names = corpus(series).CORPORA
    if series == "C":
        backend, archs, width, steps, passes, seed = pe, pe.ARCH, 128, 3200, (5, 20), 740000
    else:
        backend, archs = gap_engine, ("causal_mixer", "ema_ssm")
        width, steps, passes, seed = 192, 10240, (10, 40), 750000
    panels, rows = {}, {}
    for j, (arch, name, exposure) in enumerate(product(archs, names, passes)):
        for rep in (0, 1):
            panel = f"{series}{j:02d}{rep}"
            ids = panels[panel] = [panel+c for c in "abcd"]
            pair_seed = seed + 2*j + rep
            rates = list(pr.RATES)
            random.Random(pair_seed).shuffle(rates)
            for i, lr in zip(ids, rates, strict=True):
                rows[i] = dict(run_id=i, dataset=name, architecture=arch, cell=arch,
                               steps=steps, width=width, parameters=backend.parameters(arch, width),
                               train_bytes=512*steps//exposure, seed=pair_seed, lr=lr, wd=.075, schedule="cosine")
                backend.config(rows[i])
    return panels, rows


def profiles(root):
    result = pr.profiles(root)
    for gpu, arch in product(("0", "1"), pe.ARCH):
        path = root/"transfer-profile"/gpu/f"{arch}-128.json"
        d = read(path)
        cfg = d["config"]
        check(d["status"] == "passed" and d["atol"] == 0 and d["gpu"] == gpu
              and d["engine"] == file_sha(pe.__file__) and d["parameters"] == pe.parameters(arch, 128)
              and cfg["metadata"]["architecture"] == arch and cfg["model"]["width"] == 128
              and cfg["model"]["layers"] == 2 and cfg["precision"] == "float32"
              and {"resume", "A-B-A", "parent", "gradients", "snapshot", "train-eval"} <= set(d["checks"])
              and d["curve"][-1]["value"] < d["curve"][0]["value"]
              and d["checkpoint_sha256"] == file_sha(path.with_suffix(".pt")), "Invalid transfer profile")
        result[str(path.relative_to(root))] = file_sha(path)
    return result


def fit():
    check(file_sha(pr.FROZEN) == pr.SHA, "Original frozen fits changed")
    return dict(old=read(pr.FROZEN), new=pr.rp.fit(), trajectory=pt.fit())


def prepare(folder):
    panels, rows = design(folder.name)
    bindings = profiles(folder.parent)
    text = corpus(folder.name)
    corpora = {s: text.audit_dataset(s) for s in text.CORPORA}
    write_json(folder/"fit.json", fit())
    write_json(folder/"plan.json", dict(panels=panels, rows=rows, profiles=bindings, frozen=pr.SHA,
                                        fit=file_sha(folder/"fit.json"), sources={f: file_sha(f) for f in SOURCES},
                                        corpora=corpora, created=now()))


def rank(model, panel, arch):
    orders, estimates = _BASE_RANK(model, panel, arch)
    ids = sorted(panel, key=lambda i: panel[i]["lr"])
    for i, x in panel.items():
        estimates[i]["paths"] = pt.predict(model["trajectory"], x)
    for name in pt.METHODS:
        check(name not in orders, "Trajectory ranking collides with existing selector")
        orders[name] = sorted(ids, key=lambda i: estimates[i]["paths"][name][-1])
    orders["traj_consensus"] = sorted(ids, key=lambda i: sum(orders[m].index(i) for m in pt.MEMBERS))
    orders["traj_tail4"] = sorted(ids, key=lambda i: sum(estimates[i]["paths"][pt.PRIMARY][-4:])/4)
    return orders, estimates


def wave(folder, stage, plan):
    """Match the original ledger while routing all child processes to this module."""
    start, created = time.monotonic(), now()
    gate = None if stage == "prefix" else read(folder/"gate.json")
    digest = file_sha(folder/("gate.json" if gate else "plan.json"))
    work = pr.allocation(plan, stage, gate)
    if stage != "rest":
        (folder/("final" if stage == "selected" else stage)).mkdir()
    procs = []
    try:
        for idx in range(8):
            with (folder/"logs"/f"{stage}-{idx}.log").open("x") as log:
                procs.append(subprocess.Popen(
                    [sys.executable, "-m", "scripts.portfolio_transfer", str(folder), stage, str(idx), digest],
                    stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(idx//4), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}))
    finally:
        codes = [p.wait() for p in procs]
        write_json(folder/(stage+"-wave.json"), dict(created=created, completed=now(), work=work, codes=codes,
                                                     seconds=time.monotonic()-start, digest=digest))
    check(codes == [0]*8, "Worker failed. Inspect logs before retrying")
    print(now(), folder, stage, "complete", flush=True)


def worker(folder, stage, idx, digest):
    text = corpus(folder.name)
    check(stage in pr.STAGES and 0 <= idx < 8, "Unknown stage or worker")
    plan = read(folder/"plan.json")
    check(set(plan["sources"]) == set(SOURCES) and set(plan["corpora"]) == set(text.CORPORA),
          "Transfer bindings changed")
    # A worker is an isolated process. Restore even on exceptions to keep tests independent.
    saved = pr.ge, gap_collect.ge, pr.text
    try:
        pr.ge = gap_collect.ge = pe if folder.name == "C" else gap_engine
        pr.text = text
        pr.worker(folder, stage, idx, digest)
    finally:
        pr.ge, gap_collect.ge, pr.text = saved


def run(folder):
    corpus(folder.name)
    saved = pr.prepare, pr.rank, pr.wave
    try:
        pr.prepare, pr.rank, pr.wave = prepare, rank, wave
        pr.run(folder)
    finally:
        pr.prepare, pr.rank, pr.wave = saved


if __name__ == "__main__":
    if len(sys.argv) == 5:
        worker(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) in (3, 4):
        for name in sys.argv[2:]:
            run(Path(sys.argv[1])/name)
    else:
        raise SystemExit("Expected a prepared study root followed by C and/or D")
