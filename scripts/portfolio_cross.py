"""Long-run transfer to held-out architecture and text combinations."""
from itertools import product
from pathlib import Path
import os
import random
import subprocess
import sys
import time

from scripts import gap_collect, long_text, portfolio_run as pr, portfolio_transfer as tr
from tdmodel import portfolio_engine as pe
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

SOURCES = (*tr.SOURCES, "scripts/portfolio_cross.py", "scripts/portfolio_cross.md")
profiles, fit = tr.profiles, tr.fit


def corpus(series):
    check(series == "F", "Expected F")
    return long_text


def design(series):
    names = corpus(series).CORPORA
    backend, archs, width, steps, passes, seed = pe, pe.ARCH, 128, 8000, (10, 40), 770000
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
    orders, estimates = tr.rank(model, panel, arch)
    progress = orders["traj_progress"]
    split = orders["reversal_split"]
    orders["progress_vote"] = sorted(progress, key=lambda i: progress.index(i)+split.index(i))
    for alt in ("reversal_split", "rp_local"):
        orders["progress_plus_"+alt] = [progress[0], *[i for i in orders[alt] if i != progress[0]]]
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
                    [sys.executable, "-m", "scripts.portfolio_cross", str(folder), stage, str(idx), digest],
                    stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(idx//4), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}))
    finally:
        codes = [p.wait() for p in procs]
        write_json(folder/(stage+"-wave.json"), dict(created=created, completed=now(), work=work, codes=codes,
                                                     seconds=time.monotonic()-start, digest=digest))
    check(codes == [0]*8, "Worker failed. Inspect logs before retrying")
    print(now(), folder, stage, "complete", flush=True)


def worker(folder, stage, idx, digest):
    # Isolated worker process. The A–E code and its sealed source files stay unchanged.
    pr.ge = gap_collect.ge = pe
    pr.text = corpus(folder.name)
    pr.worker(folder, stage, idx, digest)


def run(folder):
    corpus(folder.name)
    saved = pr.prepare, pr.rank, pr.wave
    try:
        pr.prepare, pr.rank, pr.wave = prepare, rank, wave
        pr.run(folder)
    finally:
        pr.prepare, pr.rank, pr.wave = saved


def score_paths(folder):
    # Retain the original A–D report and its exact scorer checksum.
    from scripts import portfolio_paths as paths
    model = pt.fit()
    files = {k: folder/(k+".json") for k in ("plan", "gate", "issued", "trajectories", "fit", "audit")}
    plan, gate, issue, truth, fitted, audit = map(read, files.values())
    check(audit["status"] == "passed" and audit["gate"] == file_sha(files["gate"])
          and gate["plan"] == file_sha(files["plan"]) and gate["issued"] == file_sha(files["issued"])
          and plan["fit"] == file_sha(files["fit"]) and model["training"] == fitted["trajectory"]["training"],
          "Changed F artifacts")
    bundle = paths._forecast("F", model, plan, issue)
    summary = paths.summarize(paths._records("F", plan, issue, bundle, truth), model)
    summary.update(series="F", regime="prospective", files={k: file_sha(v) for k, v in files.items()},
                   wrapper_sha256=file_sha(__file__))
    paths.save(folder/"paths.json", summary)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        worker(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv)==3 and sys.argv[1]=="--score-paths":
        score_paths(Path(sys.argv[2])/"F")
    elif len(sys.argv) == 2:
        run(Path(sys.argv[1])/"F")
    else:
        raise SystemExit("Expected study root")
