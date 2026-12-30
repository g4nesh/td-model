"""Build a fresh Transformer development bank on two independent GPUs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from scripts import overnight_fit as engine, overnight_text as books
from tdmodel.horizon_metrics import check, read

ROOT = Path("runs/overnight-2026-12-30")
ARCH = {"gelu": (256, 4), "swiglu": (384, 6)}
MENUS = ("rate", "optimizer")
RATES = ((.00020, .00055, .0011, .0022),
         (.00030, .00075, .00145, .0026),
         (.00040, .00090, .00175, .0031))
BUNDLES = (("adam", .0001), ("adamw", .075), ("adamw", .2))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{time.time_ns()}.json")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n")
    if p.exists():
        check(sha(p) == sha(tmp), f"Inconsistent receipt {p}")
        tmp.unlink()
    else:
        os.replace(tmp, p)


def context(book, arch, menu, rep):
    k = books.CORPORA.index(book)
    w, d = ARCH[arch]
    seed = 740000 + k*1000 + list(ARCH).index(arch)*100 + MENUS.index(menu)*40 + rep*5
    groups = list(range(3))
    random.Random(seed).shuffle(groups)
    configs = []
    for g in groups:
        opt, wd = BUNDLES[g if menu == "optimizer" else 1]
        for lr in RATES[g]:
            configs.append(dict(optimizer=opt, wd=wd, batch=32, lr=lr))
    return dict(key=f"{book}-{arch}-{menu}-{rep}", dataset=book, architecture=arch,
                menu=menu, width=w, depth=d, context_length=64, rep=rep,
                train_bytes=books.TRAIN_BYTES[(k+rep) % 3], steps=1600, seed=seed, configs=configs)


def contexts(works, reps=1):
    return [context(b, a, m, r) for r in range(reps) for b in works for a in ARCH for m in MENUS]


def row(c, i, repeat=0):
    return dict(run_id=f"{c['key']}-{i}-{repeat}", seed=c["seed"]+repeat,
                **{k: c[k] for k in ("dataset", "architecture", "width", "depth", "steps", "train_bytes")},
                **c["configs"][i])


def preflight(gpu):
    for a in ARCH:
        for opt, wd in BUNDLES[:2]:
            fixture = dict(row(context(books.DEVELOPMENT[0], a, "rate", 0), 1), optimizer=opt, wd=wd)
            report = engine.preflight(fixture)
            save(ROOT/f"profile/{gpu}-{a}-{opt}.json", dict(report, config=fixture))
            print(gpu, a, opt, "passed", report["projected_fit_s"], flush=True)


def check_profiles():
    for a in ARCH:
        for opt, wd in BUNDLES[:2]:
            profiles = [read(ROOT/f"profile/{g}-{a}-{opt}.json") for g in range(2)]
            check(all(p["status"] == "passed" and p["runtime"]["gpu"] == str(g)
                      and p["config"] == dict(row(context(books.DEVELOPMENT[0], a, "rate", 0), 1),
                                             optimizer=opt, wd=wd)
                      for g, p in enumerate(profiles)) and
                  profiles[0]["state_sha256"] == profiles[1]["state_sha256"], "GPU verification failed")


def development(gpu):
    check_profiles()
    jobs = contexts(books.DEVELOPMENT)
    random.Random(9327).shuffle(jobs)
    for c in jobs:
        # One menu per device per work and architecture.
        if (MENUS.index(c["menu"])+books.CORPORA.index(c["dataset"])) % 2 != gpu:
            continue
        data = books.load_subset(c)[0]
        for i in range(12):
            p = ROOT/f"dev/{c['key']}/{i}.json"
            if not p.exists():
                live = engine.Live(row(c, i), data)
                receipt = live.advance(100)
                live.close()
                save(p, receipt)
            x = read(p)
            check(x["row"] == row(c, i) and x["status"] == "completed", "Incomplete development run")
            print(gpu, time.time(), c["key"], i, round(x["elapsed_s"], 3),
                  round(x["validation"][-1], 5), flush=True)


def parallel(module, phase):
    jobs = [subprocess.Popen([sys.executable, "-Bu", "-m", module, phase, str(g)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OPENBLAS_NUM_THREADS="1",
                     MKL_NUM_THREADS="1", OMP_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8"))
            for g in range(2)]
    codes = [p.wait() for p in jobs]
    check(codes == [0, 0], f"{phase} failed {codes}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=["profile", "dev"])
    cli.add_argument("gpu", type=int, nargs="?")
    args = cli.parse_args()
    if args.gpu is None:
        parallel("scripts.overnight_dev", args.phase)
        check_profiles()
    elif args.phase == "profile":
        preflight(args.gpu)
    else:
        development(args.gpu)
