"""Prospective GPU experiment. Each stage requires a separately hashed receipt."""
import argparse
from pathlib import Path
import os
import time

from . import simulation_engine as se
from .branching import _torch
from .horizon_collect import now
from .horizon_metrics import check, read
from .trajectory_collect import _save_checkpoint, file_sha, load_data, write_json
from .transition_state import measure

HISTORY = "hybrid-transfer-2026-12-27"
PARENT = Path("reports") / HISTORY
RATES = (.000433, .001109, .002213)
HORIZONS = (6400, 12800)
WORKERS = 8


def design():
    # The same seed and examples within each ranking pool. Disjoint across pools.
    rows = []
    for i, arch in enumerate(se.SPECS):
        for j, horizon in enumerate(HORIZONS):
            panel = "ABCD"[2*i+j]
            for a, rate in enumerate(RATES):
                for b, schedule in enumerate(("flat", "cosine")):
                    rows.append(dict(architecture=arch, cell=arch, steps=horizon, schedule=schedule,
                                     lr=rate, wd=.075, seed=161000+2*i+j, panel=panel,
                                     run_id=f"{panel}{2*a+b+1}"))
    return rows


def work(worker):
    # Each physical device gets half the rows in every panel.
    return [r for i, r in enumerate(design()) if (i//2+i%2)%2 == worker%2][worker//2::4]


def sources():
    return {p: file_sha(p) for p in (
        "tdmodel/simulation_collect.py", "tdmodel/simulation_engine.py", "tdmodel/trajectory_collect.py",
        "tdmodel/branching.py", "tdmodel/transition_state.py", "tdmodel/architecture_collect.py",
        "tdmodel/horizon_collect.py", "tdmodel/horizon_metrics.py", "scripts/simulation_preflight.py",
        "scripts/simulation_stage.sh")}


def prepare(root):
    from scripts.verify_meta import prior_paths, check_freshness
    from .double_collect import frozen
    frozen(PARENT)
    previous = root.parent/HISTORY
    fresh = check_freshness([*prior_paths(root.parent), root.parent/"meta-gru-2026-12-27"/"plan.json",
                             previous/"plan.json", previous.with_name(HISTORY+"-double")/"plan.json"], design())
    profiles = {}
    for i in (0, 1):
        for arch in se.SPECS:
            name = f"profile{i}/{arch}.json"
            p = read(root/name)
            check(p["gpu"] == str(i) and p["status"] == "passed" and p["engine"] == file_sha(se.__file__)
                  and p["parameters"] == se.SPECS[arch]["parameters"], "Wrong profile")
            profiles[name] = file_sha(root/name)
    old = read(PARENT/"adaptive.json")
    for name, digest in old["sources"].items():
        check(file_sha((Path("scripts") if name.endswith(".py") else PARENT)/name) == digest, "Adaptive drift")
    write_json(root/"plan.json", dict(
        created=now(), targets=design(), specs=se.SPECS, profiles=profiles, sources=sources(), freshness=fresh,
        workers=WORKERS, data="Same pinned WikiText-2 byte train/validation. No test split.",
        adaptive=old["sources"], parent={name:file_sha(PARENT/name) for name in
                                       ("model.json","legacy.json","adaptive.json","lock.json")},
        status="Prospective exploratory transfer and ranking pilot. No full-study inference.",
        primary="Frozen adaptive vs prefix power, frozen_20, PCA and reference decay. Equal panel mean of MAE on 16 suffix points.",
        secondary="Endpoint MAE, PPL within 5%, bias, regret and best retained out of two of six, exact random control.",
        blocking="One seed per architecture x budget panel, six correlated configurations. Four ranking tasks.",
        simulation="Joint remaining-gain regression vs speed ablation and neighbors on prior 112 curves only.",
        frontier="Blind prefix only, simulator assisted, and simulator shortlist, scored on matched support.",
        schedule="Lock adaptive before prefix. Freeze remaining algorithms and forecasts before any suffix training.",
        observation="0 to 20% by 5%, forecast 25 to 100% by 5%. Matched LR warmup first 5%.",
        missing="Keep failed records. No complete-grid score if any trial missing. No substitution."))
    print(file_sha(root/"plan.json"))


def check_stage(root, stage, digest):
    plan = read(root/"plan.json")
    check(plan["targets"] == design() and plan["sources"] == sources(), "Plan or code mismatch")
    for name, sha in plan["profiles"].items():
        path = root/name
        check(file_sha(path) == sha and file_sha(path.with_suffix(".pt")) == read(path)["checkpoint_sha256"],
              "Profile or checkpoint changed")
    plan_sha = file_sha(root/"plan.json")
    if stage == "prefix":
        check(digest == plan_sha, "Incorrect plan digest")
    else:
        gate = root/"gate.json"
        check(file_sha(gate) == digest, "Incorrect forecast gate")
        record = read(gate)
        check(record["plan"] == plan_sha and record["forecasts"] and record["frontier"], "Missing commitment")
        for r in design():
            rid = r["run_id"]
            check(file_sha(root/"prefix"/(rid+".json")) == record["prefix"][rid], "Changed prefix")
    return plan_sha


def collect(root, stage, digest, plan_sha, worker, row, data, meta):
    rid = row["run_id"]
    h = row["steps"]
    cfg = se.config(row)
    start = time.monotonic()
    item = dict(row=row, stage=stage, started_utc=now(), worker=worker, config=cfg, data=meta,
                gate=digest, plan=plan_sha, gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    attempt = root/"attempts"/f"{stage}-{rid}.json"
    write_json(attempt, item)
    try:
        state = []
        if stage == "prefix":
            obj = se.engine(cfg, data)
            indices = range(1, 5)
        else:
            prefix = read(root/"prefix"/(rid+".json"))
            path = root/"checkpoints"/(rid+"-prefix.pt")
            check(prefix["checkpoint"] == file_sha(path) and prefix["row"] == row and
                  prefix["config"] == cfg and prefix["data"] == meta and prefix["plan"] == plan_sha
                  and prefix["gpu"] == item["gpu"], "Changed checkpoint inputs")
            obj = se.engine(cfg, data, _torch().load(path, map_location="cpu", weights_only=False))
            check(obj.step == h//5 and prefix["loss"] == [v["value"] for v in obj.curve], "Wrong restore")
            indices = range(5, 21)
        n = sum(p.numel() for p in obj.model.parameters())
        check(n == se.SPECS[row["architecture"]]["parameters"], "Wrong model size")
        for tick in indices:
            obj.train_to(tick*h//20)
            if stage == "prefix":
                state.append(measure(obj))
            print(now(), rid, obj.step, flush=True)  # progress only
        check([v["step"] for v in obj.curve] == list(range(0, obj.step+1, h//20)), "Incomplete curve")
        path = root/"checkpoints"/f"{rid}-{stage}.pt"
        _save_checkpoint(path, obj.snapshot())
        item.update(checkpoint=file_sha(path), parameters=n, state=state, telemetry=obj.telemetry,
                    loss=[v["value"] for v in obj.curve], status="completed",
                    completed_utc=now(), elapsed_s=time.monotonic()-start)
        write_json(root/stage/(rid+".json"), item)
    except BaseException as exc:
        write_json(attempt.with_suffix(".failed.json"), dict(item, error=str(exc), elapsed_s=time.monotonic()-start))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("prepare","prefix","final"))
    parser.add_argument("digest", nargs="?")
    parser.add_argument("worker", type=int, choices=range(WORKERS), nargs="?")
    a = parser.parse_args()
    if a.stage == "prepare":
        return prepare(a.root)
    check(a.worker is not None and os.environ["CUDA_VISIBLE_DEVICES"] == str(a.worker%2), "Wrong GPU")
    sha = check_stage(a.root, a.stage, a.digest)
    data, meta = load_data("data/gpu-poc-text-20261120")
    for row in work(a.worker):
        collect(a.root, a.stage, a.digest, sha, a.worker, row, data, meta)


if __name__ == "__main__":
    main()
