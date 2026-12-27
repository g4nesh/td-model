"""Two-stage collection with immutable attempts, checkpoint hashes and prediction seals."""
import argparse
import json
import time
from pathlib import Path

from . import hybrid_engine as he
from . import hybrid_study as study
from .horizon_collect import now
from .horizon_metrics import check, read
from .trajectory_collect import _save_checkpoint, file_sha, load_data, write_json


def bound(root, expected):
    check(file_sha(root/"plan.json") == expected, "Use the published plan digest")
    plan = read(root/"plan.json")
    check(plan["sources"] == study.sources() and plan["methods"] == study.methods(), "Source drift")
    for stage in ("development","targets"):
        check(plan[stage] == study.design(stage), "Plan drift")
    check(file_sha(root/"legacy.json") == study.OLD_SHA == plan["legacy_sha256"], "Legacy drift")
    for a in study.ARCHS:
        check(read(root/f"profile-{a}.json")["checks"] == "passed", "Profile missing")
    return plan


def init(root, expected):
    bound(root, expected)
    for name in ("development","targets","attempts","checkpoints","locks"):
        (root/name).mkdir()


def freeze(root, expected):
    p = bound(root, expected)
    check(not list((root/"attempts").glob("t*")), "Targets already started")
    files = [root/"development"/(r["run_id"]+".json") for r in p["development"]]
    model = study.fit([read(f) for f in files])
    write_json(root/"model.json", model)
    write_json(root/"lock.json", dict(plan=expected, model=file_sha(root/"model.json"),
               legacy=study.OLD_SHA, development={f.stem:file_sha(f) for f in files}, locked_utc=now()))
    print("Fit complete", file_sha(root/"lock.json"), flush=True)


def models(root, expected, lock):
    check(lock and file_sha(root/"lock.json") == lock, "Unexpected donor lock")
    receipt = read(root/"lock.json")
    check(receipt["plan"] == expected and receipt["model"] == file_sha(root/"model.json")
          and receipt["legacy"] == study.OLD_SHA, "Model changed")
    return read(root/"model.json"), read(root/"legacy.json")


def collect(root, expected, stage, worker, lock=None):
    p = bound(root, expected)
    target = stage == "targets"
    if target:
        model, legacy = models(root, expected, lock)
    data, meta = load_data(Path("data/gpu-poc-text-20261120"))
    for r in p[stage][worker::4]:
        start = time.monotonic()
        rid = r["run_id"]
        item = dict(r, stage=stage, started_utc=now(), worker=worker, config=he.config(r), data=meta,
                    plan_sha256=expected, model_lock=lock)
        write_json(root/"attempts"/(rid+".json"), item)
        try:
            obj = he.engine(item["config"], data)
            params = sum(t.numel() for t in obj.model.parameters())
            check(1_850_000 <= params <= 1_940_000, "Changed scale")
            state, ckpts = [], {}
            for step in study.GRID[1:5]:
                obj.train_to(step)
                state.append(he.measure(obj))
            checkpoint = root/"checkpoints"/(rid+"-320.pt")
            _save_checkpoint(checkpoint, obj.snapshot())
            ckpts["320"] = file_sha(checkpoint)
            x = dict(architecture=r["architecture"], lr=r["lr"], schedule=r["schedule"],
                     loss=[q["value"] for q in obj.curve], state=state)
            forecasts = study.predict(model,legacy,x) if target else {}
            seal = root/"locks"/(rid+"-320.json")
            write_json(seal, dict(run_id=rid, cutoff=320, visible=x, forecasts=forecasts,
                                  model_lock=lock, checkpoint=ckpts["320"], issued_utc=now()))
            binding = dict(sha256=file_sha(seal), resume_utc=now())
            for step in study.GRID[5:]:
                obj.train_to(step)
            check([q["step"] for q in obj.curve] == study.GRID, "Wrong evaluation steps")
            checkpoint = root/"checkpoints"/(rid+"-1600.pt")
            _save_checkpoint(checkpoint, obj.snapshot())
            ckpts["1600"] = file_sha(checkpoint)
            item.update(parameters=params, loss=[q["value"] for q in obj.curve], state=state,
                        checkpoints=ckpts, telemetry=obj.telemetry, seal=binding, status="completed",
                        completed_utc=now(), elapsed_s=time.monotonic()-start)
            write_json(root/stage/(rid+".json"),item)
            print(rid, item["completed_utc"], item["elapsed_s"], flush=True)
        except BaseException as error:
            write_json(root/"attempts"/(rid+".failed.json"),
                       dict(item, error=str(error), elapsed_s=time.monotonic()-start))
            raise


def combine(root, expected, lock):
    p = bound(root, expected)
    models(root, expected, lock)
    rows = []
    for r in p["targets"]:
        rid = r["run_id"]
        path = root/"locks"/(rid+"-320.json")
        item = read(root/"targets"/(rid+".json"))
        check(item["seal"]["sha256"] == file_sha(path), "Seal mismatch")
        seal = read(path)
        check(seal["model_lock"] == item["model_lock"] == lock and seal["run_id"] == rid, "Wrong seal")
        for method in p["methods"]:
            rows.append(dict(run_id=rid, method=method, cutoff=320, prediction=seal["forecasts"][method]))
    with (root/"predictions.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False),file=f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("expected")
    ap.add_argument("stage",choices=("init","development","freeze","targets","combine"))
    ap.add_argument("--worker",type=int,choices=range(4))
    ap.add_argument("--lock")
    a = ap.parse_args()
    if a.stage in ("development","targets"):
        check(a.worker is not None, "Missing worker")
        collect(a.root,a.expected,a.stage,a.worker,a.lock)
    elif a.stage == "combine":
        combine(a.root,a.expected,a.lock)
    else:
        {"init":init,"freeze":freeze}[a.stage](a.root,a.expected)
