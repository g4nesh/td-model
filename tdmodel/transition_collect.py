"""Prospective large-GRU forecasts. Seal each observation before taking the next step."""
import argparse
import json
from pathlib import Path
import time

from .architecture_collect import config
from .architecture_models import engine
from .horizon_collect import now
from .horizon_metrics import check, read
from .trajectory_collect import _save_checkpoint, file_sha, load_data, write_json
from .transition_fit import COMPLETE, CUTOFFS, METHODS, fit, predict
from .transition_state import measure

RATES = {"development": (.00031, .00055, .00092, .00158, .00265),
         "targets": (.00038, .00049, .00073, .00112, .00142, .00202)}
MODULES = ("transition_collect", "transition_fit", "transition_state", "architecture_collect",
           "architecture_models", "trajectory_collect", "horizon_collect", "horizon_metrics", "branching")


def plan(stage):
    base = 98000 if stage == "development" else 99000
    return [dict(run_id=f"{stage[0]}{j}-{schedule}-{rep}", seed=base+10*j+rep,
                 lr=lr, schedule=schedule, width=270, layers=4, architecture="gru",
                 wd=.075, cell="gru_large", steps=800)
            for j, lr in enumerate(RATES[stage])
            for schedule in ("flat", "cosine") for rep in range(4)]


def sources():
    return {name: file_sha(Path(__file__).with_name(name + ".py")) for name in MODULES}


def init(root):
    for i in (0, 1):
        check(read(root/f"profile{i}.json")["checks"] == "passed", "Profile missing")
        rec = read(root/f"restore{i}.json")
        check(all(rec[k] for k in ("unchanged_resume_equal", "sibling_order_independent",
                                    "checkpoint_unmodified")), "Restoration failed")
    for directory in (*RATES, "checkpoints", "attempts", "locks"):
        (root/directory).mkdir()
    write_json(root/"plan.json", dict(created=now(), sources=sources(), cutoffs=CUTOFFS, methods=METHODS,
              query_steps=list(range(200, 801, 40)), **{k: plan(k) for k in RATES}))


def freeze(root):
    check(not list((root/"attempts").glob("t*")), "Targets started")
    rows, hashes = [], {}
    for r in plan("development"):
        p = root/"development"/(r["run_id"]+".json")
        item = read(p)
        check(item["status"] == "completed" and all(item[k] == v for k,v in r.items()), "Bad donor")
        rows.append({k: item[k] for k in sorted(COMPLETE)})
        hashes[r["run_id"]] = file_sha(p)
    model = fit(rows)
    write_json(root/"model.json", model)
    write_json(root/"lock.json", dict(model=file_sha(root/"model.json"), plan=file_sha(root/"plan.json"),
                                     development=hashes, locked_utc=now()))


def visible(r, loss, state):
    return dict(cell=r["cell"], lr=r["lr"], schedule=r["schedule"], loss=list(loss), state=list(state))


def run(root, stage, worker):
    plan_path = root/"plan.json"
    saved = read(plan_path)
    check(saved[stage] == plan(stage) and saved["sources"] == sources(), "Study changed")
    data, meta = load_data(Path("data/gpu-poc-text-20261120"))
    target = stage == "targets"
    lock = None
    if target:
        seal = read(root/"lock.json")
        check(seal["plan"] == file_sha(plan_path) and seal["model"] == file_sha(root/"model.json"), "Seal changed")
        lock = file_sha(root/"lock.json")
        model = read(root/"model.json")
    for r in plan(stage)[worker::4]:
        start = time.monotonic()
        rid = r["run_id"]
        info = dict(r, started_utc=now(), worker=worker, config=config(r), data=meta,
                    plan_sha256=file_sha(plan_path), model_lock=lock)
        write_json(root/"attempts"/(rid+".json"), info)
        try:
            obj = engine(info["config"], data)
            check(sum(p.numel() for p in obj.model.parameters()) == 1894320, "Wrong GRU")
            state, locks, checkpoints = [], {}, {}
            for step in range(40, 801, 40):
                obj.train_to(step)
                if step <= 160:
                    state.append(measure(obj))
                if step == 800 or (target and step in CUTOFFS):
                    p = root/"checkpoints"/f"{rid}-{step}.pt"
                    _save_checkpoint(p, obj.snapshot())
                    checkpoints[str(step)] = file_sha(p)
                if target and step in CUTOFFS:
                    x = visible(r, [v["value"] for v in obj.curve], state)
                    predictions = predict(model, x)
                    p = root/"locks"/f"{rid}-{step}.json"
                    write_json(p, dict(run_id=rid, cutoff=step, visible=x, forecasts=predictions,
                                       model_lock=lock, checkpoint=checkpoints[str(step)], issued_utc=now()))
                    locks[str(step)] = dict(sha256=file_sha(p), resume_utc=now())
            info.update(loss=[v["value"] for v in obj.curve], state=state, checkpoints=checkpoints,
                        telemetry=obj.telemetry, locks=locks, status="completed",
                        completed_utc=now(), elapsed_s=time.monotonic()-start)
            write_json(root/stage/(rid+".json"), info)
            print(rid, info["completed_utc"], info["elapsed_s"], flush=True)
        except BaseException as exc:
            write_json(root/"attempts"/(rid+".failed.json"), dict(info, error=str(exc), elapsed_s=time.monotonic()-start))
            raise


def combine(root):
    rows = []
    for r in plan("targets"):
        rid = r["run_id"]
        record = read(root/"targets"/(rid+".json"))
        for step in CUTOFFS:
            path = root/"locks"/f"{rid}-{step}.json"
            check(file_sha(path) == record["locks"][str(step)]["sha256"], "Prediction changed")
            item = read(path)
            for method in METHODS:
                rows.append(dict(run_id=rid, cutoff=step, method=method, prediction=item["forecasts"][method]))
    with (root/"predictions.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=(*RATES, "init", "freeze", "combine"))
    parser.add_argument("--worker", type=int, choices=range(4))
    args = parser.parse_args()
    if args.stage in RATES:
        check(args.worker is not None, "Specify --worker")
        run(args.root, args.stage, args.worker)
    else:
        {"init": init, "freeze": freeze, "combine": combine}[args.stage](args.root)
