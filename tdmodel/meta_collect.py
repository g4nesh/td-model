"""One prospectively sealed GRU forecast at step 160 for each independent run."""
import argparse
import json
from pathlib import Path
import time

from .architecture_collect import config
from .architecture_models import engine
from .horizon_collect import now
from .horizon_metrics import check, read
from .meta_freeze import predict, sources, targets
from .trajectory_collect import _save_checkpoint, file_sha, load_data, write_json
from .transition_collect import visible
from .transition_state import measure


def bound(root, expected):
    lock = read(root/"lock.json")
    check(file_sha(root/"lock.json") == expected, "Unexpected model seal")
    check(file_sha(root/"model.json") == lock["model"], "Weights changed")
    check(file_sha(root/"plan.json") == lock["plan"], "Plan changed")
    saved = read(root/"plan.json")
    check(saved["targets"] == targets() and saved["sources"] == sources(), "Source or targets changed")
    for gpu in (0, 1):
        check(read(root/f"profile{gpu}.json")["checks"] == "passed", "Profile failed")
        rec = read(root/f"restore{gpu}.json")
        check(rec["device"] == "cuda" and all(rec[k] for k in (
            "unchanged_resume_equal", "sibling_order_independent", "checkpoint_unmodified")),
            "CUDA restoration failed")
    return saved


def init(root, expected):
    bound(root, expected)
    for name in ("targets", "locks", "attempts", "checkpoints"):
        (root/name).mkdir()


def run(root, expected, worker):
    saved = bound(root, expected)
    model = read(root/"model.json")
    data, meta = load_data(Path("data/gpu-poc-text-20261120"))
    for r in saved["targets"][worker::4]:
        start = time.monotonic()
        rid = r["run_id"]
        info = dict(r, started_utc=now(), worker=worker, config=config(r), data=meta,
                    plan_sha256=file_sha(root/"plan.json"), model_lock=expected)
        write_json(root/"attempts"/(rid+".json"), info)
        try:
            obj = engine(info["config"], data)
            check(sum(p.numel() for p in obj.model.parameters()) == 1894320, "Wrong GRU")
            state = []
            for step in range(40, 161, 40):
                obj.train_to(step)
                state.append(measure(obj))
            checkpoint = root/"checkpoints"/f"{rid}-160.pt"
            _save_checkpoint(checkpoint, obj.snapshot())
            hashes = {"160": file_sha(checkpoint)}
            x = visible(r, [v["value"] for v in obj.curve], state)
            forecasts = predict(model, x)
            check(sorted(forecasts) == saved["methods"], "Method set changed")
            seal = root/"locks"/f"{rid}-160.json"
            write_json(seal, dict(run_id=rid, cutoff=160, visible=x, forecasts=forecasts,
                                  model_lock=expected, checkpoint=hashes["160"], issued_utc=now()))
            locked = {"160": dict(sha256=file_sha(seal), resume_utc=now())}
            for step in range(200, 801, 40):
                obj.train_to(step)
            final = root/"checkpoints"/f"{rid}-800.pt"
            _save_checkpoint(final, obj.snapshot())
            hashes["800"] = file_sha(final)
            info.update(loss=[v["value"] for v in obj.curve], state=state, checkpoints=hashes,
                        telemetry=obj.telemetry, locks=locked, status="completed",
                        completed_utc=now(), elapsed_s=time.monotonic()-start)
            write_json(root/"targets"/(rid+".json"), info)
            print(rid, info["completed_utc"], info["elapsed_s"], flush=True)
        except BaseException as exc:
            write_json(root/"attempts"/(rid+".failed.json"),
                       dict(info, error=str(exc), elapsed_s=time.monotonic()-start))
            raise


def combine(root, expected):
    saved = bound(root, expected)
    rows = []
    for r in saved["targets"]:
        rid = r["run_id"]
        record = read(root/"targets"/(rid+".json"))
        path = root/"locks"/f"{rid}-160.json"
        check(file_sha(path) == record["locks"]["160"]["sha256"], "Forecast seal changed")
        item = read(path)
        check(item["model_lock"] == expected and item["run_id"] == rid, "Wrong forecast seal")
        for method in saved["methods"]:
            rows.append(dict(run_id=rid, cutoff=160, method=method, prediction=item["forecasts"][method]))
    with (root/"predictions.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("expected", help="Precommitted lock.json SHA256")
    parser.add_argument("stage", choices=("init", "targets", "combine"))
    parser.add_argument("--worker", type=int, choices=range(4))
    args = parser.parse_args()
    if args.stage == "targets":
        check(args.worker is not None, "Specify --worker")
        run(args.root, args.expected, args.worker)
    else:
        {"init": init, "combine": combine}[args.stage](args.root, args.expected)
