"""Exploratory, post-pilot correction of historical trajectories using early deviations."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

from . import trajectory_forecast as tf
from . import trajectory_gaps as gaps
from .trajectory_collect import write_json, file_sha
from .trajectory_metrics import _accuracy, _comparison, BOOTSTRAP_SEED, BOOTSTRAP_DRAWS

METHODS = ("prefix", "loss", "full")


def reference(target, training, keys):
    """The training row itself and all its variants must be excluded from its anchor."""
    donors = [r for r in training if r["recipe"] != target["recipe"] and
              all(r[k] == target[k] for k in ("lr", "steps", "schedule"))]
    if not donors:
        raise ValueError("No support for a historical curve")
    def vector(row, block):
        if block == "prefix":
            return np.array(row["prefix"])
        return np.array([row["state"][k] for k in keys[block]])
    differences = {b: (vector(target, b) - np.mean([vector(d, b) for d in donors], axis=0)).tolist()
                   for b in ("prefix", "loss", "update")}
    return [d["run_id"] for d in donors], {"blocks": differences}, np.mean([d["future"] for d in donors], axis=0)


def score(rows, forecasts):
    y = np.array([r["future"] for r in rows])
    groups = np.array([r["recipe"] for r in rows])
    recipes = sorted(set(groups))
    ix = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(recipes), (BOOTSTRAP_DRAWS, len(recipes)))
    report = {}
    errors = {}
    for method in ("lookup", *METHODS):
        p = np.array([forecasts[r["run_id"], method] for r in rows])
        errors[method] = abs(p-y)
        stats = _accuracy(p, y)
        stats["mean_signed_error"] = (p-y).mean(axis=0).tolist()
        stats["final_underpredictions"] = int(np.sum(p[:, -1] < y[:, -1]))
        for baseline in ("lookup", "prefix"):
            if baseline == method or baseline not in errors:
                continue
            stats[f"vs_{baseline}"] = {name: _comparison(errors[baseline][:, indices].mean(axis=1),
                errors[method][:, indices].mean(axis=1), groups, recipes, ix)
                for name, indices in (("trajectory", slice(None)), ("endpoint", [-1]), ("first", [0]))}
        report[method] = stats
    return report


def run(root, output, device):
    output.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    plan = json.loads((root / "plan.json").read_text())
    rows, fields = tf.load_inputs(plan, root / "inputs")
    folds = tf.validate_plan(plan)
    state = {"loss": [k for k in fields if k.startswith("loss_") and k != "loss_mean"],
             "update": [k for k in fields if k.startswith(("grad_", "adam_"))]}
    torch = tf.torch
    write_json(output / "manifest.json", {
        "protocol": "post-hoc development, reused panel and folds, no new language model training",
        "device": device, "torch": str(torch.__version__), "cuda": torch.version.cuda, "python": platform.python_version(),
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "source": {n: file_sha(Path(__file__).with_name(n + ".py")) for n in
                   ("trajectory_residual", "trajectory_forecast", "trajectory_gaps", "trajectory_metrics")},
        "plan_sha256": file_sha(root / "plan.json"), "inputs": {r["run_id"]: file_sha(
            root / "inputs" / (r["run_id"] + ".json")) for r in rows},
        "folds": folds, "state": state, "methods": list(METHODS), "penalty_per_row": gaps.RIDGE_PER_PAIR,
        "reference": "same rate, budget and schedule in outer training, excluding own recipe",
        "uncertainty": "descriptive paired recipe percentile intervals conditional on fits, 4000 draws"})
    predictions = {}
    with (output / "predictions.jsonl").open("x") as stream:
        for fold, train, held in tf.split_rows(rows, folds):
            if {r["recipe"] for r in train} & {r["recipe"] for r in held}:
                raise ValueError("Recipe overlap")
            train_ids, held_ids = ([r["run_id"] for r in subset] for subset in (train, held))
            donors, features, base = {}, {}, {}
            for r in train + held:
                rid = r["run_id"]
                visible = {k: r[k] for k in ("lr", "steps", "schedule", "recipe", "state", "prefix")}
                donors[rid], features[rid], base[rid] = reference(visible, train, state)
                if len(donors[rid]) != (4 if rid in train_ids else 6):
                    raise ValueError("Unexpected reference count for pilot")
            y = np.array([r["future"] - base[r["run_id"]] for r in train])
            for method in ("lookup", *METHODS):
                p = np.array([base[rid] for rid in held_ids])
                if method != "lookup":
                    model = gaps.fit([features[rid] for rid in train_ids], y, method, device)
                    write_json(output / f"fold-{fold}-{method}.json", {
                        "fold": fold, "train_ids": train_ids, "held_ids": held_ids, "donors": donors, **model})
                    p += gaps.predict(model, [features[rid] for rid in held_ids], device)
                for rid, estimate in zip(held_ids, p, strict=True):
                    predictions[rid, method] = estimate
                    stream.write(json.dumps(dict(run_id=rid, method=method, prediction=estimate.tolist()), allow_nan=False)+"\n")
                stream.flush()
    stats = score(rows, predictions)
    summary = {"fits": 4*len(METHODS), "runs": len(rows), "methods": stats, "wall_seconds": time.perf_counter()-t0}
    write_json(output / "summary.json", summary)
    write_json(output / "files.json", {p.name: file_sha(p) for p in output.iterdir() if p.is_file()})
    print({k: v["trajectory_mae"] for k, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    try:
        run(args.root, args.output, args.device)
    except Exception as exc:
        if not isinstance(exc, FileExistsError) and args.output.is_dir():
            write_json(args.output / "failure.json", {"error": str(exc)})
        raise
