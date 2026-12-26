"""Exploratory one-shot loss forecasts from the archived WikiText sweep."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "runs/gpu-poc-20261120"
INDEX = ROOT / "catalog/artifact_snapshots/forecasting-baselines-2026-11-22.files.json"
DESIGN = ROOT / "reports/forecasting-pilot-2026-12-26/design.md"
QUERIES = (100, 250, 500, 750, 1000)
RATES = (0.0003, 0.0006, 0.0012, 0.0024)
DECAYS = (0.03, 0.1, 0.3)
CAP_SECONDS = 60


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


@dataclass(frozen=True)
class Context:
    recipe: int
    replicate: int
    lr: float
    wd: float
    loss50: float
    telemetry50: tuple[float, ...]
    small50: float
    anchor: tuple[float, ...]


def step50(row):
    loss, = [p["value"] for p in row["curve"] if p["step"] == 50]
    t, = [p for p in row["metadata"]["observed_telemetry"] if p["step"] == 50]
    return loss, (t["train_loss"], t["gradient_norm"], t["weight_norm"])


def trajectory(row):
    curve = {p["step"]: p["value"] for p in row["curve"]}
    return tuple(curve[t] for t in QUERIES)


def context(large, small):
    # Only values in this type can reach the forecast function at inference.
    m, r = large["metadata"], large["recipe"]
    return Context(m["poc_recipe_index"], m["poc_replicate"], r["learning_rate"],
                   r["weight_decay"], *step50(large), step50(small)[0], trajectory(small))


def load():
    check(sha(INDEX) == json.loads(INDEX.with_name("forecasting-baselines-2026-11-22.json").read_text())
          ["files_manifest_sha256"], "Wrong source index")
    index = {p["path"]: p["sha256"] for p in json.loads(INDEX.read_text())["files"]}
    hashes = {}

    def read(name):
        key = f"{BASE}/{name}"
        data = (ROOT / key).read_bytes()
        hashes[key] = hashlib.sha256(data).hexdigest()
        check(hashes[key] == index[key], f"Snapshot mismatch for {key}")
        return data

    plan = json.loads(read("plan.json"))
    check(sha(ROOT / "tdmodel/branching.py") == plan["implementation_sha256"]["branching.py"],
          "Collector implementation differs from archived run")
    rows = list(map(json.loads, read("records.jsonl").splitlines()))
    controls = defaultdict(dict)
    for row in rows:
        m, r = row["metadata"], row["recipe"]
        if (r["lr_multiplier"], r["wd_multiplier"]) != (1, 1):
            continue
        key = (m["poc_recipe_index"], m["poc_replicate"], m["poc_scale"])
        step = m["checkpoint_step"]
        check(step not in controls[key] and m["continuation_randomness"] == "original-restored"
              and m["continuation_seed"] is None and row["budget"]["planned"] == 1000
              and row["outcome"]["status"] == "completed" and row["metric"]["split"] == "validation"
              and row["metric"]["unit"] == "nats_per_byte"
              and [p["step"] for p in row["curve"]] == list(range(0, 1001, 50))
              and trajectory(row)[-1] == row["outcome"]["value"], f"Invalid control {key}")
        controls[key][step] = row
    check(len(rows) == 288 and len(controls) == 48, "Unexpected source grid")
    parents, timing = {}, defaultdict(list)
    for (i, rep, size), copies in sorted(controls.items()):
        check(set(copies) == {300, 600}, "Missing control")
        a, b = copies[300], copies[600]
        check(a["parent_run_id"] == b["parent_run_id"] and a["curve"] == b["curve"]
              and step50(a) == step50(b), "Unchanged controls disagree")
        parents[i, rep, size] = a
        cost, = json.loads(read(f"parents/{size}-recipe-{i:02d}-replicate-{rep}/parent_compute.json"))
        check(cost["parent_id"] == a["parent_run_id"], "Parent ID mismatch")
        timing[size].append(cost["training_eval_gpu_seconds"])
    check(len({p["parent_run_id"] for p in parents.values()}) == 48, "Repeated parent")
    contexts, labels, ids = [], [], []
    for i in range(12):
        for rep in range(2):
            s, l = parents[i, rep, "small"], parents[i, rep, "large"]
            c = context(l, s)
            check(s["metadata"]["seed"] == l["metadata"]["seed"] and s["recipe"] == l["recipe"]
                  and s["dataset"] == l["dataset"] and s["metric"] == l["metric"]
                  and (c.lr, c.wd) == (RATES[i // 3], DECAYS[i % 3])
                  and (s["model"]["parameter_count"], l["model"]["parameter_count"]) ==
                  (891648, 3356160), "Bad scale pair")
            contexts.append(c)
            labels.append(trajectory(l))
            ids.append({"recipe": i, "replicate": rep, "seed": l["metadata"]["seed"],
                        "small": s["parent_run_id"], "large": l["parent_run_id"]})
    return contexts, np.array(labels), ids, hashes, timing


def features(c, kind):
    x = math.log2(c.lr / .0006)
    recipe = [x, x*x, math.log10(c.wd / .1)]
    early = recipe + [c.loss50]
    small = [c.small50, *c.anchor]
    return {"recipe": recipe, "prefix": early, "telemetry": early + list(c.telemetry50),
            "small_only": recipe + small, "both": early + small}[kind]


def fit_ridge(x, y):
    center, scale, intercept = x.mean(axis=0), x.std(axis=0), y.mean(axis=0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    weights = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - intercept))
    return dict(center=center.tolist(), scale=scale.tolist(), intercept=intercept.tolist(),
                weights=weights.tolist())


def ridge_predict(model, x):
    z = (x - model["center"]) / model["scale"]
    return z @ model["weights"] + model["intercept"]


def rate_lookup(by_rate, lr):
    if lr in by_rate:
        return by_rate[lr]
    x = math.log2(lr)
    a, b = sorted(by_rate, key=lambda k: (abs(math.log2(k) - x), k))[:2]
    return by_rate[a] + (by_rate[b] - by_rate[a]) * ((x - math.log2(a)) / math.log2(b / a))


def swap_seed(rows):
    pairs = {(c.recipe, c.replicate): c for c in rows}
    swapped = []
    for c in rows:
        other = pairs[c.recipe, 1-c.replicate]
        swapped.append(replace(c, small50=other.small50, anchor=other.anchor))
    return swapped


def forecast(train, y, held):
    """The held-out contexts have no large-run labels beyond update 50."""
    check({c.recipe for c in train}.isdisjoint(c.recipe for c in held), "Recipe overlap")
    rates = np.array([c.lr for c in train])
    means = {lr: y[rates == lr].mean(axis=0) for lr in sorted(set(rates))}
    anchor = np.array([c.anchor for c in held])
    gap = y - np.array([c.anchor for c in train])
    preds = {"mean": np.tile(y.mean(axis=0), (len(held), 1)),
             "rate_lookup": np.array([rate_lookup(means, c.lr) for c in held]),
             "copy": anchor, "mean_gap": anchor + gap.mean(axis=0)}
    models = {"mean": y.mean(axis=0).tolist(), "mean_gap": gap.mean(axis=0).tolist(),
              "rate_means": {str(k): v.tolist() for k, v in means.items()}}
    for swap in (False, True):
        fit, test = (swap_seed(train), swap_seed(held)) if swap else (train, held)
        for kind in (["both"] if swap else ["recipe", "prefix", "telemetry", "small_only", "both"]):
            x = np.array([features(c, kind) for c in fit])
            q = np.array([features(c, kind) for c in test])
            name = "direct" if kind == "both" else kind
            suffix = "_other_seed" if swap else ""
            models[name+suffix] = fit_ridge(x, y)
            preds[name+suffix] = ridge_predict(models[name+suffix], q)
            if kind == "both":
                model = fit_ridge(x, y - np.array([c.anchor for c in fit]))
                models["difference"+suffix] = model
                preds["difference"+suffix] = ridge_predict(model, q) + np.array([c.anchor for c in test])
    check(all(a.shape == (len(held), len(QUERIES)) and np.isfinite(a).all()
              for a in preds.values()), "Invalid prediction")
    return models, preds


def folds(rows, field):
    values = [getattr(c, field) for c in rows]
    for key in sorted(set(values)):
        yield key, [i for i, v in enumerate(values) if v != key], [i for i, v in enumerate(values) if v == key]


def replay(rows, labels, field, output, deadline):
    predictions = {}
    assignments = []
    for k, fit, test in folds(rows, field):
        check(time.monotonic() < deadline, "Pilot time cap exceeded")
        models, p = forecast([rows[i] for i in fit], labels[fit], [rows[i] for i in test])
        receipt = {"held_value": k, "training_indices": fit, "prediction_indices": test}
        assignments.append(receipt)
        save(output / f"{field}-{k}.json", {**receipt, "models": models})
        for name, values in p.items():
            result = predictions.setdefault(name, np.full_like(labels, np.nan))
            check(np.isnan(result[test]).all(), "Second prediction for a held row")
            result[test] = values
    check(all(np.isfinite(p).all() for p in predictions.values()), "Incomplete folds")
    save(output / f"{field}-predictions.json", {k: p.tolist() for k, p in predictions.items()})
    return predictions, assignments


def scores(predictions, y):
    report = {}
    for method, pred in predictions.items():
        err = np.abs(pred - y)
        end = err[:, -1]
        # The pinned grid has exactly two replicates per recipe and three recipes per rate.
        report[method] = dict(
            endpoint_mae=float(end.mean()), endpoint_rmse=float(np.sqrt(np.mean(end**2))),
            endpoint_p90=float(np.quantile(end, .9)), worst=float(end.max()),
            query_mae=err.mean(axis=0).tolist(), five_point_mae=float(err.mean()),
            recipe_mae=end.reshape(12, 2).mean(axis=1).tolist(),
            rate_mae=end.reshape(4, 6).mean(axis=1).tolist(),
            hits={str(e): int((end <= e).sum()) for e in (.005, .01, .02, .05)},
            all_query_hits={str(e): int((err.max(axis=1) <= e).sum()) for e in (.005, .01, .02, .05)})
    return report


def run(output):
    start, cpu = time.monotonic(), time.process_time()
    started_utc = datetime.now(timezone.utc).isoformat()
    rows, labels, ids, hashes, timing = load()
    manifest = dict(
        status="exposed retrospective pilot", started_utc=started_utc,
        source_hashes=hashes, snapshot_index_sha256=sha(INDEX), code_sha256=sha(Path(__file__)),
        design_sha256=sha(DESIGN), hardware=platform.machine(), system=platform.system(),
        python=platform.python_version(), numpy=np.__version__, gpu_seconds=0, cap_seconds=CAP_SECONDS,
        queries=QUERIES, cutoff=50, unit="validation nats per byte", pairs=ids, ridge_alpha=1,
        controls=96, duplicate_controls=48, changed_action_rows_excluded=192, target_runs=24,
        recipe_combinations=12, historical_parent_train_eval_seconds=timing)
    save(output / "manifest.json", manifest)
    save(output / "contexts.json", [asdict(c) for c in rows])
    panels, splits = {}, {}
    for field in ("recipe", "lr"):
        panels[field], splits[field] = replay(rows, labels, field, output, start + CAP_SECONDS)
    save(output / "truth.json", labels.tolist())
    report = {field: scores(p, labels) for field, p in panels.items()}
    report["status"] = "completed"
    report["repeat_absolute_endpoint_gaps"] = np.abs(labels[::2, -1] - labels[1::2, -1]).tolist()
    report["historical_parent_train_eval_seconds"] = {k: sum(v) for k, v in timing.items()}
    report["manifest_sha256"] = sha(output / "manifest.json")
    report["folds"] = {k: len(v) for k, v in splits.items()}
    report["cpu_seconds"] = time.process_time() - cpu
    report["wall_seconds"] = time.monotonic() - start
    save(output / "summary.json", report)
    save(output / "sha256.json", {p.name: sha(p) for p in sorted(output.iterdir())})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    dest = parser.parse_args().output
    dest.mkdir(parents=True, exist_ok=False)
    try:
        result = run(dest)
    except Exception as error:
        save(dest / "failure.json", {"type": type(error).__name__, "reason": str(error)})
        raise
    for method, score in result["recipe"].items():
        print(method, "held recipe MAE", round(score["endpoint_mae"], 6),
              "held rate MAE", round(result["lr"][method]["endpoint_mae"], 6))
