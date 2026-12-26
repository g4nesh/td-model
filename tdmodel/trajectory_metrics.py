"""Validate and summarize complete cross-fitted trajectory predictions; never fit.

Completeness is verified here. Prediction files do not carry training-fold
receipts, so this evaluator cannot certify cross-fitting or feature provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np


METHODS = ("lookup", "time", "lr_clock", "progress", "progress_loss",
           "progress_update", "progress_full", "progress_swap")
PLAN_KEYS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed"}
QUERIES = [round(.10 + .05 * i, 2) for i in range(19)]
COMPARISONS = (("time", "lookup"), ("lr_clock", "time"),
               ("progress", "time"), ("progress", "lr_clock"), ("progress", "lookup"),
               ("progress_loss", "progress"), ("progress_update", "progress"),
               ("progress_full", "progress"), ("progress_full", "progress_loss"),
               ("progress_full", "progress_update"), ("progress_full", "progress_swap"),
               ("progress_swap", "progress"))
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 20261226


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _check(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _loads(text):
    def bad(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=_object, parse_constant=bad)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, length, name):
    _check(isinstance(value, list) and len(value) == length and all(_number(v) for v in value),
           f"{name} must contain {length} finite numbers")


def _plan(path):
    rows = _loads(Path(path).read_text())
    _check(isinstance(rows, list) and rows, "Plan must be a nonempty list")
    ids, cells, recipe_configs, recipes_for_config = set(), set(), {}, {}
    for row in rows:
        _check(isinstance(row, dict) and set(row) == PLAN_KEYS, "Unexpected plan fields")
        rid, recipe = row["run_id"], row["recipe"]
        _check(isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", rid),
               "run_id must be a safe nonempty filename component")
        _check(rid not in ids, f"Duplicate run_id: {rid}")
        ids.add(rid)
        _check(isinstance(recipe, str) and recipe.strip(), "recipe must be a nonempty string")
        _check(_number(row["lr"]) and row["lr"] > 0 and _number(row["wd"]) and row["wd"] >= 0,
               "Invalid learning rate or weight decay")
        _check(type(row["steps"]) is int and row["steps"] in (200, 400), "steps must be 200 or 400")
        _check(row["schedule"] in ("cosine", "flat"), "Unknown schedule")
        _check(type(row["seed"]) is int, "seed must be an integer")
        config = (row["lr"], row["wd"])
        _check(recipe_configs.setdefault(recipe, config) == config, "Recipe maps to different LR/WD")
        _check(recipes_for_config.setdefault(config, recipe) == recipe, "LR/WD has multiple recipe names")
        cell = (recipe, row["steps"], row["schedule"], row["seed"])
        _check(cell not in cells, "Repeated recipe/budget/schedule/seed cell")
        cells.add(cell)
    for recipe in recipe_configs:
        expected = set()
        for steps in (200, 400):
            seeds = {r["seed"] for r in rows if r["recipe"] == recipe and r["steps"] == steps}
            _check(len(seeds) == 2, "Each recipe/budget requires exactly two seeds")
            expected.update((recipe, steps, schedule, seed)
                            for schedule, seed in itertools.product(("cosine", "flat"), seeds))
        _check({cell for cell in cells if cell[0] == recipe} == expected,
               "Each recipe requires both budgets and matching two-seed sets across schedules within each budget")
    return sorted(rows, key=lambda row: row["run_id"])


def _accuracy(prediction, truth):
    delta = prediction - truth
    error = np.abs(delta)
    hits = {}
    for tolerance in (.01, .02, .05):
        # Exact relative perplexity: |exp(predicted NLL - true NLL) - 1| <= t.
        # Log bounds avoid overflow and preserve the asymmetric tolerance.
        accepted = (delta >= math.log1p(-tolerance)) & (delta <= math.log1p(tolerance))
        endpoint, entire = accepted[:, -1], accepted.all(axis=1)
        hits[str(tolerance)] = {
            "endpoint_count": int(endpoint.sum()), "endpoint_fraction": float(endpoint.mean()),
            "all_queries_count": int(entire.sum()), "all_queries_fraction": float(entire.mean()),
            "per_query_fraction": accepted.mean(axis=0).tolist()}
    return {"runs": len(truth), "trajectory_mae": float(error.mean()),
            "endpoint_mae": float(error[:, -1].mean()),
            "per_query_mae": error.mean(axis=0).tolist(), "relative_perplexity_hits": hits}


def _distribution(values):
    a = np.asarray(values).reshape(-1)
    return {"count": int(a.size), "mean": float(a.mean()), "std_population": float(a.std()),
            "min": float(a.min()), "p10": float(np.quantile(a, .1)),
            "median": float(np.median(a)), "p90": float(np.quantile(a, .9)), "max": float(a.max())}


def _sign(prediction, truth):
    nonzero = truth != 0
    return {"count": int(truth.size), "true_zero_count": int((~nonzero).sum()),
            "predicted_zero_count": int((prediction == 0).sum()),
            "accuracy_including_exact_ties": float((np.sign(prediction) == np.sign(truth)).mean()),
            "nonzero_truth_count": int(nonzero.sum()),
            "accuracy_nonzero_truth": float((np.sign(prediction[nonzero]) == np.sign(truth[nonzero])).mean())
            if nonzero.any() else None}


def _paired(predicted_gap, true_gap):
    error, baseline = abs(predicted_gap - true_gap), abs(true_gap)
    return {"pairs": len(true_gap), "trajectory_mae": float(error.mean()),
            "endpoint_mae": float(error[:, -1].mean()),
            "per_query_mae": error.mean(axis=0).tolist(),
            "zero_predictor_trajectory_mae": float(baseline.mean()),
            "zero_predictor_endpoint_mae": float(baseline[:, -1].mean()),
            "trajectory_improvement_over_zero": float(baseline.mean() - error.mean()),
            "endpoint_improvement_over_zero": float(baseline[:, -1].mean() - error[:, -1].mean()),
            "trajectory_sign": _sign(predicted_gap, true_gap),
            "endpoint_sign": _sign(predicted_gap[:, -1], true_gap[:, -1])}


def _comparison(reference, candidate, groups, recipes, samples):
    deltas = np.array([np.mean(reference[groups == r] - candidate[groups == r]) for r in recipes])
    interval = np.quantile(deltas[samples].mean(axis=1), [.025, .975]).tolist() if len(recipes) > 1 else None
    return {"mean_improvement": float(deltas.mean()),
            "recipe_improvements": dict(zip(recipes, deltas.tolist(), strict=True)),
            "recipe_wins": int((deltas > 0).sum()), "recipe_ties": int((deltas == 0).sum()),
            "recipe_losses": int((deltas < 0).sum()), "recipe_count": len(recipes),
            "descriptive_95_percentile_interval": interval}


def evaluate(plan_path, input_dir, predictions_path):
    """Return a validated metrics dictionary; no training or file mutation."""
    plan = _plan(plan_path)
    truth, input_hashes = [], {}
    for expected in plan:
        path = Path(input_dir) / (expected["run_id"] + ".json")
        row = _loads(path.read_text())
        _check(isinstance(row, dict) and set(row) == PLAN_KEYS | {"prefix", "future", "state"},
               f"Unexpected input fields: {path.name}")
        _check(all(type(row[k]) is type(expected[k]) and row[k] == expected[k] for k in PLAN_KEYS),
               f"Input does not match plan: {path.name}")
        _vector(row["prefix"], 4, "prefix")
        _vector(row["future"], 19, "future")
        _check(all(v >= 0 for v in row["prefix"] + row["future"]), "Observed NLL must be nonnegative")
        _check(isinstance(row["state"], dict) and row["state"] and
               all(isinstance(k, str) and k and _number(v) for k, v in row["state"].items()),
               "state must be a nonempty mapping of finite numeric summaries")
        truth.append(row["future"])
        input_hashes[expected["run_id"]] = _sha(path)
    ids = [r["run_id"] for r in plan]
    supplied = {}
    for line in Path(predictions_path).read_text().splitlines():
        if not line.strip():
            continue
        row = _loads(line)
        _check(isinstance(row, dict) and set(row) == {"run_id", "method", "prediction"}, "Unexpected prediction fields")
        _check(isinstance(row["run_id"], str) and row["run_id"] in ids and row["method"] in METHODS,
               "Unknown prediction run or method")
        key = (row["run_id"], row["method"])
        _check(key not in supplied, "Duplicate run/method prediction")
        _vector(row["prediction"], 19, "prediction")
        supplied[key] = row["prediction"]
    _check(len(supplied) == len(ids) * len(METHODS), "Incomplete run/method prediction coverage")
    y = np.array(truth, dtype=float)
    predictions = {name: np.array([supplied[rid, name] for rid in ids], dtype=float) for name in METHODS}
    recipes = sorted({row["recipe"] for row in plan})
    groups = np.array([row["recipe"] for row in plan])
    pairs, pair_groups, pair_metadata = [], [], []
    for recipe, steps, schedule in itertools.product(recipes, (200, 400), ("cosine", "flat")):
        indices = sorted((i for i, r in enumerate(plan) if (r["recipe"], r["steps"], r["schedule"]) ==
                          (recipe, steps, schedule)), key=lambda i: plan[i]["seed"])
        pairs.append(indices)
        pair_groups.append(recipe)
        pair_metadata.append({"recipe": recipe, "steps": steps, "schedule": schedule,
                              "lower_seed_run_id": ids[indices[0]], "higher_seed_run_id": ids[indices[1]]})
    pairs, pair_groups = np.array(pairs), np.array(pair_groups)
    true_gap = y[pairs[:, 1]] - y[pairs[:, 0]]
    report = {"schema_version": 1, "provenance": {
        "plan_sha256": _sha(plan_path), "predictions_sha256": _sha(predictions_path),
        "input_sha256_by_run": input_hashes, "evaluator_sha256": _sha(__file__), "crossfit_verified": False},
        "cohort": {"runs": len(ids), "recipes": len(recipes), "seed_pairs": len(pairs),
                   "run_order": ids, "query_fractions": QUERIES, "prefix_fractions": [0, .01, .025, .05],
                   "unit": "validation nats per byte", "weighting": "equal recipes; equal cells/runs/queries within recipe",
                   "seed_delta_orientation": "higher numeric seed minus lower numeric seed", "seed_pairs_metadata": pair_metadata},
        "interpretation": "Descriptive fixed-grid evaluation conditional on supplied fitted predictions; no cross-fit, calibration or population-independence certification. Multiple comparisons are exploratory.",
        "bootstrap": {"unit": "recipe", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                      "interval": "paired percentile 95%; null when fewer than two recipes"},
        "methods": {}, "comparisons": {},
        "seed_gap_distribution": {"trajectory_signed": _distribution(true_gap),
                                  "trajectory_absolute": _distribution(abs(true_gap)),
                                  "endpoint_signed": _distribution(true_gap[:, -1]),
                                  "endpoint_absolute": _distribution(abs(true_gap[:, -1])),
                                  "true_gaps": true_gap.tolist()}}
    errors, gaps = {}, {}
    for name, p in predictions.items():
        gap = p[pairs[:, 1]] - p[pairs[:, 0]]
        entry = _accuracy(p, y)
        entry["paired_seed_delta"] = _paired(gap, true_gap)
        entry["by_budget"] = {str(v): _accuracy(p[idx], y[idx]) for v in (200, 400)
                              for idx in [[i for i, r in enumerate(plan) if r["steps"] == v]]}
        entry["by_schedule"] = {v: _accuracy(p[idx], y[idx]) for v in ("cosine", "flat")
                                for idx in [[i for i, r in enumerate(plan) if r["schedule"] == v]]}
        entry["by_budget_schedule"] = {f"{b}/{v}": _accuracy(p[idx], y[idx]) for b, v in itertools.product((200, 400), ("cosine", "flat"))
                                       for idx in [[i for i, r in enumerate(plan) if r["steps"] == b and r["schedule"] == v]]}
        report["methods"][name] = entry
        errors[name], gaps[name] = abs(p-y), abs(gap-true_gap)
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(recipes), (BOOTSTRAP_DRAWS, len(recipes)))
    for candidate, reference in COMPARISONS:
        report["comparisons"][f"{candidate}_vs_{reference}"] = {
            "candidate": candidate, "reference": reference,
            "trajectory": _comparison(errors[reference].mean(axis=1), errors[candidate].mean(axis=1), groups, recipes, samples),
            "endpoint": _comparison(errors[reference][:, -1], errors[candidate][:, -1], groups, recipes, samples),
            "seed_delta_trajectory": _comparison(gaps[reference].mean(axis=1), gaps[candidate].mean(axis=1), pair_groups, recipes, samples),
            "seed_delta_endpoint": _comparison(gaps[reference][:, -1], gaps[candidate][:, -1], pair_groups, recipes, samples)}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _check(not args.output.exists(), "Output already exists; select a new file")
        report = evaluate(args.plan, args.input, args.predictions)
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(text)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Metrics rejected: {exc}\n")
    print(f"Saved metrics for {report['cohort']['runs']} runs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
