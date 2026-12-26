"""Complete-grid descriptive horizon metrics; no training or case dropping."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


FIELDS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed", "cohort"}
BASELINES = ("lookup", "time_interp", "anchor")
FRACTIONS = [round(.1 + .05*i, 2) for i in range(19)]
WINDOWS = {"trajectory": slice(None), "first_point": slice(0, 1),
           "from_25pct": slice(3, None), "last_half": slice(8, None), "endpoint": slice(-1, None)}
DRAWS, SEED = 4000, 20261226


def check(ok, message):
    if not ok:
        raise ValueError(message)


def _object(pairs):
    result = {}
    for k, v in pairs:
        check(k not in result, f"Duplicate JSON key: {k}")
        result[k] = v
    return result


def loads(text):
    def bad(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=_object, parse_constant=bad)


def read(path):
    return loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def vector(value, name):
    check(isinstance(value, list) and len(value) == 19 and all(number(v) for v in value),
          f"{name} requires 19 finite numbers")
    return np.array(value, dtype=float)


def validate_plan(plan):
    check(isinstance(plan, list) and plan, "Plan must be a nonempty list")
    ids, recipes, configs, groups = set(), {}, {}, {}
    for r in plan:
        check(isinstance(r, dict) and set(r) == FIELDS, "Unexpected plan fields")
        check(isinstance(r["run_id"], str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", r["run_id"])
              and r["run_id"] not in ids, "Run IDs must be unique safe filenames")
        ids.add(r["run_id"])
        check(all(isinstance(r[k], str) and r[k].strip() for k in ("recipe", "cohort", "schedule")),
              "Recipe, cohort and schedule must be nonempty strings")
        check(number(r["lr"]) and r["lr"] > 0 and number(r["wd"]) and r["wd"] >= 0,
              "Invalid LR/WD")
        check(type(r["steps"]) is int and r["steps"] > 0 and type(r["seed"]) is int and r["seed"] >= 0,
              "Invalid training budget or seed")
        pair = r["lr"], r["wd"]
        check(recipes.setdefault(r["recipe"], pair) == pair and configs.setdefault(pair, r["recipe"]) == r["recipe"],
              "Recipe must identify exactly one distinct LR/WD combination")
        groups.setdefault((r["recipe"], r["cohort"]), []).append(r)
    check(len(recipes) == 10, "Expected exactly ten recipe combinations")
    cohorts = sorted({r["cohort"] for r in plan})
    check(set(groups) == {(r, c) for r in recipes for c in cohorts}, "Recipes must have identical cohort cells")
    cell_settings = {}
    for (recipe, cohort), rows in groups.items():
        check(len(rows) == 2 and len({r["seed"] for r in rows}) == 2, "Each recipe/cohort requires two distinct seeds")
        settings = {(r["steps"], r["schedule"]) for r in rows}
        check(len(settings) == 1, "Seed pair changes budget or schedule")
        setting = next(iter(settings))
        check(cell_settings.setdefault(cohort, setting) == setting, "Cohort settings differ between recipes")
    return sorted(plan, key=lambda r: r["run_id"])


def score(prediction, truth):
    delta = prediction - truth
    check(np.isfinite(delta).all(), "Nonfinite prediction error")
    absolute = abs(delta)
    result = {name+"_mae": float(absolute[:, ix].mean()) for name, ix in WINDOWS.items()}
    result.update(runs=len(truth), per_query_mae=absolute.mean(axis=0).tolist(),
                  per_query_bias=delta.mean(axis=0).tolist(), signed_bias=float(delta.mean()),
                  endpoint_signed_bias=float(delta[:, -1].mean()), relative_perplexity_hits={})
    for tolerance in (.01, .02, .05):
        hits = (delta >= math.log1p(-tolerance)) & (delta <= math.log1p(tolerance))
        result["relative_perplexity_hits"][str(tolerance)] = {
            "endpoint_count": int(hits[:, -1].sum()), "endpoint_fraction": float(hits[:, -1].mean()),
            "all_count": int(hits.all(axis=1).sum()), "all_fraction": float(hits.all(axis=1).mean())}
    return result


def gap_score(prediction, truth):
    err, zero = abs(prediction-truth), abs(truth)
    out = {name+"_mae": float(err[:, ix].mean()) for name, ix in WINDOWS.items()}
    out.update(pairs=len(truth), per_query_mae=err.mean(axis=0).tolist(),
               zero_trajectory_mae=float(zero.mean()), zero_endpoint_mae=float(zero[:, -1].mean()),
               trajectory_improvement_over_zero=float(zero.mean()-err.mean()),
               endpoint_improvement_over_zero=float(zero[:, -1].mean()-err[:, -1].mean()))
    for name, p, y in (("trajectory", prediction, truth), ("endpoint", prediction[:, -1], truth[:, -1])):
        nonzero = y != 0
        out[name+"_sign"] = {"nonzero_truth_count": int(nonzero.sum()), "true_zero_count": int((~nonzero).sum()),
                             "accuracy_nonzero_truth": float((np.sign(p[nonzero]) == np.sign(y[nonzero])).mean())
                             if nonzero.any() else None,
                             "accuracy_including_exact_ties": float((np.sign(p) == np.sign(y)).mean())}
    return out


def distribution(gap):
    endpoint = gap[:, -1]
    return {"pairs": len(gap), "per_query_mean_absolute_gap": abs(gap).mean(axis=0).tolist(),
            "endpoint_mean_signed_gap": float(endpoint.mean()),
            "endpoint_absolute_mean": float(abs(endpoint).mean()),
            "endpoint_absolute_median": float(np.median(abs(endpoint))),
            "endpoint_absolute_p90": float(np.quantile(abs(endpoint), .9)),
            "endpoint_absolute_max": float(abs(endpoint).max())}


def compare(reference_error, candidate_error, groups, recipes, samples):
    # Average all paired runs/cells within recipe before resampling recipe blocks.
    delta = np.array([(reference_error[groups == r]-candidate_error[groups == r]).mean(axis=0) for r in recipes])
    out = {"per_query_improvement": delta.mean(axis=0).tolist()}
    for name, ix in WINDOWS.items():
        values = delta[:, ix].mean(axis=1)
        entry = {"improvement": float(values.mean()), "recipe_wins": int((values > 0).sum()),
                 "recipe_ties": int((values == 0).sum()), "recipe_losses": int((values < 0).sum()),
                 "descriptive_95_interval": np.quantile(values[samples].mean(axis=1), [.025, .975]).tolist()}
        if name in ("trajectory", "endpoint"):
            entry["per_recipe_improvement"] = values.tolist()
        out[name] = entry
    return out


def evaluate(root):
    root = Path(root)
    plan_path, manifest_path = root/"plan.json", root/"forecasts/manifest.json"
    prediction_path = root/"forecasts/predictions.jsonl"
    plan, manifest = validate_plan(read(plan_path)), read(manifest_path)
    check(isinstance(manifest, dict), "Invalid forecast manifest")
    methods = manifest.get("methods")
    check(isinstance(methods, list) and methods and all(isinstance(m, str) and m.strip() for m in methods)
          and len(methods) == len(set(methods)), "Manifest methods must be unique nonempty strings")
    check(set(BASELINES) <= set(methods), "Required lookup/time_interp/anchor baselines are missing")
    ids = [r["run_id"] for r in plan]
    truths, hashes = [], {}
    for binding in plan:
        path = root/"outcomes"/(binding["run_id"]+".json")
        outcome = read(path)
        check(isinstance(outcome, dict) and FIELDS | {"status", "future"} <= set(outcome), "Incomplete outcome fields")
        check(all(type(outcome[k]) is type(binding[k]) and outcome[k] == binding[k] for k in FIELDS),
              "Outcome/plan mismatch")
        check(outcome["status"] == "completed", "Noncompleted outcomes cannot be dropped")
        y = vector(outcome["future"], "future")
        check((y >= 0).all(), "Observed validation NLL must be nonnegative")
        truths.append(y)
        hashes[binding["run_id"]] = sha(path)
    supplied = {}
    for line in prediction_path.read_text().splitlines():
        if not line.strip():
            continue
        row = loads(line)
        check(isinstance(row, dict) and set(row) == {"run_id", "method", "prediction"}, "Invalid prediction fields")
        check(isinstance(row["run_id"], str) and row["run_id"] in ids and isinstance(row["method"], str)
              and row["method"] in methods, "Unknown run or method")
        key = row["run_id"], row["method"]
        check(key not in supplied, "Duplicate run/method prediction")
        supplied[key] = vector(row["prediction"], "prediction")
    check(len(supplied) == len(ids)*len(methods), "Incomplete run/method coverage; no dropping is permitted")
    truth = np.array(truths)
    predictions = {m: np.array([supplied[rid, m] for rid in ids]) for m in methods}
    recipes, cohorts = sorted({r["recipe"] for r in plan}), sorted({r["cohort"] for r in plan})
    groups, cohort_labels = np.array([r["recipe"] for r in plan]), np.array([r["cohort"] for r in plan])
    scopes = {"overall": np.arange(len(plan)), **{c: np.flatnonzero(cohort_labels == c) for c in cohorts}}
    pairs, pair_cohorts = [], []
    for recipe in recipes:
        for cohort in cohorts:
            indices = sorted((i for i, r in enumerate(plan) if r["recipe"] == recipe and r["cohort"] == cohort),
                             key=lambda i: plan[i]["seed"])
            pairs.append(indices)
            pair_cohorts.append(cohort)
    pairs, pair_cohorts = np.array(pairs), np.array(pair_cohorts)
    true_gap = truth[pairs[:, 1]]-truth[pairs[:, 0]]
    report = {"schema_version": 1,
              "provenance": {"plan_sha256": sha(plan_path), "forecast_manifest_sha256": sha(manifest_path),
                             "predictions_sha256": sha(prediction_path), "outcome_sha256_by_run": hashes,
                             "evaluator_sha256": sha(__file__), "crossfit_verified": False},
              "population": {"runs": len(plan), "recipes": recipes, "cohorts": cohorts,
                             "query_fractions": FRACTIONS, "methods": methods, "seed_pairs": len(pairs),
                             "weighting": "equal recipes, equal cohort/seed cells, equal included query points",
                             "windows": {"from_25pct": "25%-100% inclusive", "last_half": "50%-100% inclusive"},
                             "seed_gap_orientation": "higher numeric seed minus lower numeric seed within recipe/cohort",
                             "loss_semantics": "validation natural-log loss; perplexity ratio is exp(prediction-truth)"},
              "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "recipe", "improvement": "reference MAE minus candidate MAE"},
              "interpretation": "Descriptive fixed-grid results conditional on supplied predictions; overlapping fitting folds, multiple comparisons and unverified crossfit provenance preclude confirmatory claims. Seed gaps are not an irreducible noise floor.",
              "methods": {}, "comparisons": {},
              "seed_gap_distribution": {"overall": distribution(true_gap),
                                        "by_cohort": {c: distribution(true_gap[pair_cohorts == c]) for c in cohorts}}}
    samples = np.random.default_rng(SEED).integers(0, len(recipes), (DRAWS, len(recipes)))
    for method, prediction in predictions.items():
        predicted_gap = prediction[pairs[:, 1]]-prediction[pairs[:, 0]]
        report["methods"][method] = {"overall": score(prediction, truth),
            "by_cohort": {c: score(prediction[ix], truth[ix]) for c in cohorts for ix in [scopes[c]]},
            "seed_gaps": {"overall": gap_score(predicted_gap, true_gap),
                          "by_cohort": {c: gap_score(predicted_gap[pair_cohorts == c], true_gap[pair_cohorts == c]) for c in cohorts}}}
    for candidate in methods:
        for baseline in BASELINES:
            if candidate == baseline:
                continue
            reference_error, candidate_error = abs(predictions[baseline]-truth), abs(predictions[candidate]-truth)
            report["comparisons"][f"{candidate}_vs_{baseline}"] = {
                "candidate": candidate, "reference": baseline,
                "overall": compare(reference_error, candidate_error, groups, recipes, samples),
                "by_cohort": {c: compare(reference_error[ix], candidate_error[ix], groups[ix], recipes, samples)
                              for c in cohorts for ix in [scopes[c]]}}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    output = args.root/"metrics.json"
    try:
        check(not output.exists(), "metrics.json already exists; existing results cannot be overwritten")
        with np.errstate(over="raise", invalid="raise"):
            result = evaluate(args.root)
        text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
        with output.open("x") as stream:
            stream.write(text)
    except (OSError, ValueError, KeyError, TypeError, FloatingPointError) as exc:
        parser.exit(1, f"Metrics rejected: {exc}\n")
    print(json.dumps({"output": str(output), "runs": result["population"]["runs"], "methods": len(result["methods"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
