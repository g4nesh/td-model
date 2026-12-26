"""Read-only independent audit of both saved Marin extrapolation panels.

Prints JSON to stdout. Does not refit predictive models or modify artifacts.
Only trusted local model artifacts whose recorded hashes pass are deserialized.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from threadpoolctl import threadpool_limits

from tdmodel.forecasting_data import load_cohorts, materialize

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("log_linear", "prefix_drop", "smaller_normalized_drop", "size_token_scaling")
CONTROLS = ("extratrees_config", "extratrees_prefix", "progress_config", "progress_prefix")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def inventory(folder):
    entries = read(folder / "artifact-manifest.json")["files"]
    paths = [entry["path"] for entry in entries]
    require(len(paths) == len(set(paths)), "Duplicate artifact inventory entry")
    expected = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()
                and p != folder / "artifact-manifest.json"}
    require(set(paths) == expected, f"Artifact inventory mismatch: {folder}")
    for entry in entries:
        path = folder / entry["path"]
        require(path.resolve().is_relative_to(folder.resolve()), "Artifact path escapes folder")
        require(path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"], f"Artifact hash mismatch: {path}")
    return len(entries)


def compare(actual, expected, location="root"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"Fields differ at {location}")
        for key in expected:
            compare(actual[key], expected[key], f"{location}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Length differs at {location}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{location}[{i}]")
    elif type(expected) is float:
        require(math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10), f"Numeric mismatch at {location}")
    else:
        require(actual == expected, f"Value differs at {location}")


def features(case, query, method):
    """Independent reconstruction of the documented visible feature contract."""
    c = dict(case.config_features)
    q = query / case.horizon
    row = {"log_horizon": math.log(case.horizon),
           "log_lr": math.log(max(float(c.get("recipe.learning_rate", 0)), 1e-12)),
           "weight_decay": float(c.get("recipe.weight_decay", 0)),
           "log_batch": math.log(max(float(c.get("recipe.batch_size", 1)), 1)),
           "warmup_fraction": float(c.get("recipe.warmup", 0)) / case.horizon,
           "optimizer": str(c.get("recipe.optimizer", "unknown")),
           "schedule": str(c.get("recipe.lr_schedule", "unknown"))}
    if method != "size_token_scaling":
        row.update(log_size=math.log(c["model.parameter_count"]),
                   log_query_tokens=math.log(c["recipe.training_tokens_billions"] * q),
                   log_total_tokens=math.log(c["recipe.training_tokens_billions"]),
                   prefix_last=case.prefix[-1][1], prefix_first=case.prefix[0][1],
                   prefix_drop=case.prefix[0][1] - case.prefix[-1][1],
                   prefix_last_fraction=case.prefix[-1][0] / case.horizon)
    if method != "smaller_normalized_drop":
        row.update(query_fraction=q, query_fraction_squared=q * q)
        row[f"optimizer_progress_{row['optimizer']}"] = q
        row[f"schedule_progress_{row['schedule']}"] = q
    return row


def manual_prediction(model, parameters, target):
    method = parameters["method"]
    def transform(rows):
        x = (model.vectorizer.transform(rows) - parameters["mean"]) / parameters["scale"]
        x[:, parameters["constant_columns"]] = 0
        return x
    if method == "smaller_normalized_drop":
        config = dict(target.config_features)
        sizes = np.asarray([dict(c.config_features)["model.parameter_count"] for c in model.train])
        eligible_sizes = sizes[sizes <= config["model.parameter_count"]]
        require(len(eligible_sizes) > 0, "No valid smaller/equal donor")
        candidates = np.flatnonzero(sizes == eligible_sizes.max()).tolist()
        matched = [i for i in candidates if all(dict(model.train[i].config_features).get(k) == config.get(k)
                                               for k in ("recipe.optimizer", "recipe.lr_schedule"))]
        candidates = matched or candidates
        x = transform([features(target, target.horizon, method)])[0]
        distances = [(float(np.linalg.norm(model.neighbor_features[i] - x)), i) for i in candidates]
        chosen = sorted(distances, key=lambda pair: (pair[0], model.train[pair[1]].run_id))[:5]
        weights = np.asarray([1 / max(d, .1) for d, _ in chosen]); weights /= weights.sum()
        normalized = []
        for _, i in chosen:
            donor = model.train[i]
            positions = [donor.prefix[-1][0] / donor.horizon] + [t / donor.horizon for t in donor.query_steps]
            drops = [0.] + [(donor.prefix[-1][1] - y) / max(donor.prefix[-1][1], 1e-6) for y in donor.truth]
            normalized.append(np.interp(np.asarray(target.query_steps) / target.horizon, positions, drops))
        result = target.prefix[-1][1] * (1 - weights @ np.asarray(normalized))
    else:
        x = transform([features(target, t, method) for t in target.query_steps])
        coef = np.asarray(parameters["coefficients"])
        if method == "size_token_scaling":
            c = dict(target.config_features)
            size = c["model.parameter_count"] / parameters["size_reference"]
            tokens = c["recipe.training_tokens_billions"] * np.asarray(target.query_steps) / target.horizon / parameters["token_reference"]
            result = coef[0] + coef[1] * size ** (-coef[3]) + coef[2] * tokens ** (-coef[4]) + x @ coef[5:]
        else:
            result = x @ coef + parameters["intercept"]
            if method == "prefix_drop":
                result = target.prefix[-1][1] - result
    return np.maximum(result, 0)


def metrics(cases, predictions):
    errors = np.asarray([np.asarray(predictions[c.run_id]) - np.asarray(c.truth) for c in cases])
    require(errors.shape == (len(cases), 5) and np.isfinite(errors).all(), "Invalid prediction matrix")
    groups = defaultdict(list)
    for i, c in enumerate(cases):
        groups[c.group_id].append(i)
    mean = lambda values: float(np.mean([np.mean(values[idx]) for idx in groups.values()]))
    result = {"runs": len(cases), "groups": len(groups), "endpoint_mae": mean(abs(errors[:, -1])),
              "five_query_mae": mean(abs(errors).mean(1)), "per_query_mae": [mean(abs(errors[:, i])) for i in range(5)],
              "relative_perplexity_hits": {}}
    # Direct perplexity ratio calculation independently checks the scorer's log bounds.
    ratio_error = abs(np.expm1(np.clip(errors, -700, 700)))
    for tolerance in (.01, .05):
        hits = ratio_error <= tolerance
        result["relative_perplexity_hits"][str(tolerance)] = {"endpoint_count": int(hits[:, -1].sum()),
            "all_five_count": int(hits.all(1).sum()), "endpoint_cluster_rate": mean(hits[:, -1]),
            "all_five_cluster_rate": mean(hits.all(1))}
    return result


def verify_panel(folder, records, corpus_hash):
    artifact_count = inventory(folder)
    provenance, saved, params = (read(folder / name) for name in ("provenance.json", "results.json", "parameters.json"))
    require(sha(ROOT / "scripts/marin_extrapolation.py") == provenance["script_sha256"], "Generator source drift")
    archived = Path(provenance["archived_run"])
    if not archived.exists():
        archived = ROOT / "runs" / archived.name
    manifest = read(archived / "manifest.json")
    require(corpus_hash == provenance["records_sha256"] == manifest["records_sha256"], "Corpus hash mismatch")
    for path in ("tdmodel/forecasting_data.py", "tdmodel/schema.py"):
        require(sha(ROOT / path) == manifest["code_sha256"][path], "Adapter source drift")
    binding = manifest["cohorts"]["ncpl-marin"]
    assignment = binding["run_assignments"]
    require(assignment == provenance["run_assignments"], "Split differs from archive")
    cases = {part: [] for part in ("train", "development", "test")}
    for record in records:
        if record["run_id"] not in assignment:
            continue
        part = assignment[record["run_id"]]
        require(binding["group_assignments"][record["group_id"]] == part, "Group split leakage")
        c = materialize(record, .05, manifest["configuration"]["query_fractions"], partition=part)
        require(c is not None and len(c.query_steps) == 5 and c.query_steps[-1] == c.horizon
                and len(c.prefix) >= 2 and c.prefix[-1][0] <= c.cutoff <= .05 * c.horizon, "Wrong prefix/query contract")
        cases[part].append(c)
    by_id = {c.run_id: c for rows in cases.values() for c in rows}
    require(len(by_id) == sum(map(len, cases.values())) == len(assignment), "Incomplete or duplicate source membership")
    group_sets = [{c.group_id for c in cases[p]} for p in cases]
    require(all(not a & b for i, a in enumerate(group_sets) for b in group_sets[i + 1:]), "Cross-partition group overlap")
    archive_folder = archived / "ncpl-marin/prefix-0.05"
    for path, expected in provenance["input_hashes"].items():
        require(sha((archived if path == "manifest.json" else archive_folder) / path) == expected, f"Archived input mismatch: {path}")
    truth = [json.loads(line) for line in (archive_folder / "truth.jsonl").read_text().splitlines()]
    require(len(truth) == len(by_id) and {r["run_id"] for r in truth} == set(by_id), "Truth inventory mismatch")
    for row in truth:
        c = by_id[row["run_id"]]
        require(row["partition"] == c.partition and row["query_steps"] == list(c.query_steps) and row["truth"] == list(c.truth), "Archived/source truth differs")
    predictions = {p: {m: {} for m in list(METHODS) + ["archived_" + c for c in CONTROLS]} for p in ("development", "test")}
    for row in map(json.loads, (folder / "predictions.jsonl").read_text().splitlines()):
        require(row["partition"] in predictions and row["method"] in predictions[row["partition"]], "Unknown forecast partition/method")
        c = by_id[row["run_id"]]
        require(row["partition"] == c.partition and row["query_steps"] == list(c.query_steps)
                and row["visible_prefix_sha256"] == c.prefix_sha256, "Saved prediction context mismatch")
        target = predictions[c.partition][row["method"]]
        require(c.run_id not in target, "Duplicate prediction")
        target[c.run_id] = row["prediction"]
    for part, methods in predictions.items():
        require(all(set(p) == {c.run_id for c in cases[part]} for p in methods.values()), "Incomplete predictions")
        for control in CONTROLS:
            rows = [json.loads(line) for line in (archive_folder / f"{control}-ensemble-{part}-predictions.jsonl").read_text().splitlines()]
            require(len(rows) == len(cases[part]) and {r["run_id"] for r in rows} == {c.run_id for c in cases[part]}, "Original control inventory mismatch")
            for row in rows:
                c = by_id[row["run_id"]]
                require(row["prediction_sha256"] == digest({k: v for k, v in row.items() if k != "prediction_sha256"}), "Original receipt checksum mismatch")
                require(row["manifest_sha256"] == sha(archived / "manifest.json") and row["visible_prefix_sha256"] == c.prefix_sha256
                        and row["lineage_cluster_id"] == c.group_id and row["partition"] == part
                        and row["query_steps"] == list(c.query_steps) and row["model"] == control + "-ensemble"
                        and row["output_status"] == "ok" and row["query_horizon"] == c.horizon
                        and row["cutoff_step"] == c.cutoff and row["prefix_points"] == len(c.prefix)
                        and row["last_observed_step"] == c.prefix[-1][0], "Original receipt context mismatch")
                require(row["predictions"] == methods["archived_" + control][c.run_id], "Archived control predictions changed")
    train_ids = [c.run_id for c in cases["train"]]
    require(provenance["training_run_ids"] == train_ids, "Training provenance differs from archive")
    max_reload, max_manual = 0., 0.
    for method in METHODS:
        model = joblib.load(folder / f"{method}.joblib")
        require(type(model).__module__ == "scripts.marin_extrapolation", "Model class is not independently reloadable")
        require(model.train_ids == train_ids and model.train == cases["train"], "Saved model contains other than exact training cases")
        compare(model.parameters(), params[method], method + ".parameters")
        feature_rows = [features(c, q, method) for c in cases["train"] for q in
                        ([c.horizon] if method == "smaller_normalized_drop" else c.query_steps)]
        vectorizer = DictVectorizer(sparse=False)
        x = vectorizer.fit_transform(feature_rows)
        require(vectorizer.vocabulary_ == model.vectorizer.vocabulary_, "Feature vocabulary includes nontraining input")
        mean, scale = x.mean(0), x.std(0); scale[scale < 1e-10] = 1.
        np.testing.assert_allclose(mean, model.mean, rtol=0, atol=1e-12)
        np.testing.assert_allclose(scale, model.scale, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.ptp(x, axis=0) < 1e-10, model.constant)
        if method == "smaller_normalized_drop":
            standardized = (x - mean) / scale
            standardized[:, model.constant] = 0
            np.testing.assert_allclose(standardized, model.neighbor_features, rtol=0, atol=1e-12)
        for part in predictions:
            blind = [replace(c, truth=()) for c in cases[part]]
            reloaded = model.predict(blind)
            poison = model.predict([replace(c, truth=(12345.,) * 5) for c in cases[part]])
            for c in blind:
                wanted = np.asarray(predictions[part][method][c.run_id])
                manual = manual_prediction(model, params[method], c)
                max_reload = max(max_reload, float(np.max(abs(np.asarray(reloaded[c.run_id]) - wanted))))
                max_manual = max(max_manual, float(np.max(abs(manual - wanted))))
                np.testing.assert_allclose(reloaded[c.run_id], wanted, rtol=0, atol=1e-10)
                np.testing.assert_allclose(manual, wanted, rtol=0, atol=1e-10)
                np.testing.assert_array_equal(poison[c.run_id], reloaded[c.run_id])
    scores = {part: {m: metrics(cases[part], p) for m, p in predictions[part].items()} for part in predictions}
    compare(scores["development"], saved["development"], "development.metrics")
    compare(scores["test"], saved["test"], "test.metrics")
    selected = min(METHODS, key=lambda m: (scores["development"][m]["endpoint_mae"], m))
    selection = read(folder / "selection.json")
    require(saved["selected_by_development"] == selection["selected_new_method"] == selected, "Selection was not the specified development-only minimum")
    compare(selection["development"], scores["development"], "selection.metrics")
    attempts = read(folder / "fit-attempts.json")
    require(len(attempts) == 4 and {a["method"] for a in attempts} == set(METHODS)
            and all(a["status"] == "completed" for a in attempts), "Incomplete fit accounting")
    sizes = {part: sorted({dict(c.config_features)["model.parameter_count"] for c in cases[part]}) for part in cases}
    if manifest["configuration"].get("split_strategy") == "largest_parameter_count":
        require(max(sizes["train"] + sizes["development"]) < min(sizes["test"]), "Held size leaked into train/development")
    return {"status": "verified", "indexed_artifacts": artifact_count, "models_reloaded": 4,
            "case_counts": {p: len(c) for p, c in cases.items()}, "size_support": sizes,
            "maximum_reload_difference": max_reload, "maximum_independent_formula_difference": max_manual,
            "prediction_rows_checked": sum(len(cases[p]) * len(predictions[p]) for p in predictions),
            "selected_by_development": selected,
            "lowest_development_mae_including_archived": min(scores["development"], key=lambda m: (scores["development"][m]["endpoint_mae"], m)),
            "scaling_fit": {key: params["size_token_scaling"]["fit"][key] for key in ("converged", "evaluations", "message")},
            "test_metrics": scores["test"],
            "checks": ["exact archived membership and query/label reconstruction", "disjoint conservative groups and size boundary",
                       "training-only saved examples, vocabulary, standardization and masks", "artifact hashes and independently reloadable classes",
                       "future-empty and future-poisoned predictions identical", "independent formula and metric reproduction",
                       "exact archived controls and development-only selection"]}


def verify(run, records_path):
    started = time.perf_counter()
    root_count = inventory(run)
    corpus_hash = sha(records_path)
    records = load_cohorts(records_path)["ncpl-marin"]
    with threadpool_limits(limits=2):
        panels = {name: verify_panel(run / name, records, corpus_hash) for name in ("size", "familiar")}
    summary = read(run / "summary.json")
    for name in panels:
        compare(summary["panels"][name], read(run / name / "results.json"), name + ".root_summary")
    return {"status": "verified", "run": str(run), "audit_script_sha256": sha(__file__),
            "root_indexed_artifacts": root_count, "panels": panels, "wall_seconds": time.perf_counter() - started,
            "limitations": ["No predictive model refitting; validation is conditional on the frozen source and saved training provenance.",
                            "Outcomes were previously exposed; this is retrospective development, not new confirmation.",
                            "Size, duration and recipe shifts remain entangled. Scaling coefficients need not be physically identified.",
                            "Development selects among the four new methods only; archived controls remain comparators."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/horizon-pilot-2026-12-26/marin")
    parser.add_argument("--records", type=Path, default=ROOT / "data/consortium-v2/records.jsonl")
    args = parser.parse_args()
    try:
        result = verify(args.run, args.records)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__, "message": str(exc)}))
        raise SystemExit(1) from exc
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
