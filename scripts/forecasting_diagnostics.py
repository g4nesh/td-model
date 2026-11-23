#!/usr/bin/env python3
"""Independently audit a completed, trusted local F1 forecasting run.

This reads existing corpus, predictions and models; it never fits a model. A
supplied output directory must be new. Joblib artifacts are loaded only after
their recorded hashes match; use this on trusted local experiment artifacts.
Hash consistency is an integrity check, not external prospective sealing.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tdmodel.forecasting_data import load_cohorts, materialize  # noqa: E402
from tdmodel.schema import canonical_hash  # noqa: E402


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Checks:
    def __init__(self):
        self.counts, self.failures = Counter(), []
        self.maximum_numeric_difference = 0.0

    def check(self, condition, category, context):
        self.counts[category] += 1
        if not condition:
            self.counts["failed"] += 1
            if len(self.failures) < 100:
                self.failures.append({"category": category, "context": context})

    def same(self, actual, expected, category, context):
        if isinstance(expected, dict):
            self.check(isinstance(actual, dict) and set(actual) == set(expected), category, context)
            if isinstance(actual, dict):
                for key in actual.keys() & expected.keys():
                    self.same(actual[key], expected[key], category, f"{context}/{key}")
        elif isinstance(expected, (list, tuple)):
            self.check(isinstance(actual, (list, tuple)) and len(actual) == len(expected), category, context)
            if isinstance(actual, (list, tuple)):
                for index, (a, b) in enumerate(zip(actual, expected)):
                    self.same(a, b, category, f"{context}/{index}")
        elif type(expected) in (float, int) and type(actual) in (float, int):
            difference = abs(float(actual) - float(expected))
            self.maximum_numeric_difference = max(self.maximum_numeric_difference, difference)
            self.check(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), category, context)
        else:
            self.check(actual == expected, category, context)


def independent_score(cases, predictions):
    """Reproduce published score definitions without importing runner scoring."""
    if not cases:
        return {"status": "no_support"}
    groups, fractions, terminal = defaultdict(list), defaultdict(lambda: defaultdict(list)), []
    for case in cases:
        values = predictions[case.run_id]
        errors = [float(value) - truth for value, truth in zip(values, case.truth)]
        endpoint = errors[case.query_steps.index(case.horizon)]
        groups[case.group_id].append((abs(endpoint), endpoint**2, statistics.fmean(map(abs, errors))))
        terminal.append(abs(endpoint))
        for step, error in zip(case.query_steps, errors):
            fractions[f"{step / case.horizon:.2f}"][case.group_id].append(abs(error))
    grouped = {group: [statistics.fmean(x[i] for x in rows) for i in range(3)]
               for group, rows in groups.items()}
    return {
        "status": "ok", "runs": len(cases), "groups": len(groups),
        "queries": sum(len(case.query_steps) for case in cases),
        "terminal_mae": statistics.fmean(x[0] for x in grouped.values()),
        "terminal_rmse": math.sqrt(statistics.fmean(x[1] for x in grouped.values())),
        "suffix_mae": statistics.fmean(x[2] for x in grouped.values()),
        "run_terminal_median_ae": statistics.median(terminal),
        "run_terminal_p90_ae": float(np.quantile(terminal, .9)),
        "run_terminal_p95_ae": float(np.quantile(terminal, .95)),
        "group_terminal_mae": {group: x[0] for group, x in grouped.items()},
        "actual_fraction_bins_mae": {fraction: statistics.fmean(statistics.fmean(x) for x in rows.values())
                                     for fraction, rows in fractions.items()},
    }


def compact_score(score):
    return {key: value for key, value in score.items()
            if key not in ("group_terminal_mae", "actual_fraction_bins_mae")}


def distribution(values):
    values = [float(x) for x in values if x is not None and math.isfinite(x)]
    if not values:
        return {"count": 0}
    return {"count": len(values), "min": min(values), "median": statistics.median(values),
            "p90": float(np.quantile(values, .9)), "max": max(values)}


def fixed_prefix_summary(cases):
    return {"runs": len(cases), "query_count": sum(len(case.query_steps) for case in cases),
            "visible_points_at_first_query": distribution(len(case.prefix) for case in cases),
            "visible_points_at_last_query": distribution(len(case.prefix) for case in cases),
            "new_visible_points_between_queries": 0,
            "first_observed_fraction": distribution(case.prefix[0][0] / case.horizon if case.prefix else None for case in cases),
            "last_observed_fraction": distribution(case.prefix[-1][0] / case.horizon if case.prefix else None for case in cases),
            "cutoff_fraction": distribution(case.cutoff / case.horizon for case in cases)}


def quartile_errors(train_cases, test_cases, predictions):
    result = {}
    for feature in ("model.parameter_count", "observed_horizon_steps"):
        def value(case):
            return case.horizon if feature == "observed_horizon_steps" else dict(case.config_features).get(feature)
        def known(case):
            v = value(case)
            return type(v) in (int, float) and math.isfinite(v)
        training = [value(case) for case in train_cases if known(case)]
        boundaries = np.quantile(training, [.25, .5, .75]).tolist() if training else []
        bins = defaultdict(list)
        for case in test_cases:
            label = f"Q{int(np.searchsorted(boundaries, value(case), side='left')) + 1}" if known(case) and training else "missing"
            bins[label].append(case)
        result[feature] = {
            "training_rows_with_value": len(training), "training_rows_missing": len(train_cases) - len(training),
            "training_run_weighted_quartile_boundaries": boundaries,
            "tie_rule": "Values equal to a boundary enter the lower bin; ties can leave bins empty",
            "bins": {label: {"feature_values": distribution(value(case) for case in bins[label] if known(case)),
                              "scores": {name: compact_score(independent_score(bins[label], values))
                                         for name, values in predictions.items()}}
                     for label in ("Q1", "Q2", "Q3", "Q4", "missing")},
        }
    return result


def audit(run_dir, records_path=None):
    started = time.monotonic()
    run_dir = Path(run_dir).resolve()
    manifest_path, summary_path = run_dir / "manifest.json", run_dir / "summary.json"
    manifest, summary = json.loads(manifest_path.read_text()), json.loads(summary_path.read_text())
    if summary.get("status") != "completed_with_attempt_accounting":
        raise ValueError("Diagnostics require a completed run; no output has been written")
    artifacts_path = run_dir / "artifact-manifest.json"
    artifacts = json.loads(artifacts_path.read_text())
    records_path = Path(records_path or manifest["records_path"]).resolve()
    checks, config = Checks(), manifest["configuration"]
    manifest_sha = file_sha(manifest_path)
    checks.same(summary["manifest_sha256"], manifest_sha, "manifest_binding", "summary")
    checks.same(json.loads((run_dir / "config.json").read_text()), config, "config_binding", "configuration")
    checks.same(file_sha(records_path), manifest["records_sha256"], "corpus_hash", str(records_path))
    code_provenance = {}
    for name, expected in manifest["code_sha256"].items():
        current = file_sha(ROOT / name)
        historical = subprocess.run(["git", "show", f"{manifest['git_head']}:{name}"],
                                    cwd=ROOT, capture_output=True, check=False)
        historical_sha = hashlib.sha256(historical.stdout).hexdigest() if historical.returncode == 0 else None
        checks.check(current == expected or historical_sha == expected, "code_hash_binding", name)
        code_provenance[name] = {"recorded_sha256": expected, "current_sha256": current,
                                 "git_head_sha256": historical_sha,
                                 "current_matches_run": current == expected,
                                 "git_head_matches_run": historical_sha == expected}
    indexed = set()
    verified_paths = set()
    for artifact in artifacts["files"]:
        path = (run_dir / artifact["path"]).resolve()
        if not path.is_relative_to(run_dir):
            raise ValueError("Artifact path escapes the supplied run directory")
        checks.check(artifact["path"] not in indexed, "unique_artifact", artifact["path"])
        indexed.add(artifact["path"])
        if path.is_file():
            sha = file_sha(path)
            checks.same(sha, artifact["sha256"], "artifact_hash", artifact["path"])
            checks.same(path.stat().st_size, artifact["bytes"], "artifact_size", artifact["path"])
            if sha == artifact["sha256"]:
                verified_paths.add(path)
        else:
            checks.check(False, "artifact_present", artifact["path"])
    actual = {str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file() and p != artifacts_path}
    checks.check(indexed == actual, "artifact_inventory", "manifest exhaustiveness")
    cohorts = load_cohorts(records_path)
    source_records = {source: {r["run_id"]: r for r in rows} for source, rows in cohorts.items()}
    duplicate_audit = {}
    for source, cohort_manifest in manifest["cohorts"].items():
        signatures = defaultdict(list)
        for run_id, partition in cohort_manifest["run_assignments"].items():
            record = source_records[source][run_id]
            signature = canonical_hash({"source": source, "metric": record["metric"],
                                        "dataset": record["dataset"], "axis": record["budget"]["axis"],
                                        "curve": record["curve"]})
            signatures[signature].append((run_id, partition, record["group_id"]))
        cross_partition = {key: rows for key, rows in signatures.items() if len({row[1] for row in rows}) > 1}
        checks.check(not cross_partition, "full_curve_cross_partition", source)
        duplicate_audit[source] = {
            "eligible_records": len(cohort_manifest["run_assignments"]),
            "exact_curve_signatures": len(signatures),
            "duplicate_signatures": sum(len(rows) > 1 for rows in signatures.values()),
            "duplicate_records": sum(len(rows) for rows in signatures.values() if len(rows) > 1),
            "cross_partition_signatures": len(cross_partition),
            "cross_partition_examples_first_10": list(cross_partition.items())[:10],
            "definition": "Exact full trajectory within source, metric, dataset identity and budget axis; outcomes not used to form splits",
        }
    panels, total_receipts, total_queries, model_contexts, score_comparisons = [], 0, 0, 0, 0
    for panel in summary["panels"]:
        source, fraction = panel["cohort"], panel["prefix"]
        context = f"{source}/prefix-{fraction:g}"
        panel_dir = run_dir / context
        assignments = manifest["cohorts"][source]["run_assignments"]
        groups = manifest["cohorts"][source]["group_assignments"]
        cases, cases_by_id = defaultdict(list), {}
        for run_id, partition in assignments.items():
            record = source_records[source][run_id]
            case = materialize(record, fraction, config["query_fractions"], partition=partition)
            checks.check(case is not None, "case_available", f"{context}/{run_id}")
            if case is None:
                continue
            checks.same(partition, groups.get(case.group_id), "split_group", f"{context}/{run_id}")
            # Independent timestamp filtering checks the adapter against actual source observations.
            cutoff = math.floor(Decimal(str(fraction)) * Decimal(str(record["curve"][-1]["step"])))
            prefix = tuple((float(x["step"]), float(x["value"])) for x in record["curve"] if x["step"] <= cutoff) if fraction > 0 else ()
            checks.same(case.prefix, prefix, "source_prefix", f"{context}/{run_id}")
            checks.same(case.cutoff, cutoff, "source_cutoff", f"{context}/{run_id}")
            expected_hash = canonical_hash({"horizon": case.horizon, "cutoff": cutoff,
                                           "prefix": prefix, "config_features": case.config_features})
            checks.same(case.prefix_sha256, expected_hash, "source_prefix_hash", f"{context}/{run_id}")
            cases[partition].append(case)
            cases_by_id[run_id] = case
        truth_rows = read_rows(panel_dir / "truth.jsonl")
        truth_ids = [row["run_id"] for row in truth_rows]
        checks.check(len(set(truth_ids)) == len(truth_ids) and set(truth_ids) == set(assignments), "truth_inventory", context)
        for row in truth_rows:
            case = cases_by_id[row["run_id"]]
            checks.same(row, {"run_id": case.run_id, "partition": case.partition,
                              "query_steps": list(case.query_steps), "truth": list(case.truth)}, "source_truth", f"{context}/{case.run_id}")
        panel_result = {"cohort": source, "prefix": fraction, "selected_by_development": panel.get("selected_by_development"),
                        "fixed_prefix": {partition: fixed_prefix_summary(rows) for partition, rows in cases.items()},
                        "seed_variability": {}}
        ensemble_test = {}
        for name, entry in panel["models"].items():
            if entry["status"] != "completed":
                continue
            seed_predictions = {}
            for seed, artifact in zip(entry["seeds"], entry["model_artifacts"]):
                path = (panel_dir / artifact["file"]).resolve()
                checks.same(file_sha(path), artifact["sha256"], "model_hash", f"{context}/{name}/{seed}")
                checks.check(path in verified_paths, "model_index_binding", str(path))
                if path not in verified_paths or file_sha(path) != artifact["sha256"]:
                    raise ValueError("Refusing to deserialize a model with an unverified hash")
                model = joblib.load(path)
                train_cases = cases["train"]
                expected_context = {"name": name, "seed": seed, "cohort_": source, "fitted_": True,
                                    "train_cases_": len(train_cases), "train_queries_": sum(len(c.query_steps) for c in train_cases),
                                    "target_mean_": statistics.fmean(statistics.fmean(c.truth) for c in train_cases)}
                checks.same({k: getattr(model, k, None) for k in expected_context}, expected_context, "model_context", f"{context}/{name}/{seed}")
                model_contexts += 1
                seed_predictions[seed] = {}
                for partition in ("development", "test"):
                    seed_predictions[seed][partition], n, q = verify_receipts(
                        panel_dir / f"{name}-{seed}-{partition}-predictions.jsonl", cases[partition],
                        f"{name}-{seed}", artifact["sha256"], manifest_sha, checks)
                    total_receipts += n
                    total_queries += q
                # An outcome-blind ID-selected case tests the saved estimator-to-receipt binding.
                sample = min(cases["test"], key=lambda c: c.run_id)
                replay = model.predict([replace(sample, truth=())]).tolist()
                checks.same(replay, seed_predictions[seed]["test"][sample.run_id], "model_sample_replay", f"{context}/{name}/{seed}")
            checks.same(len(entry["seeds"]), len(entry["model_artifacts"]), "model_seed_inventory", f"{context}/{name}")
            for partition in ("development", "test"):
                values, n, q = verify_receipts(panel_dir / f"{name}-ensemble-{partition}-predictions.jsonl",
                                               cases[partition], name + "-ensemble", digest(entry["model_artifacts"]), manifest_sha, checks)
                total_receipts += n
                total_queries += q
                for case in cases[partition]:
                    expected = np.mean([seed_predictions[seed][partition][case.run_id] for seed in entry["seeds"]], axis=0).tolist()
                    checks.same(values[case.run_id], expected, "ensemble_mean", f"{context}/{name}/{partition}/{case.run_id}")
                reproduced = independent_score(cases[partition], values)
                checks.same(reproduced, entry["scores"][partition], "score_reproduction", f"{context}/{name}/{partition}")
                score_comparisons += 1
                if partition == "test":
                    ensemble_test[name] = values
            if len(entry["seeds"]) > 1:
                seed_mae = {str(seed): independent_score(cases["test"], seed_predictions[seed]["test"])["terminal_mae"] for seed in entry["seeds"]}
                deviations = []
                for case in cases["test"]:
                    index = case.query_steps.index(case.horizon)
                    deviations.append(float(np.std([seed_predictions[seed]["test"][case.run_id][index] for seed in entry["seeds"]], ddof=1)))
                panel_result["seed_variability"][name] = {
                    "test_terminal_mae_by_predictor_seed": seed_mae,
                    "test_terminal_mae_sample_std": statistics.stdev(seed_mae.values()),
                    "per_run_terminal_prediction_sample_std": distribution(deviations),
                    "ensemble_test_terminal_mae": entry["scores"]["test"]["terminal_mae"],
                }
        candidates = [(v["scores"]["development"]["terminal_mae"], v["inference_and_receipt_wall_seconds"], name)
                      for name, v in panel["models"].items() if v["status"] == "completed"]
        if candidates:
            checks.same(panel["selected_by_development"], min(candidates)[2], "development_selection", context)
        if fraction == .05 and candidates:
            selected = panel["selected_by_development"]
            names = {selected, "extratrees_config"} & ensemble_test.keys()
            panel_result["test_errors_by_train_defined_quartile"] = quartile_errors(
                cases["train"], cases["test"], {name: ensemble_test[name] for name in sorted(names)})
        panels.append(panel_result)
    return {
        "schema_version": 1, "status": "passed" if not checks.counts["failed"] else "failed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"run": str(run_dir), "corpus": str(records_path), "corpus_sha256": manifest["records_sha256"],
                   "manifest_sha256": manifest_sha, "summary_sha256": file_sha(summary_path),
                   "artifact_manifest_sha256": file_sha(artifacts_path), "diagnostic_script_sha256": file_sha(__file__)},
        "verification": {"checks": dict(checks.counts), "failures_first_100": checks.failures,
                         "maximum_numeric_difference": checks.maximum_numeric_difference,
                         "artifacts": len(artifacts["files"]), "artifact_bytes": sum(x["bytes"] for x in artifacts["files"]),
                         "model_contexts": model_contexts, "prediction_receipts": total_receipts,
                         "prediction_query_values": total_queries, "reproduced_partition_scores": score_comparisons},
        "code_provenance": code_provenance,
        "full_curve_duplicate_audit": duplicate_audit,
        "methods": {
            "score": "Independent implementation: mean queries within run, runs within related-run cluster, then equal clusters; terminal RMSE roots mean cluster mean squared endpoint error",
            "quartiles": "5% prefix only; thresholds from training run metadata; errors on development-selected model and configuration baseline test predictions, within-bin equal cluster weighting",
            "seed_variability": "Predictor fitting seeds on a fixed split; descriptive sample SD, not training-run noise or calibrated uncertainty",
            "model_verification": "All model hashes/context checked; replay one lexicographically ID-selected test case per saved model with truth removed using current estimator code; no model fitting",
            "code_verification": "Recorded run source hashes must match the current checkout or the recorded git commit; working-tree changes are reported separately from run artifact corruption",
            "prefix_verification": "Source timestamps independently filtered at decimal floor(prefix_fraction*observed_horizon); source adapter recomputes all truth and group assignments; every receipt carries one fixed context for all future queries",
        },
        "limitations": ["Retrospective integrity does not establish prospective prediction or external sealing.",
                        "Last observed horizon is not certified planned completion; StepLaw target is smoothed training loss, not validation loss.",
                        "Source reconstruction uses the same data adapter for configuration allowlisting and lineage grouping; independent unit tests cover those rules.",
                        "Related-run clusters may retain unknown shared ancestry; subgroup analyses are exploratory.",
                        "Model metadata and sample replay are consistency checks, not independent proof of training data provenance.",
                        "All evaluations reuse a single split and public outcomes; test exposure does not become confirmatory evidence."],
        "panels": panels, "wall_seconds": time.monotonic() - started,
    }


def verify_receipts(path, cases, model_name, model_sha, manifest_sha, checks):
    rows = read_rows(path)
    by_id = {case.run_id: case for case in cases}
    ids = [row["run_id"] for row in rows]
    checks.check(len(ids) == len(set(ids)) and set(ids) == set(by_id), "receipt_inventory", str(path))
    result, queries = {}, 0
    for row in rows:
        run_id = row["run_id"]
        context = f"{path.name}/{run_id}"
        payload = {k: v for k, v in row.items() if k != "prediction_sha256"}
        checks.same(row["prediction_sha256"], digest(payload), "receipt_hash", context)
        case = by_id[run_id]
        expected = {"lineage_cluster_id": case.group_id, "cohort": case.cohort, "partition": case.partition,
                    "model": model_name, "model_artifact_sha256": model_sha, "manifest_sha256": manifest_sha,
                    "target_kind": "retrospective_observed_endpoint", "query_horizon": case.horizon,
                    "cutoff_step": case.cutoff, "visible_prefix_sha256": case.prefix_sha256,
                    "prefix_points": len(case.prefix), "last_observed_step": case.prefix[-1][0] if case.prefix else None,
                    "query_steps": list(case.query_steps), "output_status": "ok", "anchor_context": [], "prospective_sealing": False}
        checks.same({k: row.get(k) for k in expected}, expected, "receipt_context", context)
        values = row["predictions"]
        checks.check(len(values) == len(case.query_steps) and all(type(x) in (int, float) and math.isfinite(x) for x in values), "prediction_values", context)
        checks.check(not ({"truth", "outcome", "future_loss", "target_value"} & row.keys()), "receipt_label_separation", context)
        result[run_id] = values
        queries += len(values)
    return result, len(rows), queries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--output", type=Path, help="New directory for diagnostics.json; refuses overwrite")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error("Output exists; select a fresh directory")
    result = audit(args.run, args.records)
    if args.output is None:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output / "diagnostics.json").open("x") as handle:
            json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        print(json.dumps({"output": str(args.output), "status": result["status"], "verification": result["verification"], "wall_seconds": result["wall_seconds"]}, indent=2))
    return int(result["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
