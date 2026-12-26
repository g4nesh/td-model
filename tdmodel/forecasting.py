"""Fixed-prefix retrospective forecasting, with group splits and durable receipts.

This runner is F1 development infrastructure, not the F3 sealing service. Source
truth is already public. Prediction inputs are nevertheless stripped of truth;
receipts and truth are separate artifacts, and selection uses development only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
import subprocess
import time
import traceback
import warnings

import joblib
import numpy as np

from .forecasting_data import load_cohorts, materialize
from .forecasting_models import ForecastBaseline
from .schema import write_json


ROOT = Path(__file__).resolve().parents[1]
STOCHASTIC = {"extratrees_config", "extratrees_prefix", "residual_extratrees", "mlp_prefix", "mlp_config",
              "progress_config", "progress_prefix"}
ZERO_PREFIX = {"train_mean", "extratrees_config", "mlp_config", "progress_config"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump_rows(path, rows):
    with Path(path).open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def split_groups(records, seed, train_fraction, development_fraction):
    """Outcome-blind sorted-hash group assignment, stable across prefixes."""
    groups = sorted({row["group_id"] for row in records},
                    key=lambda group: digest([seed, group]))
    n_train = int(len(groups) * train_fraction)
    n_dev = int(len(groups) * development_fraction)
    return {group: "train" if i < n_train else "development" if i < n_train + n_dev else "test"
            for i, group in enumerate(groups)}


def largest_size_split(records, seed, development_share):
    """Hold out the largest parameter count. Refuse mixed-size or ambiguous groups."""
    sizes = {}
    for row in records:
        size = row["model"].get("parameter_count")
        if type(size) is not int or size <= 0:
            raise ValueError("Size holdout requires known positive integer parameter counts")
        if sizes.setdefault(row["group_id"], size) != size:
            raise ValueError("Mixed-size lineage would contaminate the size panel")
    if len(set(sizes.values())) < 2:
        raise ValueError("Size holdout requires at least two model sizes")
    largest = max(sizes.values())
    smaller = sorted((g for g in sizes if sizes[g] < largest), key=lambda g: digest([seed, g]))
    development = set(smaller[:int(len(smaller) * development_share)])
    return {g: "test" if n == largest else "development" if g in development else "train"
            for g, n in sizes.items()}


def blind(cases):
    return [replace(case, truth=()) for case in cases]


def score(cases, predictions):
    """Equal queries within run, equal runs within conservative lineage group."""
    predictions = np.asarray(predictions, dtype=float)
    expected = sum(len(case.query_steps) for case in cases)
    if len(predictions) != expected or not np.isfinite(predictions).all():
        return {"status": "invalid_predictions", "expected_queries": expected,
                "received_queries": len(predictions)}
    groups = defaultdict(list)
    terminal_errors = []
    query_groups = defaultdict(lambda: defaultdict(list))
    offset = 0
    for case in cases:
        count = len(case.query_steps)
        error = predictions[offset:offset + count] - np.asarray(case.truth)
        endpoint_index = case.query_steps.index(case.horizon)
        terminal = float(error[endpoint_index])
        groups[case.group_id].append((abs(terminal), terminal ** 2, float(np.abs(error).mean())))
        terminal_errors.append(abs(terminal))
        for step, delta in zip(case.query_steps, error):
            # Exact actual positions remain in the receipts; these are descriptive bins.
            query_groups[f"{step / case.horizon:.2f}"][case.group_id].append(abs(float(delta)))
        offset += count
    if not groups:
        return {"status": "no_support"}
    values = np.asarray([np.mean(rows, axis=0) for rows in groups.values()])
    return {"status": "ok", "runs": len(cases), "groups": len(groups), "queries": expected,
            "terminal_mae": float(values[:, 0].mean()),
            "terminal_rmse": float(np.sqrt(values[:, 1].mean())),
            "suffix_mae": float(values[:, 2].mean()),
            "run_terminal_median_ae": float(np.median(terminal_errors)),
            "run_terminal_p90_ae": float(np.quantile(terminal_errors, .9)),
            "run_terminal_p95_ae": float(np.quantile(terminal_errors, .95)),
            "group_terminal_mae": {group: float(np.mean(rows, axis=0)[0]) for group, rows in groups.items()},
            "actual_fraction_bins_mae": {fraction: float(np.mean([np.mean(x) for x in rows.values()]))
                                         for fraction, rows in query_groups.items()}}


def paired_interval(reference_score, candidate_score, draws=2000, seed=20261122):
    """Descriptive paired cluster bootstrap; public clusters are not certified IID."""
    reference = reference_score["group_terminal_mae"]
    candidate = candidate_score["group_terminal_mae"]
    if set(reference) != set(candidate) or not reference:
        raise ValueError("Paired comparison needs identical nonempty groups")
    deltas = np.asarray([reference[g] - candidate[g] for g in sorted(reference)])
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(deltas, len(deltas), replace=True).mean() for _ in range(draws)])
    return {"candidate_improvement": float(deltas.mean()),
            "descriptive_95_percentile_interval": np.quantile(samples, [.025, .975]).tolist(),
            "groups": len(deltas), "draws": draws,
            "interpretation": "Exploratory conservative-cluster resampling, conditional on fitted ensemble; not confirmatory inference"}


def _receipt(case, values, model, model_sha, manifest_sha):
    payload = {"run_id": case.run_id, "lineage_cluster_id": case.group_id,
               "cohort": case.cohort, "partition": case.partition, "model": model,
               "model_artifact_sha256": model_sha, "manifest_sha256": manifest_sha,
               "target_kind": "retrospective_observed_endpoint", "query_horizon": case.horizon,
               "cutoff_step": case.cutoff, "visible_prefix_sha256": case.prefix_sha256,
               "prefix_points": len(case.prefix),
               "last_observed_step": case.prefix[-1][0] if case.prefix else None,
               "query_steps": list(case.query_steps), "predictions": list(map(float, values)),
               "forecast_created_at_utc": now(), "output_status": "ok",
               "anchor_context": [], "prospective_sealing": False}
    payload["prediction_sha256"] = digest(payload)
    return payload


def _check_config(config):
    if config.get("schema_version") != 1 or config.get("stage") != "F1_retrospective_development":
        raise ValueError("Expected a version-1 F1 development configuration")
    strategy = config.get("split_strategy", "group_hash")
    if strategy == "largest_parameter_count":
        if config["maximum_records_per_cohort"] is not None or not 0 < config["development_share_of_smaller"] < 1:
            raise ValueError("Size holdout needs the full cohort and a development share of smaller groups")
    elif strategy != "group_hash":
        raise ValueError("Unknown forecasting split strategy")
    elif not 0 < config["train_fraction"] < 1 or not 0 < config["development_fraction"] < 1 - config["train_fraction"]:
        raise ValueError("Invalid partition fractions")
    if any(not 0 <= p < 1 for p in config["prefix_fractions"]):
        raise ValueError("Invalid prefix fractions")
    if config["wall_seconds_cap"] <= 0 or config["minimum_prefix_points"] < 1:
        raise ValueError("Invalid resource/eligibility configuration")
    if not config["model_seeds"] or not config["models"] or config["bootstrap_draws"] < 1:
        raise ValueError("Empty model/bootstrap configuration")


def run_experiment(records_path, output, config):
    _check_config(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write_json(output / "config.json", config)
    cohorts = load_cohorts(records_path)
    manifest = {"schema_version": 1, "created_at_utc": now(), "configuration": config,
                "records_path": str(Path(records_path).resolve()), "records_sha256": file_sha(records_path),
                "code_sha256": {str(p.relative_to(ROOT)): file_sha(p) for p in
                                [ROOT / "tdmodel" / name for name in
                                 ("forecasting.py", "forecasting_data.py", "forecasting_models.py", "schema.py")]},
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                "processor": platform.processor(), "gpu_used": False,
                                "packages": {name: importlib.metadata.version(name) for name in
                                             ("numpy", "scipy", "scikit-learn", "joblib")}},
                "data_audit": cohorts.diagnostics, "cohorts": {},
                "resource_policy": "Cooperative wall deadline checked before each fit; a native fit can overrun. No GPU allocation created.",
                "prospective": False, "uncertainty_calibration": "not run"}
    prepared = {}
    for cohort in config["cohorts"]:
        records = cohorts[cohort]
        eligible = []
        unavailable = Counter()
        for record in records:
            case = materialize(record, config["common_eligibility_prefix"], config["query_fractions"])
            points = len(case.prefix) if case else 0
            unavailable[str(points)] += 1
            if case and points >= config["minimum_prefix_points"]:
                eligible.append(record)
        limit = config["maximum_records_per_cohort"]
        if limit is not None:
            # Profiling only: select whole groups by hash, never truncate a group.
            chosen, count = [], 0
            for group in sorted({r["group_id"] for r in eligible}, key=lambda g: digest([config["split_seed"], g])):
                chosen.append(group)
                count += sum(r["group_id"] == group for r in eligible)
                if count >= limit:
                    break
            eligible = [r for r in eligible if r["group_id"] in set(chosen)]
        if config.get("split_strategy") == "largest_parameter_count":
            assignments = largest_size_split(eligible, config["split_seed"], config["development_share_of_smaller"])
        else:
            assignments = split_groups(eligible, config["split_seed"], config["train_fraction"], config["development_fraction"])
        prepared[cohort] = (eligible, assignments)
        manifest["cohorts"][cohort] = {"source_rows": len(records), "eligible_rows": len(eligible),
                                      "prefix_point_availability": dict(unavailable),
                                      "group_assignments": assignments,
                                      "metric": records[0]["metric"] if records else None,
                                      "run_assignments": {r["run_id"]: assignments[r["group_id"]] for r in eligible},
                                      "group_counts": dict(Counter(assignments.values()))}
    write_json(output / "manifest.json", manifest)
    manifest_sha = file_sha(output / "manifest.json")
    summary = {"manifest_sha256": manifest_sha, "stage": config["stage"], "panels": [],
               "attempts": [], "skipped": [], "started_at_utc": now(), "status": "running"}
    write_json(output / "summary.json", summary)
    for cohort, (records, assignments) in prepared.items():
        for fraction in config["prefix_fractions"]:
            cases = {partition: [] for partition in ("train", "development", "test")}
            for record in records:
                partition = assignments[record["group_id"]]
                case = materialize(record, fraction, config["query_fractions"], partition=partition)
                if case is None:
                    raise ValueError("Common eligible record unexpectedly has no queries")
                cases[partition].append(case)
            if min(len({c.group_id for c in rows}) for rows in cases.values()) < config["minimum_partition_groups"]:
                summary["skipped"].append({"cohort": cohort, "prefix": fraction, "reason": "insufficient_partition_groups"})
                continue
            panel_dir = output / cohort / f"prefix-{fraction:g}"
            panel_dir.mkdir(parents=True)
            dump_rows(panel_dir / "truth.jsonl", ({"run_id": case.run_id, "partition": partition,
                                                   "query_steps": case.query_steps, "truth": case.truth}
                                                  for partition, rows in cases.items() for case in rows))
            panel = {"cohort": cohort, "prefix": fraction, "models": {}}
            for name in config["models"]:
                if fraction == 0 and name not in ZERO_PREFIX:
                    summary["skipped"].append({"cohort": cohort, "prefix": fraction, "model": name, "reason": "unsupported_zero_prefix_track"})
                    continue
                seeds = config["model_seeds"] if name in STOCHASTIC else config["model_seeds"][:1]
                collected = {partition: [] for partition in ("development", "test")}
                model_hashes, timings, failed = [], [], False
                for seed in seeds:
                    attempt = {"cohort": cohort, "prefix": fraction, "model": name, "seed": seed, "started_at_utc": now()}
                    if time.monotonic() - started >= config["wall_seconds_cap"]:
                        attempt["status"] = "budget_not_started"
                        summary["attempts"].append(attempt)
                        failed = True
                        continue
                    tick, cpu = time.monotonic(), time.process_time()
                    try:
                        with warnings.catch_warnings(record=True) as seen:
                            warnings.simplefilter("always")
                            model = ForecastBaseline(name, seed=seed).fit(cases["train"])
                        attempt["fit_wall_seconds"] = time.monotonic() - tick
                        attempt["warnings"] = sorted(set(str(w.message) for w in seen))
                        model_path = panel_dir / f"{name}-{seed}.joblib"
                        joblib.dump(model, model_path, compress=3)
                        model_hash = file_sha(model_path)
                        model_hashes.append({"file": model_path.name, "sha256": model_hash})
                        infer_tick = time.monotonic()
                        for partition in collected:
                            values = np.asarray(model.predict(blind(cases[partition])), dtype=float)
                            if values.shape != (sum(len(c.query_steps) for c in cases[partition]),) or not np.isfinite(values).all():
                                raise ValueError("Invalid or omitted forecasts invalidate this model panel")
                            collected[partition].append(values)
                            receipts, offset = [], 0
                            for case in cases[partition]:
                                n = len(case.query_steps)
                                receipts.append(_receipt(case, values[offset:offset+n], f"{name}-{seed}", model_hash, manifest_sha))
                                offset += n
                            dump_rows(panel_dir / f"{name}-{seed}-{partition}-predictions.jsonl", receipts)
                        timings.append(time.monotonic() - infer_tick)
                        attempt["inference_and_receipt_wall_seconds"] = timings[-1]
                        attempt["status"] = "completed"
                    except Exception as exc:
                        failed = True
                        attempt.update(status="failed", error=str(exc), traceback=traceback.format_exc())
                    attempt["wall_seconds"] = time.monotonic() - tick
                    attempt["process_cpu_seconds"] = time.process_time() - cpu
                    summary["attempts"].append(attempt)
                    write_json(output / "summary.json", summary)
                    print(json.dumps({k: attempt[k] for k in ("cohort", "prefix", "model", "seed", "status")}), flush=True)
                if failed:
                    panel["models"][name] = {"status": "incomplete_or_failed", "required_seeds": seeds}
                    continue
                entry = {"status": "completed", "seeds": seeds, "model_artifacts": model_hashes,
                         "inference_and_receipt_wall_seconds": sum(timings), "scores": {}}
                ensemble_hash = digest(model_hashes)
                for partition in collected:
                    predictions = np.mean(collected[partition], axis=0)
                    entry["scores"][partition] = score(cases[partition], predictions)
                    receipts, offset = [], 0
                    for case in cases[partition]:
                        n = len(case.query_steps)
                        receipts.append(_receipt(case, predictions[offset:offset+n], name + "-ensemble", ensemble_hash, manifest_sha))
                        offset += n
                    dump_rows(panel_dir / f"{name}-ensemble-{partition}-predictions.jsonl", receipts)
                panel["models"][name] = entry
            eligible_models = [(v["scores"]["development"]["terminal_mae"], v["inference_and_receipt_wall_seconds"], k)
                               for k, v in panel["models"].items() if v["status"] == "completed"]
            if eligible_models:
                selected = min(eligible_models)[2]
                panel["selected_by_development"] = selected
                for reference in ("extratrees_config", "last_value"):
                    if reference in panel["models"] and panel["models"][reference]["status"] == "completed":
                        panel[f"selected_vs_{reference}"] = paired_interval(
                            panel["models"][reference]["scores"]["test"],
                            panel["models"][selected]["scores"]["test"], config["bootstrap_draws"])
            summary["panels"].append(panel)
            write_json(output / "summary.json", summary)
    summary.update(status="completed_with_attempt_accounting", finished_at_utc=now(),
                   wall_seconds=time.monotonic() - started,
                   outcome_sealing="Retrospective replay only; no claim of pre-outcome external access control")
    write_json(output / "summary.json", summary)
    artifact_rows = [{"path": str(p.relative_to(output)), "sha256": file_sha(p), "bytes": p.stat().st_size}
                     for p in sorted(output.rglob("*")) if p.is_file()]
    write_json(output / "artifact-manifest.json", {"files": artifact_rows})
    return {"output": str(output), "status": summary["status"], "panels": len(summary["panels"]),
            "attempt_status_counts": dict(Counter(a["status"] for a in summary["attempts"])),
            "wall_seconds": summary["wall_seconds"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_experiment(args.records, args.output, json.loads(args.config.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
