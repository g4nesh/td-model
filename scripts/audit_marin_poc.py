#!/usr/bin/env python3
"""Audit existing Marin 5% forecasts: fixed endpoint accuracy and secondary choices.

No fitting or data collection. Inputs must match the committed artifact snapshot;
an output path is created exclusively and is never overwritten.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tdmodel.forecasting_data import load_cohorts, materialize  # noqa: E402

TAG = "forecasting-baselines-2026-11-22"
RUN = "runs/forecasting-baselines-20261122"
MODELS = ("extratrees_config", "extratrees_prefix")
NAT_THRESHOLDS = (.005, .01, .02, .05)
PPL_THRESHOLDS = (.01, .02, .05)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cluster_mean(values, groups):
    grouped = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        grouped[group].append(value)
    return statistics.fmean(statistics.fmean(x) for x in grouped.values())


def hit_summary(indicators, groups):
    return {"hits": sum(indicators), "runs": len(indicators),
            "raw_run_rate": statistics.fmean(indicators),
            "cluster_balanced_rate": cluster_mean(indicators, groups)}


def accuracy(cases, predictions):
    groups = [case.group_id for case in cases]
    errors = [[p-y for p, y in zip(predictions[c.run_id], c.truth, strict=True)] for c in cases]
    terminal = [e[c.query_steps.index(c.horizon)] for c, e in zip(cases, errors, strict=True)]
    result = {"runs": len(cases), "lineage_clusters": len(set(groups)),
              "logged_future_queries": sum(map(len, errors)),
              "terminal_mae": cluster_mean([abs(e) for e in terminal], groups),
              "terminal_rmse": math.sqrt(cluster_mean([e*e for e in terminal], groups)),
              "suffix_mae": cluster_mean([statistics.fmean(map(abs, row)) for row in errors], groups),
              "hit_rates": {}}
    for unit, thresholds, transform in (
            ("nats_per_token", NAT_THRESHOLDS, abs),
            ("relative_perplexity", PPL_THRESHOLDS, lambda e: abs(math.expm1(e)))):
        result["hit_rates"][unit] = [
            {"threshold": threshold,
             "endpoint": hit_summary([transform(e) <= threshold for e in terminal], groups),
             "all_logged_future_queries": hit_summary([all(transform(e) <= threshold for e in row) for row in errors], groups)}
            for threshold in thresholds]
    return result


def choice_metrics(predictions, outcomes, tie_tolerance=1e-12):
    """Uniform expected choice among tied minimum predictions; lower is better."""
    require(len(predictions) == len(outcomes) and len(outcomes) >= 2, "Choice menu needs two aligned candidates")
    minimum = min(predictions)
    selected = [i for i, x in enumerate(predictions) if x <= minimum + tie_tolerance]
    optimum = min(outcomes)
    agreements = []
    for i in range(len(outcomes)):
        for j in range(i):
            if abs(outcomes[i]-outcomes[j]) <= tie_tolerance:
                continue
            dp, dy = predictions[i]-predictions[j], outcomes[i]-outcomes[j]
            agreements.append(.5 if abs(dp) <= tie_tolerance else float(dp*dy > 0))
    return {"selection_regret_nats": statistics.fmean(outcomes[i] for i in selected)-optimum,
            "oracle_selection_probability": sum(outcomes[i] <= optimum+tie_tolerance for i in selected)/len(selected),
            "prediction_tie_count": len(selected), "non_tied_outcome_pairs": len(agreements),
            "pairwise_order_accuracy": statistics.fmean(agreements) if agreements else None,
            "uniform_random_regret_nats": statistics.fmean(outcomes)-optimum}


def ranking(records, case_by_id, predictions):
    menus = defaultdict(list)
    for record in records:
        case = case_by_id[record["run_id"]]
        key = {"source": record["source"], "dataset": record["dataset"], "metric": record["metric"],
               "model": record["model"], "training_tokens_billions": record["recipe"].get("training_tokens_billions"),
               "batch_size": record["recipe"].get("batch_size"), "observed_endpoint_step": case.horizon}
        if key["training_tokens_billions"] is not None and key["batch_size"] is not None:
            menus[json.dumps(key, sort_keys=True)].append(record)
    results, menu_groups = [], []
    for key, rows in sorted(menus.items()):
        recipes = defaultdict(list)
        for row in rows:
            recipes[json.dumps(row["recipe"], sort_keys=True)].append(row["run_id"])
        if len(recipes) < 2:
            continue
        choices = list(recipes.values())
        outcomes = [statistics.fmean(case_by_id[r].truth[case_by_id[r].query_steps.index(case_by_id[r].horizon)] for r in ids) for ids in choices]
        groups = {case_by_id[row["run_id"]].group_id for row in rows}
        menu_groups.append(groups)
        meta = json.loads(key)
        results.append({"menu_sha256": digest(meta), "model": meta["model"],
                        "training_tokens_billions": meta["training_tokens_billions"],
                        "batch_size": meta["batch_size"], "observed_endpoint_step": meta["observed_endpoint_step"],
                        "raw_runs": len(rows), "distinct_recorded_recipes": len(choices), "lineage_clusters": len(groups),
                        "run_ids": sorted(row["run_id"] for row in rows),
                        "methods": {name: choice_metrics(
                            [statistics.fmean(predictions[name][r][case_by_id[r].query_steps.index(case_by_id[r].horizon)] for r in ids) for ids in choices], outcomes)
                            for name in MODELS}})
    parent = list(range(len(results)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, groups in enumerate(menu_groups):
        for j in range(i):
            if groups & menu_groups[j]:
                parent[find(i)] = find(j)
    components = [find(i) for i in range(len(results))]
    aggregate = {}
    for name in MODELS:
        values = [r["methods"][name]["selection_regret_nats"] for r in results]
        orders = [r["methods"][name]["pairwise_order_accuracy"] for r in results]
        aggregate[name] = {"mean_menu_regret_nats": statistics.fmean(values) if values else None,
                           "menu_component_balanced_regret_nats": cluster_mean(values, components) if values else None,
                           "mean_menu_pairwise_order_accuracy": statistics.fmean(x for x in orders if x is not None) if any(x is not None for x in orders) else None,
                           "mean_uniform_random_regret_nats": statistics.fmean(r["methods"][name]["uniform_random_regret_nats"] for r in results) if results else None}
    return {"menus": len(results), "raw_runs_in_menus": sum(r["raw_runs"] for r in results),
            "distinct_recipe_choices_within_menus": sum(r["distinct_recorded_recipes"] for r in results),
            "connected_menu_components": len(set(components)),
            "menu_definition": "Exact source/dataset/metric/full model, recorded token budget, batch size and observed endpoint; at least two distinct recorded recipes; all eligible menus retained",
            "duplicate_recipe_rule": "Average forecasts and observed endpoints within identical full recorded recipes; descriptive pooling, not certified seed-replicate averaging",
            "tie_rule": "Within 1e-12 nats of minimum forecast: uniform random choice; report expected regret and oracle-hit probability. Prediction ties count 0.5 in ordering; outcome ties excluded",
            "dependence_rule": "Menus linked by any archived lineage cluster form one connected component; only descriptive summaries, no independence-based confidence interval",
            "aggregate": aggregate, "menu_results": results}


def audit(root=ROOT):
    root = Path(root)
    snapshot_path = f"catalog/artifact_snapshots/{TAG}.files.json"
    committed = subprocess.check_output(["git", "show", f"HEAD:{snapshot_path}"], cwd=root)
    require(committed == (root/snapshot_path).read_bytes(), "Working snapshot manifest differs from committed HEAD")
    snapshot = json.loads(committed)
    expected = {row["path"]: row for row in snapshot["files"]}
    panel_dir = f"{RUN}/ncpl-marin/prefix-0.05"
    paths = ["data/consortium-v2/records.jsonl", f"{RUN}/manifest.json", f"{RUN}/summary.json", f"{panel_dir}/truth.jsonl"]
    paths += [f"{panel_dir}/{name}-ensemble-test-predictions.jsonl" for name in MODELS]
    inputs = {}
    for path in paths:
        actual = {"sha256": sha(root/path), "bytes": (root/path).stat().st_size}
        require(path in expected and actual == {k: expected[path][k] for k in actual}, f"Snapshot input mismatch: {path}")
        inputs[path] = actual
    manifest = json.loads((root/f"{RUN}/manifest.json").read_text())
    summary = json.loads((root/f"{RUN}/summary.json").read_text())
    require(summary["status"] == "completed_with_attempt_accounting", "Run is incomplete")
    for path in ("tdmodel/forecasting_data.py", "tdmodel/schema.py"):
        require(sha(root/path) == manifest["code_sha256"][path], f"Adapter source differs from frozen run: {path}")
        inputs[path] = {"sha256": sha(root/path)}
    cohort_manifest = manifest["cohorts"]["ncpl-marin"]
    selected_ids = {rid for rid, part in cohort_manifest["run_assignments"].items() if part == "test"}
    records = [r for r in load_cohorts(root/"data/consortium-v2/records.jsonl")["ncpl-marin"] if r["run_id"] in selected_ids]
    require({r["run_id"] for r in records} == selected_ids and len(records) == len(selected_ids), "Source run inventory mismatch")
    cases = [materialize(r, .05, manifest["configuration"]["query_fractions"], partition="test") for r in records]
    require(all(c is not None for c in cases), "Missing prefix case")
    by_id = {c.run_id: c for c in cases}
    truth = [json.loads(line) for line in (root/f"{panel_dir}/truth.jsonl").read_text().splitlines()]
    truth = [row for row in truth if row["partition"] == "test"]
    require(len(truth) == len(cases) and {r["run_id"] for r in truth} == selected_ids, "Truth inventory mismatch")
    for row in truth:
        c = by_id[row["run_id"]]
        require(row["query_steps"] == list(c.query_steps) and row["truth"] == list(c.truth), "Source query/truth mismatch")
    panel = next(p for p in summary["panels"] if p["cohort"] == "ncpl-marin" and p["prefix"] == .05)
    predictions = {}
    for name in MODELS:
        rows = [json.loads(line) for line in (root/f"{panel_dir}/{name}-ensemble-test-predictions.jsonl").read_text().splitlines()]
        require(len(rows) == len(cases) and {r["run_id"] for r in rows} == selected_ids, "Prediction run inventory mismatch")
        predictions[name] = {}
        for row in rows:
            c = by_id[row["run_id"]]
            require(row["prediction_sha256"] == digest({k: v for k, v in row.items() if k != "prediction_sha256"}), "Prediction receipt hash mismatch")
            checks = {"lineage_cluster_id": c.group_id, "cohort": "ncpl-marin", "partition": "test", "model": name+"-ensemble",
                      "query_steps": list(c.query_steps), "query_horizon": c.horizon, "cutoff_step": c.cutoff,
                      "visible_prefix_sha256": c.prefix_sha256, "prefix_points": len(c.prefix),
                      "last_observed_step": c.prefix[-1][0], "manifest_sha256": inputs[f"{RUN}/manifest.json"]["sha256"],
                      "model_artifact_sha256": digest(panel["models"][name]["model_artifacts"])}
            require(all(row.get(k) == v for k, v in checks.items()), "Receipt context/query/lineage mismatch")
            require(cohort_manifest["group_assignments"].get(c.group_id) == "test", "Lineage partition mismatch")
            require(len(row["predictions"]) == len(c.truth) and all(math.isfinite(x) for x in row["predictions"]), "Invalid forecast values")
            predictions[name][c.run_id] = row["predictions"]
    scores = {name: accuracy(cases, predictions[name]) for name in MODELS}
    for name in MODELS:
        for key in ("terminal_mae", "terminal_rmse", "suffix_mae"):
            require(math.isclose(scores[name][key], panel["models"][name]["scores"]["test"][key], rel_tol=1e-12, abs_tol=1e-12), f"Archived score mismatch: {name}/{key}")
    return {"schema_version": 1, "status": "verified", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Existing retrospective Marin C4 validation-loss forecasts at one fixed 5% prefix; no refitting",
            "primary": "Endpoint prediction accuracy; exploratory ranking is secondary",
            "provenance": {"snapshot_tag": TAG, "snapshot_manifest_sha256": hashlib.sha256(committed).hexdigest(),
                           "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                           "audit_script_sha256": sha(__file__), "inputs": inputs,
                           "prediction_receipts_checked": sum(len(v) for v in predictions.values())},
            "definitions": {"relative_perplexity_error": "abs(expm1(predicted_nll - observed_nll)); literal 1%, 2%, 5% thresholds",
                            "all_logged_future_queries": "A run hits only when every saved future query is within the threshold; not every training step or a calibrated simultaneous guarantee",
                            "weighting": "Equal runs within archived lineage cluster, then equal clusters; raw hit counts and raw run rates also reported",
                            "target": "Last observed curve value at the supplied observed horizon; completion status is unknown"},
            "methods": scores, "exploratory_ranking": ranking(records, by_id, predictions),
            "limitations": ["Public outcomes and this test partition were already exposed; this is a descriptive audit, not fresh confirmation.",
                            "The common cohort requires at least two observed points by 5%; no claims for excluded sparse runs.",
                            "Missing data/tokenizer revisions, seeds and planned completion prevent certifying equal realized compute or independent replications.",
                            "Ranking choices vary optimizer and recipe; exact budget/model matching does not equalize optimizer runtime.",
                            "Duplicate recipe records are pooled descriptively; related menus are not independent experimental repetitions."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error("Output exists; choose a fresh JSON file")
    result = audit()
    if args.output is None:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"output": str(args.output), "status": result["status"], "methods": list(result["methods"]), "menus": result["exploratory_ranking"]["menus"]}))


if __name__ == "__main__":
    main()
