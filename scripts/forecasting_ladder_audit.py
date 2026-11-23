#!/usr/bin/env python3
"""Audit metadata-matched scale ladders inside an existing baseline manifest.

This does not establish verified pairing, fit predictors, inspect prediction
errors, modify splits, or create a confirmation-ready study.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tdmodel.forecasting_data import load_cohorts, materialize


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_cohort(rows, binding, configuration):
    """Use exactly the run membership and partitions in the supplied manifest."""
    run_assignments = binding["run_assignments"]
    group_assignments = binding["group_assignments"]
    selected = [row for row in rows if row["run_id"] in run_assignments]
    if len({row["run_id"] for row in selected}) != len(selected):
        raise ValueError("Duplicate selected run IDs")
    if {row["run_id"] for row in selected} != set(run_assignments):
        raise ValueError("Baseline manifest contains missing selected runs")
    if len(selected) != binding["eligible_rows"] or len(rows) != binding["source_rows"]:
        raise ValueError("Source or eligible counts differ from baseline manifest")

    for row in selected:
        if group_assignments.get(row["group_id"]) != run_assignments[row["run_id"]]:
            raise ValueError("Reconstructed conservative group or partition differs from manifest")
        case = materialize(row, configuration["common_eligibility_prefix"],
                           configuration["query_fractions"])
        if case is None or len(case.prefix) < configuration["minimum_prefix_points"]:
            raise ValueError("Selected run fails baseline prefix eligibility")
    groups = {row["group_id"] for row in selected}
    if groups != set(group_assignments):
        raise ValueError("Reconstructed selected groups differ from manifest")
    group_counts = dict(Counter(group_assignments[group] for group in groups))
    if group_counts != binding["group_counts"]:
        raise ValueError("Reconstructed group counts differ from manifest")

    candidates = defaultdict(list)
    missing_token_budget = 0
    for row in selected:
        if row["recipe"].get("training_tokens_billions") is None:
            missing_token_budget += 1
            continue
        # Same predicate as the mechanism audit's match_token_budget=True:
        # retain the complete recipe, dataset, metric, and model family;
        # allow parameter count and other architecture dimensions to differ.
        key = canonical({"dataset": row["dataset"], "metric": row["metric"],
                         "model_family": row["model"]["family"], "recipe": row["recipe"]})
        candidates[key].append(row)
    ladders = []
    for key, members in candidates.items():
        sizes = {row["model"]["parameter_count"] for row in members}
        if len(sizes) < 2:
            continue
        partitions = sorted({run_assignments[row["run_id"]] for row in members})
        ladders.append({
            "candidate_ladder_id": hashlib.sha256(key.encode()).hexdigest(),
            "matched_metadata": json.loads(key),
            "parameter_counts": sorted(sizes),
            "partitions": partitions,
            "crosses_baseline_partitions": len(partitions) > 1,
            "rows": len(members),
            "conservative_groups": len({row["group_id"] for row in members}),
            "members": [{"run_id": row["run_id"], "group_id": row["group_id"],
                         "original_group_id": row["metadata"]["forecasting_original_group_id"],
                         "partition": run_assignments[row["run_id"]],
                         "parameter_count": row["model"]["parameter_count"]}
                        for row in sorted(members, key=lambda row: row["run_id"])],
        })
    ladders.sort(key=lambda ladder: ladder["candidate_ladder_id"])
    return {
        "source_rows": len(rows), "eligible_rows": len(selected),
        "eligible_original_groups": len({row["metadata"]["forecasting_original_group_id"]
                                         for row in selected}),
        "eligible_conservative_groups": len(groups),
        "baseline_group_counts": group_counts,
        "baseline_run_counts": dict(Counter(run_assignments.values())),
        "selected_rows_missing_token_budget": missing_token_budget,
        "metadata_candidate_ladders": len(ladders),
        "rows_in_candidate_ladders": sum(ladder["rows"] for ladder in ladders),
        "distinct_size_histogram": dict(sorted(Counter(len(ladder["parameter_counts"])
                                                       for ladder in ladders).items())),
        "partition_span_histogram": dict(sorted(Counter("+".join(ladder["partitions"])
                                                        for ladder in ladders).items())),
        "ladders_crossing_baseline_partitions": sum(ladder["crosses_baseline_partitions"]
                                                    for ladder in ladders),
        "verified_ladders": None,
        "verification_gap": "Exact code/data/tokenizer/seed and planned-schedule provenance absent or incomplete; metadata matching does not certify pairing.",
        "ladders": ladders,
    }


def render_report(audit):
    lines = ["# Cross-scale candidate ladder audit", "",
             "Read-only metadata audit of the exact eligible runs and existing partitions in a baseline manifest. No predictor was fitted. These are candidate ladders, not verified cross-scale pairs.", "",
             "The matching key requires an identical full recipe (including nonmissing training-token budget), dataset, metric, and model family. Parameter count and other architecture dimensions may differ. A ladder contains at least two parameter counts.", "",
             "| Cohort | Eligible runs | Conservative groups | Candidate ladders | Ladder runs | Ladders crossing partitions |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for cohort, result in audit["cohorts"].items():
        lines.append(f"| {cohort} | {result['eligible_rows']} | {result['eligible_conservative_groups']} | {result['metadata_candidate_ladders']} | {result['rows_in_candidate_ladders']} | {result['ladders_crossing_baseline_partitions']} |")
    lines += ["", "## Existing partition spans", "",
              "| Cohort | Partitions represented in a ladder | Candidate ladders |",
              "| --- | --- | ---: |"]
    for cohort, result in audit["cohorts"].items():
        for span, count in result["partition_span_histogram"].items():
            lines.append(f"| {cohort} | {span} | {count} |")
    lines += ["", "## Interpretation", "",
              "- Baseline partitions were designed for the baseline comparison, not to separate complete scale ladders. Crossing these partitions is a warning for a proposed cross-scale experiment, not evidence of a baseline scoring error.",
              "- Before evaluating transfer to unseen recipe families, verify anchor/target provenance, union complete ladders with existing dependence groups, and create new partition bindings. An anchor supplied from the held-out family is inference context; call this anchor-assisted prediction, and keep target outcomes inaccessible to fitting and calibration.",
              "- Compare transport against a direct predictor with identical anchor inputs and account for the cost of obtaining the anchor. These counts establish feasibility candidates, not transport performance or novelty.",
              "- This audit recomputes source groups and checks manifest membership, group assignments, counts, and prefix eligibility. The records and loader/schema source hashes must match the baseline manifest. It does not independently verify source provenance or completion semantics.",
              "", "Full membership, matched metadata, input hashes, and validation results are in audit.json.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    parser.add_argument("--records", type=Path, help="Defaults to the records path saved in the manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    manifest = json.loads(args.baseline_manifest.read_text())
    records_path = args.records or Path(manifest["records_path"])
    records_hash = digest_file(records_path)
    if records_hash != manifest["records_sha256"]:
        raise ValueError("Records SHA256 differs from baseline manifest")
    dependency_hashes = {name: digest_file(ROOT / name)
                         for name in ("tdmodel/forecasting_data.py", "tdmodel/schema.py")}
    if any(manifest["code_sha256"].get(name) != digest for name, digest in dependency_hashes.items()):
        raise ValueError("Loader or schema source differs from baseline manifest")
    cohorts = load_cohorts(records_path)
    audit = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_manifest_path": str(args.baseline_manifest.resolve()),
        "baseline_manifest_sha256": digest_file(args.baseline_manifest),
        "records_path": str(records_path.resolve()), "records_sha256": records_hash,
        "script_sha256": digest_file(Path(__file__)), "dependency_sha256": dependency_hashes,
        "scope": "Metadata candidate feasibility and existing split spans only; no fitting, prediction errors, verified pairing, or split changes.",
        "matching": "Identical dataset, metric, model.family, and full recipe including nonmissing training_tokens_billions; at least two parameter counts; other architecture dimensions may differ.",
        "eligibility": {key: manifest["configuration"][key] for key in
                        ("common_eligibility_prefix", "minimum_prefix_points", "query_fractions")},
        "validation": {"records_hash_matches": True, "loader_schema_hashes_match": True,
                       "selected_membership_groups_counts_and_prefix_eligibility_checked": True},
        "cohorts": {name: audit_cohort(cohorts[name], binding, manifest["configuration"])
                    for name, binding in sorted(manifest["cohorts"].items())},
    }
    args.output.mkdir(parents=True)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    (args.output / "README.md").write_text(render_report(audit))
    artifacts = [{"path": path.name, "sha256": digest_file(path), "bytes": path.stat().st_size}
                 for path in sorted(args.output.iterdir()) if path.is_file()]
    (args.output / "artifact-manifest.json").write_text(json.dumps({"files": artifacts}, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "cohorts": {name: {
        key: row[key] for key in ("metadata_candidate_ladders", "rows_in_candidate_ladders",
                                  "ladders_crossing_baseline_partitions")}
        for name, row in audit["cohorts"].items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
