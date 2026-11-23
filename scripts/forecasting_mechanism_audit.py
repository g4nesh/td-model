#!/usr/bin/env python3
"""Read-only feasibility audit for forecasting mechanisms on existing NCPL data.

Produces counts and metadata-matched candidates, never verified lineage,
reconstructed schedules, model performance, or causal conclusions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prefix_availability(rows):
    result = {}
    for fraction in (0.01, 0.05, 0.1, 0.25, 0.5):
        counts = Counter({"no_observation": 0, "one_observation": 0,
                          "two_or_more_observations": 0, "invalid_horizon": 0})
        for row in rows:
            curve = row.get("curve", [])
            if not curve or curve[-1]["step"] <= 0:
                counts["invalid_horizon"] += 1
                continue
            cutoff = int(fraction * curve[-1]["step"])
            n = sum(point["step"] <= cutoff for point in curve)
            key = ("no_observation" if n == 0 else "one_observation" if n == 1
                   else "two_or_more_observations")
            counts[key] += 1
        result[str(fraction)] = dict(counts)
    return result


def collision_audit(rows, prefix_length=None):
    signatures = defaultdict(list)
    for row in rows:
        curve = row.get("curve", [])
        if not curve or (prefix_length and len(curve) < prefix_length):
            continue
        key = canonical({"dataset": row["dataset"], "metric": row["metric"],
                         "curve": curve[:prefix_length] if prefix_length else curve})
        signatures[key].append(row)
    collisions = []
    for signature, members in signatures.items():
        groups = sorted({r["group_id"] for r in members})
        if len(groups) > 1:
            collisions.append({
                "signature_sha256": hashlib.sha256(signature.encode()).hexdigest(),
                "groups": groups,
                "run_ids": sorted(r["run_id"] for r in members),
                "rows": len(members),
            })
    collisions.sort(key=lambda x: x["signature_sha256"])
    return {"signature_count": len(collisions),
            "rows": sum(c["rows"] for c in collisions),
            "distinct_groups": len({g for c in collisions for g in c["groups"]}),
            "interpretation": "candidate_dependence_not_verified_shared_lineage",
            "collisions": collisions}


def scale_candidates(rows, match_token_budget):
    candidates = defaultdict(list)
    for row in rows:
        recipe = dict(row["recipe"])
        if not match_token_budget:
            recipe.pop("training_tokens_billions", None)
        # Architecture dimensions vary with scale. Removing them establishes
        # a metadata match only; it cannot certify common data/code/seed.
        key = canonical({"dataset": row["dataset"], "metric": row["metric"],
                         "model_family": row["model"]["family"], "recipe": recipe})
        candidates[key].append(row)
    ladders = [members for members in candidates.values()
               if len({r["model"]["parameter_count"] for r in members}) > 1]
    return {
        "match_token_budget": match_token_budget,
        "metadata_candidate_ladders": len(ladders),
        "rows_in_candidate_ladders": sum(map(len, ladders)),
        "distinct_size_histogram": dict(sorted(Counter(
            len({r["model"]["parameter_count"] for r in members})
            for members in ladders).items())),
        "verified_ladders": None,
        "verification_gap": "Exact code/data/tokenizer/seed and planned-schedule provenance absent or incomplete; do not equate metadata matching with verified pairing.",
    }


def audit_source(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    schedule_optimizer = Counter((r["recipe"].get("lr_schedule", "missing"),
                                  r["recipe"].get("optimizer", "missing")) for r in rows)
    optimizer_schedules = defaultdict(set)
    for schedule, optimizer in schedule_optimizer:
        optimizer_schedules[optimizer].add(schedule)
    result = {
        "records": len(rows), "groups": len(by_group),
        "group_size_histogram": dict(sorted(Counter(map(len, by_group.values())).items())),
        "schedule_optimizer_counts": [
            {"schedule": schedule, "optimizer": optimizer, "records": n}
            for (schedule, optimizer), n in sorted(schedule_optimizer.items())],
        "within_optimizer_schedule_variation": {
            optimizer: sorted(schedules) for optimizer, schedules in sorted(optimizer_schedules.items())},
        "schedule_reconstruction_verified": False,
        "schedule_field_coverage": {key: sum(r["recipe"].get(key) is not None for r in rows)
                                    for key in ("lr_schedule", "learning_rate", "warmup", "min_lr", "min_lr_ratio")},
        "planned_horizon_present": sum(r["budget"].get("planned") is not None for r in rows),
        "outcome_statuses": dict(Counter(r["outcome"]["status"] for r in rows)),
        "seed_metadata_present": sum(bool(r["metadata"].get("seed_fields")) for r in rows),
        "checkpoint_state": dict(Counter(r["provenance"].get("checkpoint_state", "missing") for r in rows)),
        "curve_point_field_counts": dict(Counter(k for r in rows for point in r["curve"] for k in point)),
        "unknown_tokenizer_records": sum(r["dataset"].get("tokenizer") in (None, "unknown") for r in rows),
        "unknown_dataset_version_records": sum(r["dataset"].get("version") in (None, "unknown") for r in rows),
        "observed_endpoint_prefix_availability": prefix_availability(rows),
        "exact_first_five_cross_group_collisions": collision_audit(rows, 5),
        "exact_full_curve_cross_group_collisions": collision_audit(rows),
        "scale_candidates": [scale_candidates(rows, True), scale_candidates(rows, False)],
    }
    return result


def render_report(audit):
    lines = ["# Forecasting mechanism feasibility audit", "",
             "Read-only metadata audit. No forecasting method was fitted. Exact curve matches suggest dependence; they do not prove shared lineage. Candidate scale ladders are not verified pairs.", "",
             "| Source | Records | Existing groups | Full-curve cross-group signatures | First-five cross-group signatures |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for source, row in audit["sources"].items():
        lines.append(f"| {source} | {row['records']} | {row['groups']} | {row['exact_full_curve_cross_group_collisions']['signature_count']} | {row['exact_first_five_cross_group_collisions']['signature_count']} |")
    lines.extend(["", "## Prefix availability", "",
                  "Fractions refer to the retrospective observed endpoint. At least two points is a coarse availability count, not proof of useful dynamics. Zero/initial-only observations must remain visible in reporting.", "",
                  "| Source | Fraction | No observation | One observation | Two or more |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for source, row in audit["sources"].items():
        for fraction, counts in row["observed_endpoint_prefix_availability"].items():
            lines.append(f"| {source} | {fraction} | {counts['no_observation']} | {counts['one_observation']} | {counts['two_or_more_observations']} |")
    lines.extend(["", "## Interpretation", "",
                  "- M1: first verify source schedule definitions. Schedule-family holdout is not an isolated test when optimizer identity determines schedule; a single schedule source cannot establish unseen-schedule transfer.",
                  "- M2: normalized NCPL records contain scalar metric curves, not optimizer or checkpoint state. Prefix-neighbor diagnostics should use input-only matching within development partitions and preserve missing-history strata; future variability is descriptive and can reflect noise.",
                  "- M3: exact matches of non-size metadata identify candidate anchors. Missing data/code/tokenizer/seed provenance prevents certifying equivalence. A matched-context direct predictor is mandatory.",
                  "- Repair split dependence conservatively before baseline scoring. Preserve all configurations and original group IDs; add connected components as a separate audit field.",
                  "", "Complete counts, candidate collisions, metadata gaps, source and script hashes are in audit.json.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("data/consortium-v2/records.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    sources = defaultdict(list)
    with args.records.open() as stream:
        for line in stream:
            # The large corpus has many unrelated benchmark rows.
            if "ncpl-" not in line:
                continue
            row = json.loads(line)
            if row["source"]["name"].startswith("ncpl-"):
                sources[row["source"]["name"]].append(row)
    if not sources:
        raise ValueError("No NCPL source records found")
    audit = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "records_path": str(args.records.resolve()),
        "records_sha256": digest_file(args.records),
        "script_sha256": digest_file(Path(__file__)),
        "sources": {source: audit_source(rows) for source, rows in sorted(sources.items())},
        "scope": "Read-only metadata/availability audit; no new measurements, predictor fitting, schedule reconstruction, or verified scale pairing.",
    }
    args.output.mkdir(parents=True)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    (args.output / "README.md").write_text(render_report(audit))
    print(json.dumps({"output": str(args.output), "source_records": {
        source: summary["records"] for source, summary in audit["sources"].items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
