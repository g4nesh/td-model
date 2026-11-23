#!/usr/bin/env python3
"""Lint a forecasting registration; do not train, open artifacts, or authorize jobs.

Frozen mode checks F3 confirmation readiness, not F1/F2 execution readiness.
Completeness of declared hashes is structural, not verification of their contents.
Both reserve fractions are additional unspent fractions of each resource cap.
"""
import argparse
from datetime import date, datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys


SECTIONS = {
    "scope": "development confirmation primary_metric metric_unit evaluation_contract_sha256 target_population",
    "information": "tracks prefix_fractions primary_track primary_prefix_fraction cutoff_rule freeze_scope future_schedule query_fractions query_rule normalization retrospective_cutoff_rule retrospective_terminal_target reporting_requires_actual_observation_fraction target_feature_fields_forbidden",
    "grouping": "dependence_unit scientific_unit family_definition partitions all_metrics_prefixes_seeds_siblings_together legacy_recipe_family_is_scientific_unit",
    "evaluation": "primary_shift secondary_shifts primary_estimand primary_endpoint_fraction within_family_weighting successful_terminal_only non_success_statuses_reported missing_predictor_output unresolved_ground_truth primary_alpha primary_inference bootstrap_replicates bootstrap_seed minimum_practical_improvement minimum_independent_families interval_level simultaneous_curve_coverage_secondary source_calibration_no_ood_guarantee secondary_claims practical_endpoint_tolerance interval_width_limit",
    "selection": "anchor_allowance candidate_id baseline_id criterion baseline_tie_break candidate_tie_break calibration_used_for_selection one_confirmatory_candidate early_forecasts_not_replaced_by_later_updates",
    "bindings": "anchor_manifest_sha256 code_revision corpus_manifest_sha256 split_manifest_sha256 query_manifest_sha256 feature_allowlist_sha256 baseline_registry_sha256 candidate_artifact_sha256 baseline_artifact_sha256 calibration_artifact_sha256 analysis_code_sha256 runtime_manifest_sha256 prospective_sampling_manifest_sha256 power_precision_plan_sha256 forecast_receipt_contract_sha256 status_adjudication_rules_sha256",
    "resources": "hardware profile_sha256 cpu_hour_cap gpu_hour_cap currency_cap estimated_cpu_hours estimated_gpu_hours estimated_currency reserve_fraction retry_limit fit_attempt_cap confirmation_reserve_fraction",
    "integrity": "fixed_cutoff_invariance feature_future_perturbation_invariance group_disjointness training_only_preprocessing pretraining_overlap_audit prefix_feature_availability forecast_sealing_preflight",
    "confirmation": "independent_family_count planned_runs runs_per_family source_calibration_family_count primary_family_sampling_rule family_success_support_rule complete_status_accounting freeze_timestamp_utc",
}


def validate_protocol(data, require_frozen=False):
    """Return errors for a design without reading referenced artifacts or data."""
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    def obj(value, path, keys):
        if not isinstance(value, dict):
            errors.append(f"{path}: expected object")
            return {}
        check(set(value) == set(keys.split()), f"{path}: missing or extra keys")
        return value

    top_keys = "schema_version protocol_id status design_date objective methods stages limitations " + " ".join(SECTIONS)
    d = obj(data, "protocol", top_keys)
    status = d.get("status")
    check(status in ("design_template", "frozen"), "status: expected design_template or frozen")
    if require_frozen:
        check(status == "frozen", "status: must be frozen for --require-frozen")
    frozen = require_frozen or status == "frozen"

    def nullable(value, path):
        if value is None:
            check(not frozen, f"{path}: unresolved frozen binding")
            return True
        return False

    def text(value, path, optional=False):
        if optional and nullable(value, path):
            return
        check(isinstance(value, str) and bool(value.strip()), f"{path}: expected nonempty text")

    def number(value, path, minimum=0, integer=False, optional=False, maximum=None, strict=False):
        if optional and nullable(value, path):
            return None
        valid = type(value) is int if integer else type(value) in (int, float)
        valid = valid and (not isinstance(value, float) or math.isfinite(value))
        if valid:
            valid = value > minimum if strict else value >= minimum
        if valid and maximum is not None:
            valid = value < maximum
        check(valid, f"{path}: invalid {'integer' if integer else 'finite number'}")
        return value if valid else None

    def const(section, key, expected):
        actual = sections[section].get(key)
        check(type(actual) is type(expected) and actual == expected,
              f"{section}.{key}: expected {expected!r}")

    def strings(value, path):
        valid = isinstance(value, list) and bool(value) and all(isinstance(v, str) and v.strip() for v in value)
        if valid:
            valid = len(set(value)) == len(value)
        check(valid, f"{path}: expected unique nonempty strings")
        return value if valid else []

    def digest(value, path, optional=True):
        if optional and nullable(value, path):
            return
        check(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
              f"{path}: expected lowercase SHA256")

    check(type(d.get("schema_version")) is int and d.get("schema_version") == 1, "schema_version: expected integer 1")
    text(d.get("protocol_id"), "protocol_id")
    text(d.get("objective"), "objective")
    try:
        check(date.fromisoformat(d.get("design_date")).isoformat() == d.get("design_date"), "design_date: noncanonical date")
    except (TypeError, ValueError):
        errors.append("design_date: expected YYYY-MM-DD")
    sections = {key: obj(d.get(key), key, keys) for key, keys in SECTIONS.items()}
    fixed = {
        "scope": {"development": "retrospective_observed_endpoint", "confirmation": "prospective_planned_terminal", "primary_metric": "validation_nll"},
        "information": {"tracks": ["configuration_only", "fixed_prefix"], "primary_track": "fixed_prefix", "cutoff_rule": "floor(prefix_fraction * planned_horizon)", "freeze_scope": "one_visible_history_per_run_and_prefix_for_all_queries", "future_schedule": "planned_exogenous_only", "query_rule": "score_only_strictly_after_cutoff", "normalization": "training_groups_or_visible_prefix_only", "retrospective_cutoff_rule": "floor(prefix_fraction * declared_observed_query_horizon)", "retrospective_terminal_target": "last_measured_curve_value_at_declared_query_horizon", "reporting_requires_actual_observation_fraction": True},
        "grouping": {"dependence_unit": "lineage_connected_component", "scientific_unit": "prospectively_sampled_recipe_family", "partitions": ["train", "development", "calibration", "confirmation"], "all_metrics_prefixes_seeds_siblings_together": True, "legacy_recipe_family_is_scientific_unit": False},
        "evaluation": {"primary_shift": "new_recipe_families_within_declared_regime", "primary_estimand": "family_mean_baseline_absolute_error_minus_candidate_absolute_error", "within_family_weighting": "equal_run_then_equal_family", "successful_terminal_only": True, "non_success_statuses_reported": True, "missing_predictor_output": "invalidate_primary_comparison_do_not_drop", "unresolved_ground_truth": "confirmation_inconclusive_no_imputation", "primary_inference": "paired_family_bootstrap_lower_bound", "simultaneous_curve_coverage_secondary": True, "source_calibration_no_ood_guarantee": True, "secondary_claims": "exploratory_unless_separately_registered"},
        "selection": {"criterion": "development_family_balanced_terminal_mae_at_primary_prefix", "baseline_tie_break": "measured_inference_cost_then_lexicographic_id", "candidate_tie_break": "measured_inference_cost_then_lexicographic_id", "calibration_used_for_selection": False, "one_confirmatory_candidate": True, "early_forecasts_not_replaced_by_later_updates": True},
    }
    for section, values in fixed.items():
        for key, expected in values.items():
            const(section, key, expected)
    scope = sections["scope"]
    if not nullable(scope.get("metric_unit"), "scope.metric_unit"):
        check(scope["metric_unit"] in ("nats_per_token", "nats_per_byte"), "scope.metric_unit: expected native NLL units")
    digest(scope.get("evaluation_contract_sha256"), "scope.evaluation_contract_sha256")
    text(scope.get("target_population"), "scope.target_population", True)
    text(sections["grouping"].get("family_definition"), "grouping.family_definition", True)
    info = sections["information"]
    grids = {}
    for key in ("prefix_fractions", "query_fractions"):
        raw = info.get(key)
        if not isinstance(raw, list) or not raw:
            errors.append(f"information.{key}: expected nonempty grid")
            grids[key] = []
            continue
        values = [number(v, f"information.{key}[{i}]") for i, v in enumerate(raw)]
        if any(v is None for v in values):
            grids[key] = []
            continue
        check(all(a < b for a, b in zip(values, values[1:])), f"information.{key}: must be strictly increasing")
        check(all(v < 1 for v in values) if key == "prefix_fractions" else all(0 < v <= 1 for v in values), f"information.{key}: invalid fractions")
        grids[key] = values
    check(0 in grids.get("prefix_fractions", []), "information.prefix_fractions: configuration-only zero prefix required")
    check(1 in grids.get("query_fractions", []), "information.query_fractions: terminal query required")
    primary = number(info.get("primary_prefix_fraction"), "information.primary_prefix_fraction", strict=True, maximum=1)
    check(primary in grids.get("prefix_fractions", []), "information.primary_prefix_fraction: must appear in prefix grid")
    forbidden = strings(info.get("target_feature_fields_forbidden"), "information.target_feature_fields_forbidden")
    check(set("future_metric terminal_loss full_curve_extrema future_observed_lr outcome_status run_id group_id".split()) <= set(forbidden), "information.target_feature_fields_forbidden: missing leakage guard")
    ev = sections["evaluation"]
    strings(ev.get("secondary_shifts"), "evaluation.secondary_shifts")
    endpoint = number(ev.get("primary_endpoint_fraction"), "evaluation.primary_endpoint_fraction")
    check(endpoint == 1, "evaluation.primary_endpoint_fraction: must be terminal 1")
    number(ev.get("primary_alpha"), "evaluation.primary_alpha", strict=True, maximum=1)
    number(ev.get("interval_level"), "evaluation.interval_level", strict=True, maximum=1)
    number(ev.get("bootstrap_replicates"), "evaluation.bootstrap_replicates", integer=True, minimum=1000)
    number(ev.get("bootstrap_seed"), "evaluation.bootstrap_seed", integer=True)
    for key in ("minimum_practical_improvement", "practical_endpoint_tolerance", "interval_width_limit"):
        number(ev.get(key), f"evaluation.{key}", optional=True, strict=key != "minimum_practical_improvement")
    minimum_families = number(ev.get("minimum_independent_families"), "evaluation.minimum_independent_families", minimum=2, integer=True, optional=True)
    selection = sections["selection"]
    anchors = number(selection.get("anchor_allowance"), "selection.anchor_allowance", integer=True, optional=True)
    for key in ("candidate_id", "baseline_id"):
        text(selection.get(key), f"selection.{key}", True)
    if selection.get("candidate_id") is not None and selection.get("baseline_id") is not None:
        check(selection["candidate_id"] != selection["baseline_id"], "selection: candidate and baseline IDs must differ")
    if selection.get("candidate_id") == "M3" and anchors is not None:
        check(anchors > 0, "selection.anchor_allowance: M3 requires anchors")
    for key, value in sections["bindings"].items():
        if key.endswith("_sha256"):
            digest(value, f"bindings.{key}")
        elif not nullable(value, f"bindings.{key}"):
            check(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is not None, "bindings.code_revision: expected full Git revision")
    res = sections["resources"]
    text(res.get("hardware"), "resources.hardware", True)
    digest(res.get("profile_sha256"), "resources.profile_sha256")
    numbers = {}
    for key in ("cpu_hour_cap", "gpu_hour_cap", "currency_cap", "estimated_cpu_hours", "estimated_gpu_hours", "estimated_currency", "reserve_fraction", "confirmation_reserve_fraction", "retry_limit", "fit_attempt_cap"):
        numbers[key] = number(res.get(key), f"resources.{key}", optional=True, integer=key in ("retry_limit", "fit_attempt_cap"), strict=key == "fit_attempt_cap", maximum=1 if key.endswith("fraction") else None)
    reserve_values = [numbers[k] for k in ("reserve_fraction", "confirmation_reserve_fraction")]
    reserve = sum(Fraction(str(v)) for v in reserve_values if v is not None)
    check(reserve < 1, "resources: reserve fractions must sum to less than 1")
    for cap, estimate in (("cpu_hour_cap", "estimated_cpu_hours"), ("gpu_hour_cap", "estimated_gpu_hours"), ("currency_cap", "estimated_currency")):
        if numbers[cap] is not None and numbers[estimate] is not None:
            check(Fraction(str(numbers[estimate])) <= Fraction(str(numbers[cap])) * (1-reserve), f"resources.{estimate}: exceeds cap after reserves")
    for key, value in sections["integrity"].items():
        if not nullable(value, f"integrity.{key}"):
            check(type(value) is bool and value is True, f"integrity.{key}: must be true")
    conf = sections["confirmation"]
    counts = {}
    for key in ("independent_family_count", "planned_runs", "runs_per_family", "source_calibration_family_count"):
        counts[key] = number(conf.get(key), f"confirmation.{key}", integer=True, strict=True, optional=True)
    families, runs, repeats = (counts[k] for k in ("independent_family_count", "planned_runs", "runs_per_family"))
    if families is not None and runs is not None:
        check(runs >= families, "confirmation.planned_runs: fewer runs than families")
    if all(v is not None for v in (families, runs, repeats)):
        check(runs == families * repeats, "confirmation.planned_runs: must equal families times runs_per_family")
    if families is not None and minimum_families is not None:
        check(families >= minimum_families, "confirmation.independent_family_count: below declared minimum")
    for key in ("primary_family_sampling_rule", "family_success_support_rule"):
        text(conf.get(key), f"confirmation.{key}", True)
    if not nullable(conf.get("complete_status_accounting"), "confirmation.complete_status_accounting"):
        check(conf["complete_status_accounting"] is True, "confirmation.complete_status_accounting: must be true")
    timestamp = conf.get("freeze_timestamp_utc")
    if not nullable(timestamp, "confirmation.freeze_timestamp_utc"):
        try:
            check(isinstance(timestamp, str) and timestamp.endswith("Z") and datetime.fromisoformat(timestamp).utcoffset() == timezone.utc.utcoffset(None), "confirmation.freeze_timestamp_utc: expected UTC timestamp ending Z")
        except (TypeError, ValueError):
            errors.append("confirmation.freeze_timestamp_utc: invalid timestamp")
    for key, keys in (("methods", "id name hypothesis matched_control ablations required_inputs novelty_status"), ("stages", "id purpose launch_training gate")):
        rows = d.get(key)
        if not isinstance(rows, list) or not rows:
            errors.append(f"{key}: expected nonempty list")
            continue
        ids = []
        for i, raw in enumerate(rows):
            path = f"{key}[{i}]"
            row = obj(raw, path, keys)
            for field in keys.split():
                if field in ("ablations", "required_inputs"):
                    strings(row.get(field), f"{path}.{field}")
                elif field == "launch_training":
                    check(type(row.get(field)) is bool, f"{path}.{field}: expected boolean")
                else:
                    text(row.get(field), f"{path}.{field}")
            if isinstance(row.get("id"), str):
                ids.append(row["id"])
            if key == "methods":
                check(row.get("novelty_status") == "unverified_candidate", f"{path}.novelty_status: must remain unverified_candidate")
        check(len(ids) == len(set(ids)), f"{key}: duplicate IDs")
        if key == "methods" and selection.get("candidate_id") is not None:
            check(selection["candidate_id"] in ids, "selection.candidate_id: must reference a method ID")
    strings(d.get("limitations"), "limitations")
    return errors


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default=Path(__file__).resolve().parents[1] / "protocols/forecasting-study-template.json")
    parser.add_argument("--require-frozen", action="store_true")
    args = parser.parse_args(argv)
    try:
        data = json.loads(Path(args.path).read_text(), object_pairs_hook=_unique_object,
                          parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON value: {v}")))
        errors = validate_protocol(data, args.require_frozen)
    except (OSError, ValueError) as exc:
        errors = [str(exc)]
    if errors:
        print("Invalid forecasting protocol:\n" + "\n".join(f"- {e}" for e in errors), file=sys.stderr)
        return 1
    print("Valid forecasting protocol structure. Referenced artifacts, scientific adequacy and resource authorization are NOT verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
