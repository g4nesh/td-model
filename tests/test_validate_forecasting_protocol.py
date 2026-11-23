"""Regression tests for forecast registration guardrails, without training."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("forecast_validator", ROOT / "scripts/validate_forecasting_protocol.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
TEMPLATE = json.loads((ROOT / "protocols/forecasting-study-template.json").read_text())


def frozen_fixture():
    """Synthetic completeness fixture. Digests do not refer to verified artifacts."""
    data = deepcopy(TEMPLATE)
    data["status"] = "frozen"
    data["scope"].update(metric_unit="nats_per_byte", evaluation_contract_sha256="a" * 64,
                         target_population="Synthetic test population")
    data["grouping"]["family_definition"] = "Synthetic independent recipe sampling"
    data["evaluation"].update(minimum_practical_improvement=0.001, minimum_independent_families=20,
                              practical_endpoint_tolerance=0.01, interval_width_limit=0.05)
    data["selection"].update(anchor_allowance=0, candidate_id="M1", baseline_id="baseline-v1")
    for key in data["bindings"]:
        data["bindings"][key] = "a" * 64 if key.endswith("_sha256") else "b" * 40
    data["resources"].update(hardware="CPU test fixture", profile_sha256="a" * 64,
                              cpu_hour_cap=100, gpu_hour_cap=0, currency_cap=10,
                              estimated_cpu_hours=60, estimated_gpu_hours=0, estimated_currency=6,
                              reserve_fraction=0.1, confirmation_reserve_fraction=0.3,
                              retry_limit=0, fit_attempt_cap=12)
    for key in data["integrity"]:
        data["integrity"][key] = True
    data["confirmation"].update(independent_family_count=20, planned_runs=40, runs_per_family=2,
                                source_calibration_family_count=20,
                                primary_family_sampling_rule="Frozen synthetic sampling rule",
                                family_success_support_rule="Declared successful terminal support",
                                complete_status_accounting=True, freeze_timestamp_utc="2026-11-22T12:00:00Z")
    return data


class ForecastProtocolTests(unittest.TestCase):
    def assert_invalid(self, section, key, value, *, frozen=False):
        data = frozen_fixture() if frozen else deepcopy(TEMPLATE)
        (data if section is None else data[section])[key] = value
        self.assertTrue(MODULE.validate_protocol(data), (section, key, value))

    def test_design_is_valid_and_frozen_requires_status_and_bindings(self):
        self.assertEqual(MODULE.validate_protocol(TEMPLATE), [])
        errors = MODULE.validate_protocol(TEMPLATE, require_frozen=True)
        self.assertTrue(any("status:" in e for e in errors))
        self.assertTrue(any("unresolved" in e for e in errors))

    def test_frozen_structure_can_pass_with_cpu_only_and_empty_anchor_set(self):
        self.assertEqual(MODULE.validate_protocol(frozen_fixture(), True), [])

    def test_frozen_status_enforces_bindings_without_cli_flag(self):
        self.assert_invalid("bindings", "candidate_artifact_sha256", None, frozen=True)
        self.assert_invalid("selection", "anchor_allowance", None, frozen=True)
        self.assert_invalid("bindings", "anchor_manifest_sha256", None, frozen=True)
        self.assert_invalid("confirmation", "complete_status_accounting", None, frozen=True)

    def test_grids_are_sorted_unique_bounded_and_include_required_queries(self):
        for values in ([0, .1, .05], [0, .05, .05], [.05, .1], [0, .05, 1], [0, True, .5], []):
            with self.subTest(prefix=values):
                self.assert_invalid("information", "prefix_fractions", values)
        for values in ([.5, .25, 1], [.25, .5], [0, .5, 1], [.5, 1, 1], [1.1], []):
            with self.subTest(query=values):
                self.assert_invalid("information", "query_fractions", values)
        self.assert_invalid("information", "primary_prefix_fraction", .07)
        self.assert_invalid("information", "primary_prefix_fraction", 0)

    def test_future_leak_and_unit_guards_cannot_be_disabled(self):
        cases = [("information", "freeze_scope", "per_target_cutoff"),
                 ("information", "normalization", "full_curve"),
                 ("information", "query_rule", "allow_prefix_queries"),
                 ("information", "reporting_requires_actual_observation_fraction", False),
                 ("grouping", "all_metrics_prefixes_seeds_siblings_together", False),
                 ("grouping", "legacy_recipe_family_is_scientific_unit", True),
                 ("selection", "calibration_used_for_selection", True),
                 ("selection", "early_forecasts_not_replaced_by_later_updates", False),
                 ("evaluation", "source_calibration_no_ood_guarantee", False)]
        for section, key, value in cases:
            with self.subTest(key=key):
                self.assert_invalid(section, key, value)
        self.assert_invalid("information", "target_feature_fields_forbidden", ["future_metric"])

    def test_primary_metric_and_endpoint_cannot_be_substituted(self):
        self.assert_invalid("scope", "primary_metric", "action_regret")
        self.assert_invalid("evaluation", "primary_endpoint_fraction", .5)
        self.assert_invalid("evaluation", "primary_endpoint_fraction", True)
        self.assert_invalid("evaluation", "primary_inference", "unpaired_rows")
        self.assert_invalid("scope", "metric_unit", "percent", frozen=True)

    def test_missing_or_extra_keys_rejected_at_every_section(self):
        for section in [None, *MODULE.SECTIONS]:
            with self.subTest(section=section):
                data = deepcopy(TEMPLATE)
                target = data if section is None else data[section]
                target.pop(next(iter(target)))
                self.assertTrue(MODULE.validate_protocol(data))
                data = deepcopy(TEMPLATE)
                (data if section is None else data[section])["unknown_key"] = 1
                self.assertTrue(MODULE.validate_protocol(data))
        self.assertTrue(MODULE.validate_protocol([]))

    def test_malformed_sections_and_nested_rows_are_rejected(self):
        for section in MODULE.SECTIONS:
            self.assert_invalid(None, section, [])
        for key in ("methods", "stages"):
            for value in (None, [], [None], [1]):
                self.assert_invalid(None, key, value)

    def test_booleans_cannot_be_numbers(self):
        for section, key in [(None, "schema_version"), ("selection", "anchor_allowance"),
                             ("evaluation", "primary_alpha"), ("evaluation", "bootstrap_seed"),
                             ("resources", "gpu_hour_cap"), ("resources", "retry_limit"),
                             ("confirmation", "planned_runs")]:
            with self.subTest(key=key):
                self.assert_invalid(section, key, True)

    def test_nonfinite_and_negative_numbers_rejected(self):
        for value in (float("nan"), float("inf"), -1):
            self.assert_invalid("resources", "cpu_hour_cap", value)
            self.assert_invalid("evaluation", "primary_alpha", value)
            self.assert_invalid("information", "primary_prefix_fraction", value)
        self.assert_invalid("evaluation", "bootstrap_replicates", 0)
        self.assert_invalid("evaluation", "interval_level", 1)

    def test_count_arithmetic_and_independent_unit_minimum(self):
        for key, value in [("planned_runs", 19), ("planned_runs", 41), ("runs_per_family", 1),
                           ("independent_family_count", 19), ("source_calibration_family_count", 0)]:
            self.assert_invalid("confirmation", key, value, frozen=True)
        self.assert_invalid("evaluation", "minimum_independent_families", 21, frozen=True)

    def test_reserves_are_additional_and_exact_at_boundary(self):
        self.assertEqual(MODULE.validate_protocol(frozen_fixture()), [])
        for key, value in [("estimated_cpu_hours", 60.1), ("estimated_gpu_hours", .1),
                           ("estimated_currency", 6.01), ("reserve_fraction", .7)]:
            self.assert_invalid("resources", key, value, frozen=True)
        data = deepcopy(TEMPLATE)
        data["resources"].update(cpu_hour_cap=10, estimated_cpu_hours=11)
        self.assertTrue(MODULE.validate_protocol(data))

    def test_failed_integrity_is_not_frozen_success(self):
        for key in TEMPLATE["integrity"]:
            self.assert_invalid("integrity", key, False, frozen=True)
        self.assert_invalid("confirmation", "complete_status_accounting", False, frozen=True)

    def test_hash_revision_date_and_timestamp_validation(self):
        for value in ("a"*63, "A"*64, "not-a-digest", 123):
            self.assert_invalid("bindings", "query_manifest_sha256", value)
        self.assert_invalid("bindings", "code_revision", "abc123")
        for value in ("20261122", "2026-02-30", True):
            self.assert_invalid(None, "design_date", value)
        for value in ("2026-11-22", "2026-11-22T12:00:00+02:00", "not-a-date", True):
            self.assert_invalid("confirmation", "freeze_timestamp_utc", value)

    def test_method_ids_and_ablations_must_be_distinct(self):
        data = deepcopy(TEMPLATE)
        data["methods"][1]["id"] = data["methods"][0]["id"]
        self.assertTrue(MODULE.validate_protocol(data))
        for key, value in [("matched_control", ""), ("ablations", []),
                           ("ablations", ["same", "same"]), ("novelty_status", "novel")]:
            data = deepcopy(TEMPLATE)
            data["methods"][0][key] = value
            self.assertTrue(MODULE.validate_protocol(data))

    def test_m3_requires_real_anchor_allowance_and_known_candidate(self):
        self.assert_invalid("selection", "candidate_id", "M3", frozen=True)
        self.assert_invalid("selection", "candidate_id", "unknown-method", frozen=True)
        data = frozen_fixture()
        data["selection"].update(candidate_id="M3", anchor_allowance=1)
        self.assertEqual(MODULE.validate_protocol(data), [])
        data["selection"]["baseline_id"] = "M3"
        self.assertTrue(MODULE.validate_protocol(data))

    def test_cli_rejects_duplicate_keys_nonfinite_and_malformed_json(self):
        for content in ('{"status":"frozen","status":"design_template"}',
                        '{"x": NaN}', '{broken', '{"nested":{"x":1,"x":2}}'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as td:
                path = Path(td) / "protocol.json"
                path.write_text(content)
                result = subprocess.run([sys.executable, str(ROOT / "scripts/validate_forecasting_protocol.py"), str(path)], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Invalid forecasting protocol", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_cli_default_and_frozen_refusal(self):
        script = str(ROOT / "scripts/validate_forecasting_protocol.py")
        passed = subprocess.run([sys.executable, script], capture_output=True, text=True)
        self.assertEqual(passed.returncode, 0, passed.stderr)
        self.assertIn("NOT verified", passed.stdout)
        rejected = subprocess.run([sys.executable, script, "--require-frozen"], capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)


if __name__ == "__main__":
    unittest.main()
