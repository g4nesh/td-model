"""Meaningful guardrails for machine-readable study designs, not training tests."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('validate_protocol', ROOT / 'scripts/validate_protocol.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
TEMPLATE = json.loads((ROOT / 'protocols/study-template.json').read_text())


def frozen_fixture():
    """Synthetic completeness fixture; hashes do not identify real artifacts."""
    d = deepcopy(TEMPLATE)
    d['status'] = 'frozen'
    d['pilot']['independent_family_count'] = 8
    for section in ('bindings', 'integrity', 'budget', 'confirmation'):
        for key in d[section]:
            if key.endswith('_sha256'):
                d[section][key] = 'a' * 64
    d['bindings'].update(code_revision='b' * 40, total_optimizer_updates=100, tokens_per_update=1024)
    for key in d['integrity']:
        if key.endswith('_pass'):
            d['integrity'][key] = True
    d['budget'].update(gpu_hour_cap=100, usd_cap=200, estimated_gpu_hours=70, estimated_usd=140, reserve_fraction=0.2)
    d['confirmation'].update(primary_comparator='fixed-tree-v1', total_parent_count=70,
                            total_independent_groups=70, split_group_counts=dict(train=24, development=8, calibration=8, test=30),
                            practical_loss_tie_epsilon=0.001, minimum_practical_effect=0.02,
                            failure_noninferiority_margin=0.05, power_target=0.8,
                            power_analysis_ref='synthetic-test-fixture', disposition='proceed')
    return d


class ProtocolValidationTests(unittest.TestCase):
    def test_template_is_valid_but_not_frozen(self):
        self.assertEqual(MODULE.validate_protocol(TEMPLATE), [])
        errors = MODULE.validate_protocol(TEMPLATE, require_frozen=True)
        self.assertTrue(any('unresolved' in e for e in errors))
        self.assertTrue(any('status:' in e for e in errors))

    def test_complete_fixture_passes_structural_checks_only(self):
        self.assertEqual(MODULE.validate_protocol(frozen_fixture(), require_frozen=True), [])

    def test_no_change_and_grid_invariants(self):
        for key, value in [('control', [0.5, 1]), ('lr_multipliers', [0.5, 2, 3]),
                           ('weight_decay_multipliers', [0.5, 1, 1]), ('checkpoint_fractions', [0.5, 0.25])]:
            with self.subTest(key=key):
                d = deepcopy(TEMPLATE)
                d['pilot'][key] = value
                self.assertTrue(MODULE.validate_protocol(d))
        d = deepcopy(TEMPLATE)
        d['pilot']['lr_multipliers'] = [1]
        d['pilot']['weight_decay_multipliers'] = [0.1, 0.2, 0.5, 0.75, 1, 1.5, 2, 3, 4]
        self.assertTrue(MODULE.validate_protocol(d))

    def test_counts_and_work_are_derived(self):
        for key in ('expected_branch_outcomes', 'normalized_parent_work'):
            d = deepcopy(TEMPLATE)
            d['pilot'][key] += 1
            self.assertTrue(MODULE.validate_protocol(d))
        d = deepcopy(TEMPLATE)
        d['pilot']['reuse_verified_control'] = False
        self.assertTrue(MODULE.validate_protocol(d))
        d['pilot']['normalized_parent_work'] = 44
        self.assertEqual(MODULE.validate_protocol(d), [])

    def test_booleans_cannot_be_numbers(self):
        for section, key in [('pilot', 'parent_count'), ('pilot', 'normalized_parent_work'), ('budget', 'gpu_hour_cap')]:
            d = deepcopy(TEMPLATE)
            d[section][key] = True
            self.assertTrue(MODULE.validate_protocol(d))

    def test_invalid_numeric_values(self):
        for value in (-1, float('nan'), float('inf')):
            d = deepcopy(TEMPLATE)
            d['budget']['usd_cap'] = value
            self.assertTrue(MODULE.validate_protocol(d))
        d = deepcopy(TEMPLATE)
        d['pilot']['lr_multipliers'][0] = float('nan')
        self.assertTrue(MODULE.validate_protocol(d))

    def test_frozen_requires_complete_successful_integrity(self):
        for section, key, value in [('bindings', 'dataset_manifest_sha256', None),
                                    ('integrity', 'sibling_isolation_pass', False),
                                    ('confirmation', 'disposition', 'stop'),
                                    ('confirmation', 'power_target', None)]:
            d = frozen_fixture()
            d[section][key] = value
            self.assertTrue(MODULE.validate_protocol(d))

    def test_update_boundaries_and_budget_reserve(self):
        d = frozen_fixture()
        d['bindings']['total_optimizer_updates'] = 99
        self.assertTrue(MODULE.validate_protocol(d))
        d = frozen_fixture()
        d['budget']['estimated_gpu_hours'] = 90
        self.assertTrue(MODULE.validate_protocol(d))
        d = deepcopy(TEMPLATE)
        d['budget'].update(usd_cap=100, estimated_usd=101)
        self.assertTrue(MODULE.validate_protocol(d))

    def test_exact_budget_arithmetic_and_large_json_integers(self):
        d = frozen_fixture()
        d['budget']['estimated_gpu_hours'] = 80
        self.assertEqual(MODULE.validate_protocol(d), [])
        d['budget']['gpu_hour_cap'] = 10 ** 400
        self.assertEqual(MODULE.validate_protocol(d), [])

    def test_date_requires_canonical_iso_format(self):
        for value in ('20261110', '2026-W46-2', '2026-02-30'):
            d = deepcopy(TEMPLATE)
            d['design_date'] = value
            self.assertTrue(MODULE.validate_protocol(d))

    def test_group_allocations_do_not_disappear_or_exceed_total(self):
        for count in (29, 31, True, None):
            d = frozen_fixture()
            d['confirmation']['split_group_counts']['test'] = count
            self.assertTrue(MODULE.validate_protocol(d))

    def test_malformed_objects_and_unknown_keys(self):
        self.assertTrue(MODULE.validate_protocol([]))
        d = deepcopy(TEMPLATE)
        d['confirmation']['typo'] = 2
        self.assertTrue(MODULE.validate_protocol(d))

    def test_cli_rejects_duplicate_keys_and_nonfinite_json(self):
        for content in ('{"schema_version": 1, "schema_version": 2}', '{"number": NaN}'):
            with tempfile.TemporaryDirectory() as directory:
                p = Path(directory) / 'bad.json'
                p.write_text(content)
                result = subprocess.run([sys.executable, str(ROOT / 'scripts/validate_protocol.py'), str(p)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn('Invalid protocol:', result.stderr)
                self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
    unittest.main()
