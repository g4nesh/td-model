"""Guard scientific distinctions made by the read-only corpus audit."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('readiness', Path(__file__).parents[1] / 'scripts/audit_forecasting_readiness.py')
readiness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readiness)


class ForecastingReadinessTests(unittest.TestCase):
    def record(self, status='completed', planned=100, last=100, value=2):
        return {'source': {'name': 'fixture', 'revision': 'fixture'}, 'group_id': 'parent',
                'curve': [{'step': 0, 'value': 4}, {'step': 5, 'value': 3}, {'step': last, 'value': 2}],
                'outcome': {'status': status, 'value': value}, 'budget': {'axis': 'steps', 'planned': planned},
                'provenance': {'checkpoint_state': 'none'}, 'metric': {'name': 'loss'},
                'model': {'parameter_count': None}, 'dataset': {'tokenizer': 'unknown', 'version': 'unknown'}}

    def audit(self, records):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'records.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in records))
            return readiness.audit_records(path)

    def test_unknown_missing_budget_and_axis_offset_do_not_certify_terminal(self):
        result = self.audit([self.record(), self.record(status='unknown'),
                             self.record(planned=None), self.record(last=101)])
        s = result['per_source']['fixture']
        self.assertEqual(s['completed_planned_curve_ge_2_last_close_planned'], 1)
        self.assertEqual(s['last_ge_planned'], 3)
        self.assertEqual(s['last_close_planned'], 2)
        self.assertEqual(result['group_count'], 1)

    def test_prefix_excludes_future_and_failure_without_removing_record(self):
        result = self.audit([self.record(), self.record(status='failed')])
        s = result['per_source']['fixture']
        self.assertEqual(s['prefix_eligibility']['0.01']['one_or_more_points'], 2)
        self.assertEqual(s['prefix_eligibility']['0.01']['two_or_more_points'], 0)
        self.assertEqual(s['prefix_eligibility']['0.05']['two_or_more_points'], 2)
        self.assertEqual(s['prefix_eligibility']['0.05']['two_or_more_points_nonfailed'], 1)
        self.assertEqual(result['record_count'], 2)

    def test_reported_endpoint_mismatch_is_preserved(self):
        s = self.audit([self.record(value=2.1), self.record()])['per_source']['fixture']
        self.assertEqual(s['source_final_differs_from_curve_endpoint'], 1)
        self.assertAlmostEqual(s['outcome_minus_last_curve_abs']['max'], 0.1)


if __name__ == '__main__':
    unittest.main()
