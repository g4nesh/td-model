from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import tempfile
import unittest

from tdmodel.forecasting_data import COHORT_METRICS, feature_row, load_cohorts, materialize


def record(run='one', group='one', source='ncpl-marin'):
    return {
        'schema_version': 1, 'run_id': run, 'group_id': group, 'parent_run_id': None,
        'experiment_type': 'pretraining', 'recipe_family': 'adamw',
        'source': {'name': source, 'url': 'https://example.test/data', 'revision': 'fixture',
                   'artifact_sha256': 'a' * 64, 'license': 'fixture'},
        'dataset': {'name': 'fixture', 'tokenizer': 'fixture', 'version': 'fixture'},
        'model': {'family': 'transformer', 'parameter_count': 1000, 'layers': 2},
        'recipe': {'optimizer': 'adamw', 'learning_rate': .001, 'seed': 1,
                   'training_tokens_billions': .001},
        'metric': dict(COHORT_METRICS[source]), 'budget': {'axis': 'steps', 'planned': None},
        'curve': [{'step': step, 'value': value}
                  for step, value in [(0, 5), (2, 4.5), (5, 4), (10, 3.5), (30, 3), (100, 2)]],
        'outcome': {'status': 'unknown', 'value': 1.99},
        'provenance': {'kind': 'measured', 'checkpoint_state': 'none'}, 'metadata': {},
    }


class ForecastingDataTests(unittest.TestCase):
    def load(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'records.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            return load_cohorts(path)

    def test_all_queries_use_same_context_and_curve_endpoint(self):
        case = materialize(record(), .1, [.15, .2, .3, .8])
        self.assertEqual(case.query_steps, (30., 100.))
        self.assertEqual(case.truth, (3., 2.))
        self.assertEqual(case.cutoff, 10)
        first = feature_row(case, 30)
        second = feature_row(case, 100)
        self.assertEqual({k: v for k, v in first.items() if k.startswith('prefix.')},
                         {k: v for k, v in second.items() if k.startswith('prefix.')})
        self.assertEqual(first['prefix.last'], 3.5)

    def test_future_values_and_removed_future_do_not_change_visible_features(self):
        original = record()
        changed = deepcopy(original)
        for p in changed['curve']:
            if p['step'] > 10:
                p['value'] = 1000 + p['step']
        changed['outcome']['value'] = -900
        stripped = deepcopy(original)
        stripped['curve'] = [p for p in stripped['curve'] if p['step'] <= 10]
        stripped['outcome']['value'] = None
        cases = [materialize(r, .1, [.5, 1], horizon=100) for r in (original, changed, stripped)]
        self.assertEqual(len({c.prefix_sha256 for c in cases}), 1)
        self.assertEqual(feature_row(cases[0], 100), feature_row(cases[1], 100))
        self.assertEqual(feature_row(cases[0], 100), feature_row(cases[2], 100))
        self.assertEqual(cases[2].query_steps, ())

    def test_zero_prefix_hides_initialization_and_positive_missing_returns_none(self):
        r = record()
        zero = materialize(r, 0, [.5, 1])
        self.assertEqual(zero.prefix, ())
        self.assertNotIn('prefix.last', feature_row(zero, 100))
        r['curve'] = [p for p in r['curve'] if p['step'] >= 30]
        self.assertIsNone(materialize(r, .1, [.5, 1]))
        self.assertIsNotNone(materialize(r, 0, [.5, 1]))

    def test_immutable_snapshot_and_allowlisted_configuration(self):
        r = record()
        r['recipe']['final_loss'] = 1.23
        r['recipe']['run_id'] = 'outcome-encoding-id'
        case = materialize(r, .1, [1])
        before = feature_row(case, 100)
        r['curve'][0]['value'] = -100
        r['recipe']['learning_rate'] = 100
        self.assertEqual(before, feature_row(case, 100))
        self.assertNotIn('recipe.final_loss', before)
        self.assertNotIn('recipe.seed', before)
        with self.assertRaises(FrozenInstanceError):
            case.cutoff = 40

    def test_seed_budget_lineage_and_shared_prefix_connections(self):
        a = record('a', 'group-a')
        b = record('b', 'group-b')
        b['recipe']['seed'] = 9
        b['recipe']['training_tokens_billions'] = 2
        b['curve'] = [{'step': p['step'] * 2, 'value': p['value'] + .1} for p in b['curve']]
        c = record('c', 'group-c')
        c['recipe']['learning_rate'] = .002
        d = record('d', 'group-d')
        d['recipe']['learning_rate'] = .003
        d['parent_run_id'] = 'c'
        d['curve'] = [{'step': p['step'], 'value': p['value'] + .3} for p in d['curve']]
        rows = [a, b, c, d]
        snapshot = deepcopy(rows)
        loaded = self.load(rows)
        self.assertEqual(rows, snapshot)
        self.assertEqual(len({r['group_id'] for r in loaded['ncpl-marin']}), 1)
        self.assertEqual(loaded.diagnostics['cross_group_five_point_signatures'], 1)
        self.assertEqual(loaded.diagnostics['components_before_prefix_join'], 2)
        self.assertEqual(loaded.diagnostics['components_after_prefix_join'], 1)
        reverse = self.load(list(reversed(rows)))
        self.assertEqual([r['group_id'] for r in loaded['ncpl-marin']],
                         [r['group_id'] for r in reverse['ncpl-marin']])

    def test_sources_separate_and_exclusions_counted(self):
        rows = [record(), record(source='ncpl-steplaw'), record('failed')]
        rows[-1]['outcome']['status'] = 'failed'
        wrong = record('wrong')
        wrong['metric']['name'] = 'other_loss'
        rows.append(wrong)
        loaded = self.load(rows)
        self.assertEqual(len(loaded['ncpl-marin']), 1)
        self.assertEqual(len(loaded['ncpl-steplaw']), 1)
        self.assertNotEqual(loaded['ncpl-marin'][0]['group_id'], loaded['ncpl-steplaw'][0]['group_id'])
        self.assertEqual(loaded.diagnostics['excluded_records_by_reason']['ncpl-marin:failed'], 1)
        self.assertEqual(loaded.diagnostics['excluded_records_by_reason']['ncpl-marin:incompatible_metric_or_axis'], 1)

    def test_cutoff_decimal_floor_and_invalid_queries(self):
        case = materialize(record(), .29, [1])
        self.assertEqual(case.cutoff, 29)
        with self.assertRaises(ValueError):
            feature_row(case, 29)
        with self.assertRaises(ValueError):
            materialize(record(), .1, [float('nan')])
        with self.assertRaises(ValueError):
            materialize(record(), 1, [1])


if __name__ == '__main__':
    unittest.main()
