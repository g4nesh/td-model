import math
import unittest

from scripts.architecture_pairs import first_crossing, pair_limits, rank_agreement


class PairLimitTests(unittest.TestCase):
    def test_first_crossing_with_censoring_and_rebound(self):
        steps = [80, 120, 160]
        self.assertAlmostEqual(first_crossing(steps, [3.1, 2.7, 3.4]), 90.)
        self.assertIsNone(first_crossing(steps, [2.9, 3.1, 2.5]))
        self.assertIsNone(first_crossing(steps, [3.3, 3.2, 3.1]))

    def test_rank_uses_same_future_window_across_cutoffs(self):
        def row(last, future):
            return dict(prefix_steps=[40], prefix=[last], future_steps=list(range(80, 801, 40)), future=future)
        data = [[row(2., [1.] * 19), row(1., [1., 2., 2.] + [2.] * 15 + [0.])]]
        result = rank_agreement(data)
        self.assertEqual(result["40"]["agreements_from_25pct"], 1)
        self.assertEqual(result["80"]["ties_from_25pct"], 16)
        self.assertEqual(result["120"]["agreements_from_25pct"], 15)
        self.assertEqual(result["120"]["agreements_at_35pct"], 1)
        self.assertEqual(result["160"]["agreements_at_endpoint"], 0)

    def test_disjoint_early_intervals_but_compatible_endpoints(self):
        result = pair_limits([[[2., 2.], [2.12, 2.06]]], [[[2.07, 2.1]] * 2])
        self.assertEqual(result["pairs_incompatible_at_any_query"], 1)
        self.assertEqual(result["pairs_incompatible_at_endpoint"], 0)
        self.assertAlmostEqual(result["observed_shared_mae_minimum"], .045)
        self.assertAlmostEqual(result["excess_above_shared_minimum"], .02)

    def test_asymmetric_percentage_threshold(self):
        gap = math.log(1.05 / .95)
        for offset, count in [(-.00001, 0), (.00001, 1)]:
            result = pair_limits([[[0.], [gap + offset]]], [[[0.], [0.]]])
            self.assertEqual(result["pairs_incompatible_at_endpoint"], count)

    def test_reject_seed_dependent_or_missing_forecasts(self):
        for pred in ([[[1.], [1.01]]], [[[1.]]], [[[float("nan")], [1.]]]):
            with self.assertRaises(ValueError):
                pair_limits([[[1.], [1.]]], pred)
