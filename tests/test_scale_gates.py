import unittest

from scripts.scale_gates import assess


class GateTests(unittest.TestCase):
    def test_admit_and_discard(self):
        r = assess([1, 2, 3, 4], [60, 20, 100, 20])
        self.assertEqual((r['pair_hit'], r['final_hit']), (1, 0))
        self.assertEqual((r['gate1_regret'], r['gate2_regret']), (0, 2))
        r = assess([1, 2, 3, 4], [20, 60, 100, 20])
        self.assertEqual((r['gate1_regret'], r['gate2_regret']), (1, 1))

    def test_full_pair_and_ties(self):
        r = assess([1, 2, 3, 1], [0, 100, 0, 100])
        self.assertEqual((r['pair_hit'], r['final_hit'], r['panel_regret']), (1, 1, 0))
        with self.assertRaises(ValueError):
            assess([1, 2, 3, 4], [20, 20, 100, 100])
