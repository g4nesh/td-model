"""Deterministic controls behind the manuscript. No model weights or GPU needed."""
from copy import deepcopy
import unittest

from paper.pilot import analyze, read, swap


class ManuscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = analyze()

    def test_matching_no_prefix_control_is_invariant(self):
        for method in ("exposure", "reversal_metadata"):
            policy = self.replay["swap"][method]
            for k in ("k1", "k2"):
                for replacement in ("other_seed", "other_book"):
                    self.assertEqual(policy[replacement][k]["changed"], 0)
                    self.assertEqual(policy[replacement][k]["regret"], policy["actual"][k]["regret"])

    def test_union_and_split_choices(self):
        results = self.replay["crossed"]
        self.assertEqual(len(results), 9)
        self.assertEqual(results["AB"]["k2"]["kept"], 31)
        self.assertEqual(results["UU"]["k2"]["kept"], 27)
        self.assertLess(results["UU"]["k1"]["regret"], results["AB"]["k1"]["regret"])
        self.assertGreater(results["UU"]["k2"]["regret"], results["AB"]["k2"]["regret"])
        for method in ("AA", "BB", "UU"):
            self.assertEqual(len(self.replay["predictions"][method]), 128)

    def test_matched_reassignment(self):
        policy = self.replay["swap"]["reversal_split"]
        self.assertEqual(policy["other_seed"]["k2"]["changed"], 0)
        self.assertEqual(policy["other_seed"]["k1"]["changed"], 10)
        for donor in ("other_book_0", "other_book_1"):
            self.assertEqual(policy[donor]["k2"]["changed"], 8)
            self.assertEqual(policy[donor]["k2"]["kept"], 31)

    def test_swap_requires_matching_recipes(self):
        plan = deepcopy(read("plan"))
        plan["rows"]["R050a"]["steps"] *= 2
        with self.assertRaises(AssertionError):
            swap(plan, read("trajectories"), self.replay["rankings"]["AB"])
