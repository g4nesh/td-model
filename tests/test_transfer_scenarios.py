import unittest
from pathlib import Path
from scripts.transfer_scenarios import optimize, propose, read, slots


class JointScenarios(unittest.TestCase):
    def test_joint_errors_are_not_independent(self):
        ids=list("abcdef")
        rows=[{i:float(i!=winner) for i in ids} for winner in "abab"]
        r=optimize(ids,rows)
        self.assertEqual(len(r["subsets"]),63)
        self.assertEqual(r["decisions"]["scenario_cover"],["a","b"])
        self.assertEqual(r["decisions"]["scenario_score"],["a","b"])
        self.assertEqual(r["decisions"]["scenario_pair"],["a","b"])
        with self.assertRaises(ValueError):
            optimize(ids,rows[:3])
        with self.assertRaises(ValueError):
            slots(ids,{i:dict(lr=.1,schedule="cosine") for i in ids})

    def test_separate_freeze(self):
        root=Path("reports/transfer-cost-2026-12-27")
        seal=read(root/"scenarios.json")
        self.assertEqual({**propose(root),"created":seal["created"]},seal)
