"""Cost and inference checks for the paired, held-out comparison."""
import itertools
from statistics import mean
import unittest

from scripts import agent_results as results, agent_search as s
from tests.test_agent_search import records, response, IO, DATASET


class ResultsTests(unittest.TestCase):
    def test_exact_random_control(self):
        values = [4., 2., 1.1, 5., 1.]
        for k in range(1, 6):
            target = mean(min(x)-min(values) for x in itertools.combinations(values, k))
            self.assertAlmostEqual(results.uniform_random_regret(values, k), target)

    def test_pairing_and_uncertainty(self):
        a = [dict(dataset=str(i), test=2., usd=.21) for i in range(8)]
        b = [dict(x, test=2.01) for x in a]
        diff = results.paired(a, b)
        self.assertAlmostEqual(diff["delta"], -.01)
        self.assertEqual(diff["wins"], 8)
        self.assertEqual(diff["bootstrap95"], [diff["delta"]]*2)
        with self.assertRaisesRegex(ValueError, "pairs"):
            results.paired(a, b[::-1])

    def test_decision_boundary(self):
        reference = [dict(dataset=str(i), test=2., usd=.1) for i in range(8)]
        for delta, passed in [(.009, True), (.011, False)]:
            primary = [dict(x, test=x["test"] + (-.006 if i < 6 else delta))
                       for i, x in enumerate(reference)]
            entries = {"qwen": reference, "high_recipe": reference, s.PRIMARY: primary}
            summary = {s.PRIMARY: dict(paired={k: results.paired(primary, reference)
                                             for k in ("qwen", "high_recipe")})}
            decision = results.decision(entries, summary)
            self.assertEqual(decision["joint_wins"], 6)
            self.assertEqual(decision["passed"], passed)

    def test_cap_and_separate_token_universes(self):
        data = records()
        raw = s.run_policy(DATASET, "qwen", data, None, response, IO)
        deploy = dict(test=1.65, deploy_s=42.5)
        for cap in s.CAPS:
            r = results.measure("qwen", raw, cap, data, deploy)
            self.assertEqual(r["input_tokens"], r["calls"]*320)
            self.assertEqual(r["output_tokens"], r["rounds"]*11)
            self.assertEqual(r["all_train_targets"], r["targets"]+s.FULL)
            self.assertLessEqual(r["search_s"], cap)
            self.assertAlmostEqual(r["usd"], (r["search_s"]+42.5)*4.39/7200)
        self.assertEqual(r["all_train_targets"], 13*s.FULL)
        raw["rounds"][-1]["targets"] -= 1
        with self.assertRaisesRegex(ValueError, "Cost or choice drift"):
            results.measure("qwen", raw, 600, data, deploy)
