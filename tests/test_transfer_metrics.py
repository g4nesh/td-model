"""Synthetic exact arithmetic, frontier, accounting and zero-reference tests."""
import copy
import itertools
import json
import math
import unittest

from tdmodel.transfer_metrics import evaluate


def fixture():
    panels = {"A": ["a", "b", "c"], "B": ["d", "e", "f"]}
    truth = {"a": 1., "b": 2., "c": 3., "d": 2., "e": 2., "f": 4.}
    choices = {"full": {p: list(ids) for p, ids in panels.items()},
               "small": {"A": ["b", "a"], "B": ["f", "e"]},
               "qwen_all": {"A": ["b"], "B": ["d"]}}
    costs = {m: {p: dict(updates=u, gpu_s=float(g), input_tokens=t, output_tokens=t//2, training_tokens=u*8)
                  for p in panels} for m, u, g, t in (("full", 300, 120, 0), ("small", 200, 80, 20), ("qwen_all", 100, 60, 100))}
    return panels, truth, choices, costs


class TransferMetricsTests(unittest.TestCase):
    def test_quality_cost_dollars_and_primary_formula(self):
        result = evaluate(*fixture())
        a = result["policies"]["small"]["per_panel"]["A"]
        self.assertEqual(a["quality"]["best_regret_nats"], 0.)
        self.assertEqual(a["quality"]["top1_regret_nats"], 1.)
        self.assertAlmostEqual(a["quality"]["top1_relative_ppl_excess"], math.e-1)
        self.assertEqual(a["quality"]["winner_retention"], 1.)
        self.assertEqual(a["cost"]["llm_tokens"], 30)
        self.assertEqual(a["cost"]["combined_tokens"], 1630)
        self.assertAlmostEqual(a["cost"]["illustrative_gpu_usd"], 80*2.195/3600)
        self.assertAlmostEqual(a["savings_vs_full"]["gpu_s"]["fraction"], 1/3)
        self.assertAlmostEqual(a["tradeoff_scores"]["primary"]["value"], .3*80/120+.1*30/150)
        self.assertTrue(result["dollar_scenario"]["illustrative"])
        self.assertEqual(result["dollar_scenario"]["local_llm_token_charge_usd"], 0.)

    def test_exact_random_same_k_matches_enumeration_and_transformed_mean(self):
        panels, truth, choices, cost = fixture()
        result = evaluate(panels, truth, choices, cost)
        for policy, groups in choices.items():
            for panel, selected in groups.items():
                values = [truth[r] for r in panels[panel]]
                samples = list(itertools.combinations(values, len(selected)))
                regrets = [min(s)-min(values) for s in samples]
                random = result["policies"][policy]["per_panel"][panel]["random_same_k"]
                self.assertAlmostEqual(random["best_regret_nats"], sum(regrets)/len(regrets))
                self.assertAlmostEqual(random["best_relative_ppl_excess"], sum(math.expm1(r) for r in regrets)/len(regrets))
                self.assertAlmostEqual(random["winner_retention"], sum(r == 0 for r in regrets)/len(regrets))
        r = result["policies"]["qwen_all"]["per_panel"]["A"]["random_same_k"]
        self.assertNotAlmostEqual(r["best_relative_ppl_excess"], math.expm1(r["best_regret_nats"]))

    def test_pareto_ties_and_extra_token_dimension(self):
        panels, truth, choices, cost = fixture()
        choices["clone"] = copy.deepcopy(choices["small"])
        cost["clone"] = copy.deepcopy(cost["small"])
        result = evaluate(panels, truth, choices, cost)
        fronts = result["pareto"]["per_panel"]["A"]
        self.assertIn("full", fronts["quality_gpu"]["dominated_by"])
        self.assertIn("small", fronts["quality_gpu"]["dominated_by"]["full"])
        self.assertIn("small", fronts["quality_gpu"]["frontier"])
        self.assertIn("clone", fronts["quality_gpu"]["frontier"])
        self.assertIn("full", fronts["quality_gpu_llm_tokens"]["frontier"])

    def test_zero_references_are_explicit_and_zero_weight_ignored(self):
        panels, truth, choices, cost = fixture()
        truth = {rid: 2. for rid in truth}
        for groups in cost.values():
            for row in groups.values():
                row["gpu_s"] = 0.
        for row in cost["qwen_all"].values():
            row["input_tokens"] = row["output_tokens"] = 0
        result = evaluate(panels, truth, choices, cost)
        small = result["policies"]["small"]["per_panel"]["A"]
        self.assertEqual(small["normalized_components"]["regret"]["status"], "both_zero")
        self.assertEqual(small["savings_vs_full"]["gpu_s"]["fraction"], 0.)
        self.assertIsNone(small["tradeoff_scores"]["primary"]["value"])
        self.assertEqual(small["tradeoff_scores"]["primary"]["undefined_components"], ["llm_tokens"])
        self.assertEqual(small["tradeoff_scores"]["no_separate_token_weight"]["value"], 0.)
        self.assertIsNone(result["policies"]["small"]["macro"]["tradeoff_scores"]["primary"]["value"])
        cost["small"]["A"]["gpu_s"] = 1.
        small = evaluate(panels, truth, choices, cost)["policies"]["small"]["per_panel"]["A"]
        self.assertEqual(small["normalized_components"]["gpu_s"]["status"], "positive_over_zero")

    def test_macro_savings_differs_from_total_and_inputs_unchanged(self):
        args = list(fixture())
        args[3]["full"]["B"]["gpu_s"] = 240.
        args[3]["small"]["B"]["gpu_s"] = 240.
        before = copy.deepcopy(args)
        result = evaluate(*args)
        self.assertEqual(args, before)
        small = result["policies"]["small"]
        self.assertAlmostEqual(small["macro"]["savings_vs_full"]["gpu_s"], (1/3)/2)
        self.assertAlmostEqual(small["total_savings_vs_full"]["gpu_s"]["fraction"], 1-320/360)
        self.assertEqual(small["totals"]["training_tokens"], 3200)
        json.dumps(result, allow_nan=False)

    def test_cost_only_qwen_reference_and_ppl_overflow(self):
        panels, truth, choices, cost = fixture()
        del choices["qwen_all"]
        truth["b"] = 1001.
        result = evaluate(panels, truth, choices, cost)
        self.assertTrue(result["normalization_references"]["token_cost_only_reference"])
        a = result["policies"]["small"]["per_panel"]["A"]
        self.assertEqual(a["quality"]["top1_regret_nats"], 1000.)
        self.assertIsNone(a["quality"]["top1_relative_ppl_excess"])
        self.assertTrue(a["relative_ppl_overflow"])
        json.dumps(result, allow_nan=False)

    def test_input_validation(self):
        mutations = [
            (lambda p,t,c,x: t.update(a=float("nan")), "finite"),
            (lambda p,t,c,x: t.pop("a"), "exactly cover"),
            (lambda p,t,c,x: c["small"].update(A=["a", "a"]), "Invalid finalists"),
            (lambda p,t,c,x: c["full"].update(A=["a"]), "every panel member"),
            (lambda p,t,c,x: x["small"]["A"].update(gpu_s=-1.), "nonnegative"),
            (lambda p,t,c,x: x["small"]["A"].update(updates=True), "integers"),
            (lambda p,t,c,x: x.pop("qwen_all"), "qwen_all"),
            (lambda p,t,c,x: x["small"].pop("B"), "every panel"),
            (lambda p,t,c,x: p["B"].append("a"), "disjoint"),
        ]
        for mutate, message in mutations:
            args = fixture()
            mutate(*args)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate(*args)


if __name__ == "__main__":
    unittest.main()
