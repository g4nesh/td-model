"""Exact, synthetic accuracy/selection arithmetic and input-boundary checks."""
import copy
import itertools
import json
import math
import unittest

from tdmodel.simulation_metrics import evaluate


class SimulationMetricsTests(unittest.TestCase):
    def setUp(self):
        self.panels = {"a": ["a0", "a1", "a2", "a3"], "b": ["b0", "b1", "b2"]}
        self.truth = {rid: [float(i)]*16 for ids in self.panels.values() for i, rid in enumerate(ids)}
        self.pred = {"full": {rid: [v+.04 for v in values] for rid, values in self.truth.items()}}
        self.short = {"policy": {"a": ["a2", "a0"], "b": ["b1", "b2"]}}

    def result(self, **kwargs):
        return evaluate(kwargs.get("panels", self.panels), kwargs.get("truth", self.truth),
                        kwargs.get("predictions", self.pred), kwargs.get("shortlists", self.short), k=kwargs.get("k", 2))

    def test_accuracy_bias_literal_perplexity_and_independent_policy(self):
        result = self.result()
        metrics = result["methods"]["full"]["aggregate"]["pooled_observed_runs"]
        self.assertAlmostEqual(metrics["endpoint_mae"], .04)
        self.assertAlmostEqual(metrics["suffix_bias"], .04)
        self.assertEqual(metrics["suffix_all_ppl_5pct_count"], 7)
        self.assertEqual(result["policies"]["policy"]["macro"]["best_regret"], .5)
        self.assertEqual(result["policies"]["policy"]["macro"]["top1_regret"], 1.5)
        self.assertEqual(result["policies"]["policy"]["macro"]["winner_recall"], .5)
        # +.05 nats misses literal +5% PPL; -.05 nats is inside -5% PPL.
        pred = {"plus": {r: [v+.05 for v in y] for r, y in self.truth.items()},
                "minus": {r: [v-.05 for v in y] for r, y in self.truth.items()}}
        output = self.result(predictions=pred)
        self.assertEqual(output["methods"]["plus"]["aggregate"]["pooled_observed_runs"]["endpoint_ppl_5pct_count"], 0)
        self.assertEqual(output["methods"]["minus"]["aggregate"]["pooled_observed_runs"]["endpoint_ppl_5pct_count"], 7)

    def test_endpoint_subset_and_wholly_missing_panel_are_explicit(self):
        result = self.result(predictions={"frontier": {"a0": [.3], "a2": [1.8]}})
        method = result["methods"]["frontier"]
        self.assertEqual(method["forecast_kind"], "endpoint_only")
        self.assertEqual(method["coverage"]["forecast_runs"], 2)
        self.assertEqual(method["per_panel"]["b"]["coverage"], "none")
        self.assertIsNone(method["per_panel"]["b"]["metrics"])
        self.assertIsNone(method["aggregate"]["macro_complete_support"])
        self.assertIsNone(method["aggregate"]["pooled_observed_runs"]["suffix_mae"])
        self.assertAlmostEqual(method["aggregate"]["pooled_observed_runs"]["endpoint_mae"], .25)
        self.assertEqual(method["coverage"]["missing_run_ids"], ["a1", "a3", "b0", "b1", "b2"])

    def test_endpoint_means_final_query_and_suffix_hit_requires_every_query(self):
        truth = {rid: list(range(16)) for rid in self.truth}
        predictions = {"end": {rid: [15.] for rid in truth},
                       "curve": {rid: [2.]+list(range(1, 16)) for rid in truth}}
        methods = self.result(truth=truth, predictions=predictions)["methods"]
        endpoint = methods["end"]["aggregate"]["pooled_observed_runs"]
        curve = methods["curve"]["aggregate"]["pooled_observed_runs"]
        self.assertEqual(endpoint["endpoint_mae"], 0.)
        self.assertIsNone(endpoint["suffix_all_ppl_5pct_fraction"])
        self.assertEqual(curve["endpoint_mae"], 0.)
        self.assertEqual(curve["suffix_mae"], .125)
        self.assertEqual(curve["endpoint_ppl_5pct_fraction"], 1.)
        self.assertEqual(curve["suffix_all_ppl_5pct_fraction"], 0.)
        self.assertEqual(curve["suffix_point_ppl_5pct_fraction"], 15/16)

    def test_exact_random_matches_enumeration_including_ties(self):
        for losses in ([0., 1., 2., 4.], [1., 1., 2., 4.], [3., 3., 3., 3.]):
            ids = [str(i) for i in range(len(losses))]
            truth = {rid: [losses[i]]*16 for i, rid in enumerate(ids)}
            for k in (1, 2, 4):
                r = evaluate({"p": ids}, truth, {}, {}, k=k)["random_baseline"]["per_panel"]["p"]
                subsets = list(itertools.combinations(range(len(losses)), k))
                expected = sum(min(losses[i] for i in s)-min(losses) for s in subsets)/len(subsets)
                recall = sum(any(losses[i] == min(losses) for i in s) for s in subsets)/len(subsets)
                self.assertAlmostEqual(r["best_regret"], expected)
                self.assertAlmostEqual(r["winner_recall"], recall)
                self.assertEqual(r["unordered_k_subsets"], len(subsets))
                self.assertEqual(r["top1_regret"], sum(losses)/len(losses)-min(losses))

    def test_tied_winner_recall_and_costs(self):
        truth = copy.deepcopy(self.truth)
        truth["a1"] = truth["a0"].copy()
        r = self.result(truth=truth)
        panel = r["policies"]["policy"]["per_panel"]["a"]
        self.assertEqual(panel["winner_recall"], 1.)
        self.assertEqual(panel["winner_fraction"], .5)
        cost = r["conceptual_equal_cost"]["per_panel"]["a"]
        self.assertEqual(cost["selected_full_runs_fraction"], .5)
        self.assertAlmostEqual(cost["all_prefix_then_selected_suffix_fraction"], .6)
        self.assertAlmostEqual(cost["all_prefix_then_top1_suffix_fraction"], .4)

    def test_macro_is_panel_balanced_and_inputs_unmodified(self):
        pred = {"m": {rid: [v+(1 if rid.startswith("a") else 0) for v in y] for rid, y in self.truth.items()}}
        before = copy.deepcopy((self.panels, self.truth, pred, self.short))
        result = self.result(predictions=pred)
        aggregate = result["methods"]["m"]["aggregate"]
        self.assertEqual(aggregate["macro_complete_support"]["suffix_mae"], .5)
        self.assertAlmostEqual(aggregate["pooled_observed_runs"]["suffix_mae"], 4/7)
        self.assertEqual((self.panels, self.truth, pred, self.short), before)
        json.dumps(result, allow_nan=False)

    def test_validation_no_silent_missing_or_mixed_shapes(self):
        cases = []
        p = copy.deepcopy(self.pred); p["full"]["a0"] = [0.]; cases.append((dict(predictions=p), "Mixed"))
        p = copy.deepcopy(self.pred); p["full"]["a0"][0] = math.nan; cases.append((dict(predictions=p), "finite"))
        p = copy.deepcopy(self.pred); p["full"]["extra"] = [0.]*16; cases.append((dict(predictions=p), "Unknown"))
        t = copy.deepcopy(self.truth); del t["b0"]; cases.append((dict(truth=t), "exactly cover"))
        s = copy.deepcopy(self.short); del s["policy"]["b"]; cases.append((dict(shortlists=s), "every panel"))
        s = copy.deepcopy(self.short); s["policy"]["a"] = ["a0", "a0"]; cases.append((dict(shortlists=s), "distinct"))
        s = copy.deepcopy(self.short); s["policy"]["a"] = ["b0", "a0"]; cases.append((dict(shortlists=s), "panel members"))
        p = copy.deepcopy(self.panels); p["b"][0] = "a0"; cases.append((dict(panels=p), "disjoint"))
        cases.append((dict(k=True), "positive integer"))
        cases.append((dict(k=4), "Invalid panel"))
        for kwargs, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.result(**kwargs)


if __name__ == "__main__":
    unittest.main()
