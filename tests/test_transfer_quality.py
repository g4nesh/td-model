"""Synthetic forecast, tied-ranking, interval and prompt-order diagnostics."""
import copy
import json
import math
import unittest

from scripts.transfer_quality import assess


def fixture():
    panels = {p: [p+str(i) for i in range(4)] for p in "AB"}
    truth, visible = {}, {}
    for panel, ids in panels.items():
        for i, rid in enumerate(ids):
            loss = [4.-.05*q+.02*i for q in range(21)]
            truth[rid] = loss
            visible[rid] = dict(lr=.001+(i//2)*.001, schedule="flat" if i % 2 == 0 else "cosine", steps=16000, loss=loss[:5])
    predictions = {"blend_half": {r: [v+.04 for v in y[5:]] for r, y in truth.items()},
                   "time": {r: [v+.1 for v in y[5:]] for r, y in truth.items()}}
    screen = {p: [ids[0], ids[1]] for p, ids in panels.items()}
    selected = {r for ids in screen.values() for r in ids}
    llm = {"qwen_all": {r: [y[-1]+.02, y[-1]+.06] for r, y in truth.items()},
           "qwen_short": {r: [y[-1]+.01, y[-1]+.03] for r, y in truth.items() if r in selected}}
    return dict(panels=panels, visible=visible, predictions=predictions, screen=screen,
                radii={r: .05 for r in truth}), truth, llm


class TransferQualityTests(unittest.TestCase):
    def test_full_and_candidate_matched_metrics_and_intervals(self):
        issued, truth, llm = fixture()
        result = assess(issued, truth, llm)
        stat = result["predictors"]["stat:blend_half"]
        self.assertAlmostEqual(stat["observed_support"]["macro"]["trajectory_mae"], .04)
        self.assertAlmostEqual(stat["observed_support"]["macro"]["endpoint_bias"], .04)
        self.assertIsNone(stat["observed_support"]["pooled_metrics"]["endpoint_rank"])
        short = result["predictors"]["llm:qwen_short"]
        self.assertEqual(short["observed_support"]["runs"], 4)
        self.assertIsNone(short["observed_support"]["full_panel_macro"])
        self.assertIsNone(short["observed_support"]["macro"]["trajectory_mae"])
        self.assertEqual(stat["screen_matched"]["runs"], 4)
        pair = next(r for r in result["matched_comparisons"] if r["left"] == "stat:blend_half" and r["right"] == "llm:qwen_short")
        self.assertEqual(pair["support"], "candidate_matched_subset")
        self.assertAlmostEqual(pair["macro"]["endpoint_mae_gain_left"], -.02)
        self.assertEqual(result["intervals"]["center_method"], "blend_half")
        self.assertEqual(result["intervals"]["macro"]["coverage"], 1.)
        self.assertIsNone(result["intervals"]["nominal_coverage"])

    def test_prompt_orders_are_averaged_and_stability_keeps_reversals(self):
        issued, truth, llm = fixture()
        for panel, ids in issued["panels"].items():
            for i, rid in enumerate(ids):
                llm["qwen_all"][rid] = [1.+i, 4.-i]
        result = assess(issued, truth, llm)
        stability = result["llm_order"]["qwen_all"]["stability"]
        self.assertEqual(stability["strict_reversals"], 12)
        self.assertEqual(stability["macro"]["winner_set_identical"], 0.)
        rank = result["predictors"]["llm:qwen_all"]["observed_support"]["per_panel"]["A"]["metrics"]["endpoint_rank"]
        self.assertEqual(rank["forecast_tied_eligible_pairs"], 6)
        self.assertEqual(rank["accuracy"], .5)
        self.assertEqual(rank["predicted_winner_tie_count"], 4)

    def test_actual_ties_excluded_and_macro_not_silently_dropped(self):
        issued, truth, llm = fixture()
        for rid in issued["panels"]["A"]:
            truth[rid][-1] = 3.
        result = assess(issued, truth, llm)
        rank = result["predictors"]["stat:blend_half"]["observed_support"]["macro"]["endpoint_rank"]
        self.assertEqual(rank["actual_tied_pairs"], 6)
        self.assertEqual(rank["defined_panels"], 1)
        self.assertIsNone(rank["accuracy"])
        self.assertEqual(rank["pair_weighted_accuracy"], 1.)

    def test_matched_schedule_contrasts_and_ambiguity(self):
        issued, truth, llm = fixture()
        result = assess(issued, truth, llm)
        difference = result["schedule_differences"]
        self.assertEqual(len(difference["per_panel"]["A"]["pairs"]), 2)
        stats = difference["per_panel"]["A"]["predictors"]["stat:blend_half"]
        self.assertAlmostEqual(stats["endpoint_difference_mae"], 0.)
        self.assertEqual(stats["sign_accuracy"], 1.)
        short = difference["per_panel"]["A"]["predictors"]["llm:qwen_short"]
        self.assertEqual(short["pairs"], 1)
        self.assertEqual(short["missing_pairs"], 1)
        issued["visible"]["A2"]["lr"] = .001
        bad = assess(issued, truth, llm)["schedule_differences"]["per_panel"]["A"]
        self.assertEqual(bad["pairs"], [])
        self.assertEqual(len(bad["unmatched_groups"]), 2)

    def test_literal_ppl_and_truth_suffix_is_not_a_prefix(self):
        issued, truth, llm = fixture()
        issued["predictions"]["time"] = {r: [v+.05 for v in y[5:]] for r, y in truth.items()}
        before = copy.deepcopy((issued, truth, llm))
        result = assess(issued, truth, llm)
        metrics = result["predictors"]["stat:time"]["observed_support"]["macro"]
        self.assertEqual(metrics["endpoint_ppl_5pct_fraction"], 0.)
        self.assertAlmostEqual(metrics["endpoint_relative_ppl_error_mean"], math.expm1(.05))
        self.assertEqual((issued, truth, llm), before)
        json.dumps(result, allow_nan=False)

    def test_interval_boundary_and_ppl_overflow_remain_explicit(self):
        issued, truth, llm = fixture()
        issued["radii"] = {rid: .125 for rid in truth}
        issued["predictions"]["blend_half"] = {rid: [v+.125 for v in y[5:]] for rid, y in truth.items()}
        llm["qwen_all"]["A0"] = [1000., 1000.]
        result = assess(issued, truth, llm)
        self.assertEqual(result["intervals"]["macro"]["coverage"], 1.)
        row = result["predictors"]["llm:qwen_all"]["observed_support"]["per_panel"]["A"]["metrics"]
        self.assertEqual(row["endpoint_relative_ppl_overflow_count"], 1)
        self.assertIsNone(row["endpoint_relative_ppl_error_mean"])
        self.assertIsNotNone(row["endpoint_mae"])
        json.dumps(result, allow_nan=False)

    def test_rejects_mismatched_prefix_missing_coverage_and_nonfinite(self):
        cases = [
            (lambda i,t,l: i["visible"]["A0"]["loss"].__setitem__(0, 9.), "prefix"),
            (lambda i,t,l: i["predictions"]["time"].pop("A0"), "cover all"),
            (lambda i,t,l: l["qwen_short"].update(A2=[1., 2.]), "LLM coverage"),
            (lambda i,t,l: l["qwen_all"]["A0"].__setitem__(0, float("nan")), "finite"),
            (lambda i,t,l: i["radii"].update(A0=-1.), "radius"),
            (lambda i,t,l: i["predictions"].pop("blend_half"), "blend_half"),
        ]
        for change, message in cases:
            args = fixture()
            change(*args)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                assess(*args)


if __name__ == "__main__":
    unittest.main()
