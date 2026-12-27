"""Synthetic endpoint arithmetic, tie handling and sealed-fusion diagnostics."""
import copy
import json
import math
import statistics
import unittest

from tdmodel.gap_accuracy import analyze


def fixture():
    panels = {p: [p+str(i) for i in range(4)] for p in "AB"}
    inputs, train, validation, dense = {}, {}, {}, {}
    context = {p: dict(architecture="causal temporal MLP mixer", dataset="book "+p, steps=4800, parameters=346880,
                       train_bytes=1048576) for p in panels}
    for panel, ids in panels.items():
        for i, rid in enumerate(ids):
            train[rid] = [3.-.05*q+.03*i for q in range(21)]
            validation[rid] = [3.1-.04*q+.03*i for q in range(21)]
            dense[rid] = validation[rid][-1]+.02
            inputs[rid] = dict(train=train[rid][:5], validation=validation[rid][:5], parameters=346880, steps=4800, train_bytes=1048576,
                               lr=.001+.001*(i//2), schedule="flat" if i%2 == 0 else "cosine")
    forecasts = {name: {} for name in ("gap_ensemble", "gap_masked", "validation_control")}
    for panel, ids in panels.items():
        for i, rid in enumerate(ids):
            forecasts["gap_ensemble"][rid] = dict(validation=validation[rid][-1]+.1, train=train[rid][-1]+.05,
                                                    gap=validation[rid][-1]-train[rid][-1]+.05)
            v = validation[ids[-1-i]][-1]
            forecasts["gap_masked"][rid] = dict(validation=v, train=None, gap=None)
            forecasts["validation_control"][rid] = dict(validation=validation[rid][-1], train=None, gap=None)
    issued = dict(panels=panels, inputs=inputs, context=context, forecasts=forecasts)
    gate = dict(scores=dict(raw={r: .25 for r in inputs}, estimate={r: validation[r][-1]-.1 for r in inputs}), rankings={})
    def z(values):
        mu, sd = statistics.mean(values.values()), statistics.pstdev(values.values())
        return {k: (v-mu)/sd if sd > 1e-12 else 0. for k,v in values.items()}
    for key, name in (("primary", "gap_ensemble"), ("fusion50_gap_masked", "gap_masked")):
        gate["rankings"][key] = {}
        for p, ids in panels.items():
            raw = z({r: gate["scores"]["raw"][r] for r in ids})
            pred = z({r: forecasts[name][r]["validation"] for r in ids})
            gate["rankings"][key][p] = sorted(ids, key=lambda r: (-.5*raw[r]+.5*pred[r], -gate["scores"]["raw"][r], r))
    return issued, gate, train, validation, dense


class GapAccuracyTests(unittest.TestCase):
    def test_endpoint_fields_and_extra_estimate_average(self):
        result = analyze(*fixture())
        numeric = result["methods"]["gap_ensemble"]["all"]
        for stat in ("mae", "bias", "rmse"):
            self.assertAlmostEqual(numeric["validation"][stat], .1)
            self.assertAlmostEqual(numeric["validation_dense"][stat], .08)
            self.assertAlmostEqual(numeric["train"][stat], .05)
            self.assertAlmostEqual(numeric["gap"][stat], .05)
        avg = result["methods"]["average_gap_ensemble"]["all"]
        self.assertAlmostEqual(avg["validation"]["mae"], 0.)
        self.assertIsNone(avg["train"])
        self.assertIsNone(avg["gap"])
        self.assertEqual(result["methods"]["llm_endpoint"]["kind"], "extra_estimate_arm_diagnostic")

    def test_gap_carry_and_true_changes(self):
        result = analyze(*fixture())
        naive = result["methods"]["gap_prefix_carry"]["all"]
        self.assertIsNone(naive["validation"])
        self.assertAlmostEqual(naive["gap"]["bias"], -.16)
        change = result["true_changes"]["all"]
        self.assertAlmostEqual(change["train_change"]["mean"], -.8)
        self.assertAlmostEqual(change["validation_change"]["mean"], -.64)
        self.assertAlmostEqual(change["gap_change"]["mean"], .16)
        self.assertEqual(result["true_changes"]["by"]["width"]["128"]["n"], 8)
        self.assertEqual(result["true_changes"]["by"]["schedule"]["flat"]["n"], 4)
        self.assertEqual(result["true_changes"]["by"]["train_bytes"]["1048576"]["n"], 8)

    def test_high_reuse_sixteen_panel_schema(self):
        base, base_gate, base_train, base_val, base_dense = fixture()
        issued = dict(panels={}, inputs={}, context={}, forecasts={name: {} for name in base["forecasts"]})
        gate = dict(scores={name: {} for name in base_gate["scores"]},
                    rankings={name: {} for name in base_gate["rankings"]})
        train, validation, dense = {}, {}, {}
        rates = (.00167, .00260, .00410, .00640)
        for j in range(8):
            for rep in range(2):
                panel = f"S{j:02d}{rep}"
                rename = {f"A{i}": panel+letter for i, letter in enumerate("abcd")}
                issued["panels"][panel] = list(rename.values())
                count = 346880 if j < 4 else 429312
                train_bytes = 65536 if j % 2 == 0 else 524288
                issued["context"][panel] = dict(architecture="mixer" if j < 4 else "ema", dataset="synthetic book",
                    parameters=count, steps=3200, train_bytes=train_bytes)
                for i, (old, new) in enumerate(rename.items()):
                    issued["inputs"][new] = dict(base["inputs"][old], parameters=count, steps=3200,
                        train_bytes=train_bytes, lr=rates[i], schedule="cosine")
                    train[new], validation[new], dense[new] = base_train[old][:], base_val[old][:], base_dense[old]
                    for name in issued["forecasts"]:
                        issued["forecasts"][name][new] = dict(base["forecasts"][name][old])
                    for name in gate["scores"]:
                        gate["scores"][name][new] = base_gate["scores"][name][old]
                for name in gate["rankings"]:
                    gate["rankings"][name][panel] = [rename[r] for r in base_gate["rankings"][name]["A"]]
        result = analyze(issued, gate, train, validation, dense)
        self.assertEqual(result["population"]["panels"], 16)
        self.assertEqual(result["population"]["runs"], 64)
        groups = result["true_changes"]["by"]
        self.assertEqual(groups["width"]["128"]["n"], 64)
        self.assertEqual(groups["steps"]["3200"]["n"], 64)
        self.assertEqual(groups["schedule"]["cosine"]["n"], 64)
        self.assertEqual({k: v["n"] for k, v in groups["train_bytes"].items()}, {"65536": 32, "524288": 32})
        self.assertEqual({v["n"] for v in groups["lr"].values()}, {16})
        json.dumps(result, allow_nan=False)

    def test_fusion_reproduces_gate_and_keeps_dense_choice_fixed(self):
        args = fixture()
        args[-1]["A0"] = 99.
        result = analyze(*args)
        fusion = result["fusion_masking"]
        self.assertTrue(fusion["rankings_reproduced"])
        self.assertEqual(fusion["aggregate"]["top1_changed"], 2)
        self.assertEqual(fusion["per_panel"]["A"]["primary_rank"][0], "A0")
        self.assertGreater(fusion["per_panel"]["A"]["selected_dense_difference"], 90)
        self.assertLess(fusion["per_panel"]["A"]["selected_fixed_difference"], 0)

    def test_rank_ties_half_credit_and_actual_ties_excluded(self):
        issued, gate, train, validation, dense = fixture()
        # The control does not participate in the locked fusion.
        for rid in issued["inputs"]:
            issued["forecasts"]["validation_control"][rid]["validation"] = 2.
        validation["A1"][-1] = validation["A0"][-1]
        order = analyze(issued, gate, train, validation, dense)["methods"]["validation_control"]["ordering"]
        self.assertEqual(order["eligible_pairs"], 11)
        self.assertEqual(order["actual_ties"], 1)
        self.assertEqual(order["forecast_ties"], 11)
        self.assertEqual(order["pair_weighted_accuracy"], .5)

    def test_validation_and_no_mutation(self):
        args = fixture()
        before = copy.deepcopy(args)
        json.dumps(analyze(*args), allow_nan=False)
        self.assertEqual(args, before)
        args[1]["rankings"]["primary"]["A"].reverse()
        with self.assertRaisesRegex(ValueError, "fusion ranking"):
            analyze(*args)
        args = fixture(); args[2]["A0"][0] += .1
        with self.assertRaisesRegex(ValueError, "prefix"):
            analyze(*args)
        args = fixture(); args[-1]["A0"] = math.nan
        with self.assertRaisesRegex(ValueError, "dense"):
            analyze(*args)
        args = fixture(); del args[2]["A0"]
        with self.assertRaisesRegex(ValueError, "coverage"):
            analyze(*args)


if __name__ == "__main__":
    unittest.main()
