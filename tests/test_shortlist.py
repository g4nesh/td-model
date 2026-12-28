"""Exercise the public shortlist interface and its training-work estimates."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import shortlist
from tdmodel import gap_forecast, portfolio_trajectory as curves, rate_portfolio as rates


class ShortlistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = shortlist.fit()

    def test_demo_exposes_only_prefixes(self):
        panel = shortlist.example()
        self.assertEqual(len(panel), 4)
        for x in panel.values():
            self.assertEqual(set(x), gap_forecast.INPUT_KEYS)
            self.assertEqual((len(x["train"]), len(x["validation"])), (5, 5))
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "demo hash mismatch"):
                shortlist.example()

    def test_reusable_model_has_no_inference_io_or_mutation(self):
        panel = shortlist.example()
        model = json.loads(json.dumps(self.model, sort_keys=True))
        before = deepcopy((model, panel))
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Inference I/O")):
            r = shortlist.predict(model, panel)
        self.assertEqual((model, panel), before)
        self.assertEqual(r["ranking"], rates.predict(model["rates"], panel)["rp_local"])
        self.assertEqual(r["recommended"], r["ranking"][:2])
        self.assertEqual(r["future_percent"], list(range(25, 101, 5)))
        for i, f in r["forecasts"].items():
            self.assertEqual(f["future"], curves.predict(model["curves"], panel[i])[curves.PRIMARY])
            self.assertEqual(f["observed"], panel[i]["validation"][-1])
            self.assertEqual(f["future"][-1], f["final"])
            self.assertEqual((len(f["lower"]), len(f["upper"])), (16, 16))
            self.assertTrue(all(a <= b <= c for a, b, c in zip(f["lower"], f["future"], f["upper"])))
        self.assertIn("in-sample", " ".join(r["caveats"]))

    def test_cost_and_static_counterfactual(self):
        panel = shortlist.example()
        budget = shortlist.predict(self.model, panel)["budget"]
        self.assertEqual(budget["fraction"], .6)
        self.assertEqual(budget["targets"], dict(prefix=1048576, remaining=2097152, total=3145728,
                                                 exhaustive=5242880))
        self.assertIsNone(budget["projected_usd"])
        out = shortlist.predict(self.model, panel, policy="rp_fixed_23", finish=1, usd_per_million_targets=2.5)
        self.assertEqual(out["recommended"], ["R000c"])
        b = out["budget"]
        self.assertEqual(b["fraction"], .4)
        self.assertEqual(b["targets"]["direct_before_training"], 1310720)
        self.assertAlmostEqual(b["projected_usd"]["total"], 5.24288)
        self.assertAlmostEqual(b["projected_usd"]["remaining"], 2.62144)

    def test_explicit_endpoint_and_early_ranking(self):
        panel = shortlist.example()
        panel["R000a"]["validation"][-1] = 1.5
        early = shortlist.predict(self.model, panel, policy="early", finish=1)
        self.assertEqual(early["recommended"], ["R000a"])
        direct = shortlist.predict(self.model, panel, policy="traj_blend")
        self.assertEqual(direct["ranking"], sorted(panel, key=lambda i: direct["forecasts"][i]["final"]))

    def test_full_transfer_parity_without_any_outcome_inputs(self):
        root = Path(__file__).resolve().parents[1] / "reports/portfolio-2026-12-27"
        count = 0
        for series in "CDEF":
            issued = json.loads((root/series/"issued.json").read_text())
            ranks = json.loads((root/series/"gate.json").read_text())["rankings"]
            for name, ordered in ranks["traj_progress"].items():
                count += 1
                panel = {i: issued["inputs"][i] for i in sorted(ordered)}
                direct = {i: {k: x[k] for k in shortlist.RECIPE_KEYS} for i,x in panel.items()}
                high = max(panel, key=lambda i: panel[i]["lr"])
                progress = shortlist.predict(self.model, panel, policy="traj_progress")
                self.assertEqual(progress["ranking"], ordered)
                self.assertEqual(progress["forecast"], "traj_progress")
                for i, f in progress["forecasts"].items():
                    self.assertNotIn("lower", f)
                    self.assertNotIn("upper", f)
                    path = issued["forecasts"][i]["paths"]["traj_progress"]
                    self.assertEqual(len(f["future"]), 16)
                    for a, b in zip(f["future"], path, strict=True):
                        self.assertTrue(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10))
                self.assertEqual(shortlist._recipe_order(self.model["rates"], direct),
                                 ranks["rp_local_recipe"][name])
                for policy, inputs, base in (("high_recipe", direct, "rp_local_recipe"),
                                              ("high_rp_local", panel, "rp_local")):
                    decision = shortlist.predict(self.model, inputs, policy=policy)
                    expected = [high, *(i for i in ranks[base][name] if i != high)]
                    self.assertEqual(decision["ranking"], expected)
                    self.assertEqual(decision["recommended"], expected[:2])
        self.assertEqual(count, 96)

    def test_direct_pair_needs_no_loss_inputs_no_fitted_curves_and_no_screening(self):
        panel = shortlist.example(recipe_only=True)
        with patch.object(rates, "predict", side_effect=AssertionError("Unexpected prefix access")):
            result = shortlist.predict({"rates": self.model["rates"]}, panel,
                                       policy="high_recipe", usd_per_million_targets=2.5)
        self.assertEqual(result["cutoff_percent"], 0)
        self.assertIsNone(result["forecast"])
        self.assertEqual(result["forecasts"], {})
        self.assertEqual(result["future_percent"], [])
        self.assertEqual(result["budget"]["fraction"], .5)
        self.assertEqual(result["budget"]["targets"], dict(
            prefix=0, remaining=2621440, total=2621440, exhaustive=5242880))
        self.assertAlmostEqual(result["budget"]["projected_usd"]["total"], 6.5536)
        self.assertIn("Before training", shortlist._summary(result))

    def test_anchored_policies_reject_wrong_budgets_and_recipes(self):
        recipe = shortlist.example(recipe_only=True)
        for policy in shortlist.ANCHORED:
            with self.assertRaisesRegex(ValueError, "finish 2"):
                shortlist.predict(self.model, recipe, policy=policy, finish=1)
        with self.assertRaises(ValueError):
            shortlist.predict(self.model, shortlist.example(), policy="high_recipe")
        for key, value in (("steps", True), ("steps", 120), ("train_bytes", 0),
                           ("parameters", -1), ("lr", math.nan), ("schedule", "flat"),
                           ("lr", recipe["R000b"]["lr"]), ("validation", [1.0]*5)):
            panel = deepcopy(recipe)
            panel["R000a"][key] = value
            with self.assertRaises(ValueError):
                shortlist.predict(self.model, panel, policy="high_recipe")

    def test_invalid_inputs(self):
        panel = shortlist.example()
        for kwargs in (dict(finish=True), dict(finish=3), dict(policy="best"),
                       dict(usd_per_million_targets=-1), dict(usd_per_million_targets=math.inf)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                shortlist.predict(self.model, panel, **kwargs)
        for key, value in (("steps", 1280), ("validation", [1.]*21), ("outcome", .5)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                shortlist.predict(self.model, {**panel, "R000a": {**panel["R000a"], key: value}})

    def test_cli_file_stdin_and_demo(self):
        def run(*args, stdin=""):
            out = StringIO()
            with redirect_stdout(out), patch("sys.stdin", StringIO(stdin)):
                shortlist.main(list(args))
            return out.getvalue()

        data = run("--example")
        self.assertEqual(json.loads(data), shortlist.example())
        recipe = run("--example", "--policy", "high_recipe")
        self.assertEqual(json.loads(recipe), shortlist.example(recipe_only=True))
        with patch.object(curves, "fit", side_effect=AssertionError("Unexpected trajectory fit")):
            self.assertIn("50% of 5,242,880", run("-", "--policy", "high_recipe", stdin=recipe))
        self.assertIn("Forecast by traj_progress", run("--demo", "--policy", "traj_progress"))
        self.assertIn("60% of 5,242,880", run("--demo", "--policy", "high_rp_local"))
        self.assertEqual(json.loads(run("--list-policies"))["static"], list(rates.STATIC))
        with patch.object(shortlist, "fit", return_value=self.model):
            self.assertIn("60% of 5,242,880", run("--demo"))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"panel.json"
                path.write_text(data)
                result = run(str(path), "--finish", "1", "--json")
            self.assertEqual(json.loads(result), json.loads(run("-", "--json", "--finish", "1", stdin=data)))
            err = StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as captured:
                run("-", stdin='{"duplicate":2,"duplicate":4}')
            self.assertEqual(captured.exception.code, 2)
            self.assertIn("Duplicate JSON key", err.getvalue())
