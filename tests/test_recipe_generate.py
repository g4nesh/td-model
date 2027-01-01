"""CPU contract tests for unconstrained recipe design, with no model downloads."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import recipe_generate as rg


def probes():
    return [dict(id=f"hidden-{i}", optimizer="AdamW", lr=(i+1)/2000,
                 wd=.12, schedule="flat", train=[5.5, 4.5, 3.4, 3., 2.9],
                 validation=[5.5, 4.6, 3.7, 3.6, 3.5]) for i in range(4)]


class GenerateTest(unittest.TestCase):
    def test_inclusive_limits(self):
        for opt, maximum in (("AdamW", .2), ("Adam", .0001)):
            for lr, wd in ((.0002, 0), (.0022, maximum)):
                row = dict(optimizer=opt, schedule="flat", lr=lr, wd=wd)
                self.assertEqual(rg.parse(json.dumps(row)), row)
        text = '{"optimizer":"Adam","lr":6e-4,"wd":1e-5,"schedule":"cosine"}'
        self.assertEqual(rg.parse(text)["lr"], .0006)

    def test_invalid_recipe(self):
        good = json.dumps(rg.FALLBACK)
        for bad in [dict(lr=.000199), dict(lr=.002201), dict(wd=.2001), dict(wd=-1),
                    dict(wd=True), dict(wd="0.1"), dict(lr=float("nan")),
                    dict(lr=float("inf")), dict(optimizer="Adam", wd=.00011),
                    dict(optimizer="adamw"), dict(schedule="warm"), dict(extra="cmd")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rg.parse(json.dumps({**rg.FALLBACK, **bad}))
        for text in ("[]", "null", good + "extra", good + good,
                     '{"lr": 0.0003,' + good[1:], good.replace("0.075", "0.20000000000000001"),
                     good.replace("0.075", "1e-400"), 'print("hi")'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                rg.parse(text)

    def test_matching_prompts(self):
        clean = rg.prompt(probes(), "Task", 7)
        assisted = rg.prompt([dict(x, forecast=1.24) for x in probes()], "Task", 7)
        self.assertEqual(clean, assisted.replace("01.2400", "99.9999"))
        self.assertNotIn("hidden-", clean)
        self.assertNotIn("rank=", clean)
        for history in (probes()[:-1], [dict(x, rank=i+1) for i, x in enumerate(probes())],
                        [dict(x, final=2) for x in probes()], [dict(x, train=[2]*6) for x in probes()],
                        [dict(probes()[0], forecast=2.)] + probes()[1:]):
            with self.assertRaises(ValueError):
                rg.prompt(history, "Task", 0)

    def test_attempt_and_fallback_audit(self):
        proposer = SimpleNamespace(_encode=lambda text: list(text.encode()), identity={"model": "stub"})
        recipe = dict(rg.FALLBACK, lr=.001)
        for response, fallback in ((json.dumps(recipe), False), ("invalid", True)):
            with patch.object(rg, "_completion", return_value=(response, [7, 4, 6], .05)) as run:
                result = rg.generate(proposer, probes(), "Task", 10)
                run.assert_called_once()
            self.assertEqual(result["response"], response)
            self.assertEqual(result["choice"], rg.FALLBACK if fallback else recipe)
            self.assertEqual(result["fallback"], fallback)
            self.assertEqual(result["error"] is not None, fallback)
            self.assertEqual(result["input_tokens"], len(result["prompt"].encode()))
            self.assertEqual(result["output_tokens"], 3)
            self.assertEqual(result["max_new_tokens"], 96)
            self.assertEqual(result["gpu_s"], .05)
            json.dumps(result, allow_nan=False)

    def test_token_mismatch_aborts_before_inference(self):
        proposer = SimpleNamespace(_encode=lambda text: [0] if "02.1000" in text else [0, 1])
        with patch.object(rg, "_completion") as run, self.assertRaises(ValueError):
            rg.generate(proposer, [dict(x, forecast=2.1) for x in probes()], "Task", 9)
        run.assert_not_called()
