"""CPU checks for the exact menu, visibility and accounting contracts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import recipe_propose as rp


def menu(n):
    return [dict(id=f"secret-{i}", lr=(i+1)/10000, wd=.00001, optimizer="AdamW",
                 schedule="cosine" if i % 2 else "flat") for i in range(n)]


def probes():
    return [dict(row, train=[5.67, 4., 3., 2., 1.], validation=[5.67, 4.1, 3.3, 2.5, 2.3])
            for row in menu(20)[16:]]


class RecipeTest(unittest.TestCase):
    def test_mirror_and_complete_balance(self):
        for n in (2, 4, 14, 15, 16, 32):
            orders = rp.orders(n, 4)
            self.assertEqual(orders, rp.orders(n, 4))
            self.assertTrue(all(sorted(row) == list(range(n)) for row in orders))
            for option in range(n):
                self.assertEqual(sum(row.index(option) for row in orders), len(orders)*(n-1)/2)
            full = rp.orders(n, 4, None)
            for position in zip(*full):
                self.assertEqual(sorted(position), list(range(n)))

    def test_prompt_changes_only_advice_and_hides_ids(self):
        original = rp.queries(menu(16), probes(), "Fixed task", 5)
        options = [dict(row, forecast=1.45+i/100, rank=i+1) for i, row in enumerate(menu(16))]
        history = [dict(row, forecast=2.515) for row in probes()]
        assisted = rp.queries(options, history, "Fixed task", 5)
        self.assertEqual(len(original), 4)
        for a, b in zip(original, assisted):
            self.assertEqual(a["ids"], b["ids"])
            self.assertNotIn("secret-", a["prompt"])
            self.assertIn("prediction=02.5150", b["prompt"])
            self.assertEqual(len(a["prompt"]), len(b["prompt"]))
            masked = re.sub(r"prediction=\d\d\.\d{4} rank=\d\d",
                            "prediction=99.9999 rank=00", b["prompt"])
            self.assertEqual(a["prompt"], masked)

    def test_no_suffix_or_extra_fields(self):
        for bad in ({"validation": [1.]*6}, {"train": [1.]*4}, {"train": [float("nan")]*5},
                    {"forecast": float("inf")}, {"test": 1.45}, {"final": 2.1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rp.queries(menu(4), [dict(row, **bad) for row in probes()], "Task", 2)
        with self.assertRaises(ValueError):
            rp.queries(probes(), [], "Task", 2)

    def test_no_duplicate_recipes_or_partial_advice(self):
        for x in (menu(2)*2, [menu(2)[0], dict(menu(2)[0], id="other")],
                  [menu(2)[0], dict(menu(2)[1], forecast=1.7)],
                  [dict(r, rank=2) for r in menu(4)], [dict(r, forecast=99.9999) for r in menu(3)]):
            with self.assertRaises(ValueError):
                rp.queries(x, [], "Task", 0)

    def test_aggregation_undoes_permutations(self):
        draws = rp.queries(menu(4), probes(), "Task", 5)
        for row in draws:
            row["probabilities"] = [.7 if x == "secret-2" else .1 for x in row["ids"]]
        winner, scores = rp.aggregate(draws)
        self.assertEqual(winner, "secret-2")
        self.assertAlmostEqual(scores[winner], .7)
        draws[-1]["probabilities"][2] = float("nan")
        with self.assertRaises(ValueError):
            rp.aggregate(draws)

    def test_seed_and_token_budget_audit(self):
        proposer = rp.Proposer.__new__(rp.Proposer)
        proposer.rotations = 4
        options = [dict(x, rank=i+1) for i, x in enumerate(menu(16))]
        with patch.object(proposer, "_infer", return_value={"choice": "secret-1"}) as infer:
            result = proposer.choose(options, probes(), "Task", 17)
        self.assertEqual(result["seed"], 17)
        prompts, reference = infer.call_args.args
        self.assertEqual(reference, rp.queries(menu(16), probes(), "Task", 17)[0]["prompt"])
        self.assertNotEqual(prompts[0]["prompt"], reference)

    def test_local_model_hashes_and_override_rejection(self):
        with TemporaryDirectory() as folder, patch.object(rp, "ROOT", Path(folder)):
            root = Path(folder)
            weights = root / "model"
            weights.mkdir()
            names = ("config.json", "model.safetensors")
            hashes = {}
            for name in names:
                (weights / name).write_text(name)
                hashes[name] = hashlib.sha256(name.encode()).hexdigest()
            receipt = root / "reports" / rp.RECEIPTS[0] / "weights.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_text(json.dumps(dict(model="demo", revision="abc", sha256=hashes)))
            self.assertEqual(rp.verify_model(weights)["model"], "demo")
            (weights / "model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Unverified model file"):
                rp.verify_model(weights)
            (weights / "chat_template.jinja").write_text("override")
            with self.assertRaisesRegex(ValueError, "Unexpected model files"):
                rp.verify_model(weights)
