import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from scripts import recipe_revision as rev
from scripts.recipe_plan import plan, BOOKS
from tdmodel.horizon_metrics import read


class Tokenizer:
    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"]

    def encode(self, text, **kw):
        return list(text.encode())


class Revision(unittest.TestCase):
    def setUp(self):
        self.rows = plan(BOOKS[-1], 1)
        self.draft = self.rows[0]
        self.observed = [dict(row, train=[5,4,3,2,1], validation=[5,4,3,2.2,1.9])
                         for row in self.rows[:4]]
        self.model = read(Path("reports/recipe-2027-01-01/frozen.json"))

    def test_look_up_draft(self):
        for row in self.rows:
            self.assertEqual(rev.first_draft(self.rows, rev.study.settings(row)), row)
        suggestion = dict(rev.gen.FALLBACK, lr=.00075)
        new = rev.first_draft(self.rows, suggestion)
        self.assertFalse(new["test"])
        self.assertEqual(new["option"], "D0")
        self.assertEqual(rev.study.settings(new), suggestion)

    def test_use_only_untried_rates(self):
        draft = self.rows[4]
        rows = rev.whatifs(draft, self.observed + [draft])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["lr"] != draft["lr"] and "train" not in r for r in rows))
        self.assertEqual(rows[-1]["lr"], .0008)

    def test_projected_advice_is_separate_from_observed(self):
        prompts = [rev.request(self.model, "context", self.draft, self.observed, arm, 13)
                   for arm in rev.ARMS]
        self.assertEqual(len(set(map(len, prompts))), 1)
        self.assertEqual([p.count("prediction=99.9999") for p in prompts], [8,4,0,0,0])
        self.assertNotEqual(prompts[2], prompts[4])

    def test_parse_and_keep(self):
        qwen = SimpleNamespace(tok=Tokenizer(), identity={})
        continuation = '"optimizer":"AdamW","lr":0.0008,"wd":0.02,"schedule":"flat"}'
        with patch.object(rev.gen, "_completion", return_value=(continuation, [0], .3)):
            result = rev.propose(qwen, self.model, self.observed, "context", self.draft)
        self.assertTrue(result["qwen"]["new_rate"])
        self.assertEqual(result["trace"]["choice"]["lr"], .0008)
        self.assertFalse(result["keep"]["new_rate"])
        self.assertTrue(result["numerical"]["new_rate"])
        choice, error = rev.parse('{"broken"', self.draft)
        self.assertTrue(error)
        self.assertEqual(choice, rev.study.settings(self.draft))
