"""Joint optimizer and horizon selection with a fully known reversal fixture."""
from copy import deepcopy
import json
import math
import unittest
from unittest.mock import Mock

from scripts import overnight_dev as dev, overnight_stop as stop


def bank(c):
    rows = []
    for cfg in c["configs"]:
        # Optimistic initialization never counts. The best checkpoint and
        # best full-length fit belong to different recipes by construction.
        gap = 0. if cfg["lr"] == .00055 else .2
        v = [.1, 1.4+gap, 1.003+gap, 1.+gap, 1.+gap, 1.2+gap] + [1.9+gap]*15
        if cfg["lr"] == .00075:
            v[-1] = 1.1
        rows.append(dict(train=[2.-.05*j for j in range(21)], validation=v,
                         grid=list(range(0, 1601, 80)), status="completed"))
    return rows


class HorizonSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contexts = [(c, bank(c)) for c in dev.contexts(dev.books.DEVELOPMENT[:3])]
        cls.model = json.loads(json.dumps(stop.fit(cls.contexts), allow_nan=False))
        cls.c = dev.context(dev.books.CONFIRMATION[0], "swiglu", "optimizer", 0)

    def test_no_search_and_earliest_within_margin(self):
        for c in dev.contexts(dev.books.CONFIRMATION[:4]):
            idx = next(i for i, cfg in enumerate(c["configs"]) if cfg["lr"] == .00055)
            peek = Mock(side_effect=AssertionError("Unpaid search"))
            self.assertEqual(stop.decide("budget1", c, peek, self.model), (idx, 15))
            row = stop.replay("budget1", c, bank(c), self.model)
            self.assertEqual((row["paid"], row["total_fits"], row["validation"]), (0, .15, 1.))
            early = stop.replay("early1stop", c, bank(c), self.model)
            self.assertEqual(early["calls"], [[idx, 10]])
            self.assertEqual((early["pct"], early["validation"]), (10, 1.003))

    def test_patience_and_ties(self):
        c = self.c
        pool = [i for pair in stop.base._pairs(c) for i in pair]
        receipts = bank(c)
        for r in receipts:
            r["validation"] = [.1, 1.1, 1., 1., 1.2]+[.7]*16
        row = stop.replay("patience6", c, receipts, self.model)
        self.assertEqual(row["calls"], [[i, pct] for i in pool for pct in (5, 10, 15, 20)])
        self.assertEqual((row["choice"], row["pct"], row["paid"]), (min(pool), 10, 120))
        self.assertAlmostEqual(row["regret"], .3)
        for name, n in (("tuned1", 1), ("patience2", 2)):
            row = stop.replay(name, c, bank(c), self.model)
            self.assertEqual((row["pct"], row["validation"]), (15, 1.))
            self.assertEqual(row["paid"], 25*n)

    def test_only_seen_prefixes_determine_choice_and_cost(self):
        for name in stop.NAMES:
            with self.subTest(name=name):
                receipts = bank(self.c)
                result = stop.replay(name, self.c, receipts, self.model)
                self.assertEqual(sum(result["seen"]), result["paid"])
                self.assertLessEqual(result["paid"], stop.LIMITS[name])
                if name != "budget1":
                    self.assertGreaterEqual(result["seen"][result["choice"]], result["pct"])
                for r, paid in zip(receipts, result["seen"], strict=True):
                    for field in ("train", "validation"):
                        r[field][1+paid//5:] = [.05]*(20-paid//5)
                changed = stop.replay(name, self.c, receipts, self.model)
                for k in ("calls", "choice", "pct", "paid"):
                    self.assertEqual(result[k], changed[k])
                self.assertLess(changed["oracle"], result["oracle"])

    def test_promotion_reuses_the_probe(self):
        for name, n, pct in (("probe3pat", 3, 10), ("probe6pat", 6, 5), ("ridge6pat", 6, 10)):
            row = stop.replay(name, self.c, bank(self.c), self.model)
            calls = row["calls"]
            self.assertEqual([p for _, p in calls[:n]], [pct]*n)
            chosen = calls[n][0]
            self.assertIn(chosen, [i for i, _ in calls[:n]])
            self.assertEqual(calls[n:], [[chosen, p] for p in range(pct+5, row["seen"][chosen]+1, 5)])
            self.assertEqual(row["paid"], (n-1)*pct+row["seen"][chosen])

    def test_deterministic_lock_and_work_boundaries(self):
        lock = json.loads(json.dumps(stop.lock(self.contexts), allow_nan=False))
        self.assertEqual(lock, stop.lock(self.contexts))
        self.assertEqual(len(lock["rows"]), len(self.contexts)*len(stop.NAMES))
        self.assertTrue(set(stop.NAMES).isdisjoint(stop.cv.NAMES))
        self.assertEqual(lock["model"], self.model)
        for work, others in lock["folds"].items():
            self.assertEqual(set(others), set(self.model["works"])-{work})
        for menu in dev.MENUS:
            self.assertEqual(set(lock["ranking"][menu]), set(stop.NAMES)-{"patience6"})
            self.assertEqual(lock["winners"][menu], "budget1")
            self.assertEqual(lock["scores"][menu]["budget1"]["score"], 1.)

    def test_guardrails(self):
        with self.assertRaisesRegex(ValueError, "Development work"):
            stop.replay("budget1", *self.contexts[0], self.model)
        with self.assertRaisesRegex(ValueError, "development data only"):
            stop.fit([(self.c, bank(self.c))])
        contexts = deepcopy(self.contexts)
        receipt = contexts[0][1][0]
        receipt["test"] = 2.
        with self.assertRaisesRegex(ValueError, "development data only"):
            stop.lock(contexts)
        del receipt["test"]
        receipt["grid"][1] += 1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            stop.fit(contexts)
        with self.assertRaisesRegex(ValueError, "measurement prefix"):
            stop.decide("tuned1", self.c, lambda i, p: dict(train=[math.nan]*2,
                                                          validation=[1.]*2), self.model)
