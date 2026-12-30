"""Held-out work isolation, prefix billing and development-only selection."""
import json
import unittest
from unittest.mock import patch

from scripts import overnight_cv as cv, overnight_dev as dev


def synthetic(n=3, flat=False):
    rows = []
    for c in dev.contexts(dev.books.DEVELOPMENT[:n]):
        bank = []
        for i in range(12):
            v = 1. if flat else 1.+((i+c["seed"]//100) % 12)*.01
            bank.append(dict(train=[3.-j/10 for j in range(21)],
                             validation=[v+(20-j)/10 for j in range(21)], elapsed_s=55.))
        rows.append((c, bank))
    return rows


class OvernightCV(unittest.TestCase):
    def test_crossfit_and_ranking(self):
        contexts = synthetic()
        result = json.loads(json.dumps(cv.lock(contexts), allow_nan=False))
        books = set(dev.books.DEVELOPMENT[:3])
        self.assertEqual(result["model"]["contexts"], len(contexts))
        self.assertEqual(set(result["model"]["works"]), books)
        self.assertEqual(len(result["rows"]), len(contexts)*30)
        banks = {c["key"]: r for c, r in contexts}
        for row in result["rows"]:
            self.assertEqual(set(result["folds"][row["fold"]]), books-{row["dataset"]})
            self.assertEqual(row["paid"], sum(row["seen"]))
            self.assertAlmostEqual(row["paid"], 100*row["fits"])
            self.assertEqual(row["paid"], 200 if row["policy"] == "adaptive"
                             else cv.LIMITS[row["policy"]])
            values = [r["validation"][-1] for r in banks[row["key"]]]
            best = min((values[i], i) for i, pct in enumerate(row["seen"]) if pct == 100)
            self.assertEqual((row["validation"], row["choice"]), best)
            self.assertEqual(row["regret"], best[0]-min(values))
        for menu in dev.MENUS:
            ranking = result["ranking"][menu]
            self.assertEqual(set(ranking), set(cv.NAMES)-set(cv.CONTROLS))
            self.assertEqual(result["winners"][menu], ranking[0])
            stats = result["scores"][menu]
            self.assertEqual(result["probe_winners"][menu],
                             next(n for n in ranking if stats[n]["probe"]))
            self.assertEqual([stats[n]["score"] for n in ranking],
                             sorted(stats[n]["score"] for n in ranking))

    def test_equal_work_weight_and_budget_ties(self):
        a = dict(dataset="a", validation=4., regret=.5, probe=False, fits=2.)
        b = dict(dataset="b", validation=2., regret=0., probe=False, fits=2.)
        self.assertAlmostEqual(cv._score([a]*5+[b])["score"], 3.125)
        result = cv.lock(synthetic(2, flat=True))
        for menu in dev.MENUS:
            self.assertEqual(result["winners"][menu], "history1")
            self.assertEqual(result["probe_winners"][menu], "probe12x5")

    def test_portfolio_only_promotes_from_its_three_probes(self):
        contexts = synthetic()
        model = cv.learn.fit(contexts[:8])
        c, bank = contexts[-1]
        row = cv.replay("portfolio10", c, bank, model)
        ids = [i for i, pct in row["calls"] if pct == 10]
        order = cv.learn._canonical(c)
        cell = cv.learn._match(c, order, model)
        self.assertEqual(ids, [order[j] for j in cell["pool"][:3]])
        self.assertEqual(sorted(row["seen"][i] for i in ids), [10, 100, 100])
        for receipt, pct in zip(bank, row["seen"], strict=True):
            for field in ("train", "validation"):
                receipt[field][pct//5+1:] = [.01]*(20-pct//5)
        again = cv.replay("portfolio10", c, bank, model)
        self.assertEqual(again["calls"], row["calls"])
        self.assertEqual(again["choice"], row["choice"])
        self.assertNotEqual(again["oracle"], row["oracle"])
        with self.assertRaisesRegex(ValueError, "Development work"):
            cv.replay("portfolio10", *contexts[0], model)

    def test_strict_prefix_and_accounting(self):
        c, bank = synthetic(1)[0]

        def inspect(name, plan, peek, model):
            receipt = peek(0, 10)
            self.assertEqual(set(receipt), {"train", "validation"})
            self.assertEqual(len(receipt["validation"]), 3)
            receipt["validation"][0] = -1.
            self.assertGreater(bank[0]["validation"][0], 0.)
            peek(0, 10)

        with patch.object(cv, "decide", inspect), self.assertRaisesRegex(ValueError, "Invalid replay"):
            cv.replay("portfolio10", c, bank, None)
        with patch.object(cv, "decide", lambda n, c, peek, m: [peek(i, 100) for i in range(3)]), \
                self.assertRaisesRegex(ValueError, "excess work"):
            cv.replay("plan2", c, bank, None)

    def test_development_boundaries(self):
        contexts = synthetic(2)
        with self.assertRaisesRegex(ValueError, "Duplicate context"):
            cv.lock(contexts+[contexts[0]])
        with self.assertRaisesRegex(ValueError, "two works"):
            cv.lock(contexts[:4])
        c, bank = contexts[0]
        with self.assertRaisesRegex(ValueError, "development data"):
            cv.lock([(dict(c, dataset=dev.books.CONFIRMATION[0]), bank)] + contexts[1:])
        bank[0]["test"] = .01
        with self.assertRaisesRegex(ValueError, "development data"):
            cv.lock(contexts)
