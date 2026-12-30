"""Held-out work, recipe matching and prefix boundaries for transfer policies."""
from copy import deepcopy
import json
import math
import random
import unittest

from scripts import overnight_learn as learn


def make(book, arch="gelu", menu="optimizer", train_bytes=60_000, winner=0, shuffle=1):
    cfg, records = [], []
    for i in range(12):
        bundle = i//4 if menu == "optimizer" else 0
        cfg.append(dict(lr=.0002*(1+i), batch=16 if arch=="gelu" else 32,
                        optimizer="adam" if bundle==1 else "adamw", wd=(.075, .001, .20)[bundle]))
        value = 1. if i == winner else 1.05 if i == 2 else 2. + i/100
        records.append(dict(train=[3.] + [1.6-i/100]*20,
                            validation=[4.] + [1.9+i/100]*19 + [value]))
    order = list(range(12))
    random.Random(shuffle).shuffle(order)
    c = dict(dataset=book, seed=1234, steps=3200, width=256, depth=4, menu=menu,
             architecture=arch, train_bytes=train_bytes, configs=[cfg[i] for i in order])
    return c, [records[i] for i in order]


def run(name, model, dataset):
    c, data = dataset
    seen, calls = [0]*12, []
    def peek(i, pct):
        if pct <= seen[i]:
            raise AssertionError("Read without additional training")
        calls.append((i, pct))
        seen[i] = pct
        return {k: data[i][k][:pct//5+1] for k in ("train", "validation")}
    i = learn.decide(name, c, peek, model)
    self_best = min((j for j in range(12) if seen[j]==100),
                    key=lambda j: (data[j]["validation"][-1], j))
    if i != self_best:
        raise AssertionError("Returned a candidate other than the best completed fit")
    return calls, seen


class LearnedSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [make(book, arch, menu, size, winner, seed)
                    for arch in ("gelu", "swiglu") for menu in ("rate", "optimizer")
                    for size in (60_000, 105_000, 180_000)
                    for book, winner, seed in (("a", 0, 11), ("b", 1, 22))]
        cls.model = json.loads(json.dumps(learn.fit(cls.rows), allow_nan=False))

    def test_matched_portfolio_beats_two_individual_means(self):
        self.assertEqual(len(self.model["cells"]), 12)
        self.assertEqual(self.model["works"], ["a", "b"])
        for name, expected in (("history1", [3]), ("history2", [1, 2]), ("robust2", [1, 2])):
            for seed in (20, 55):
                c, data = make("held-out", shuffle=seed)
                calls, _ = run(name, self.model, (c, data))
                chosen = [round(c["configs"][i]["lr"]/.0002) for i, _ in calls]
                self.assertEqual(sorted(chosen), expected)

    def test_budget_replay_and_unpaid_suffixes(self):
        for name, budget in learn.LIMITS.items():
            with self.subTest(policy=name):
                row = make("held-out", "swiglu", "rate", 105_000)
                calls, seen = run(name, self.model, row)
                self.assertEqual(sum(seen), budget)
                self.assertEqual(seen.count(100), 1 if budget < 200 else 2)
                c, data = deepcopy(row)
                for pct, rec in zip(seen, data, strict=True):
                    for field in ("train", "validation"):
                        rec[field][pct//5+1:] = [math.nan]*(20-pct//5)
                self.assertEqual(run(name, self.model, (c, data))[0], calls)
                # Menu order is not a predictor.
                other = make("held-out", "swiglu", "rate", 105_000, shuffle=4232)
                alt, _ = run(name, self.model, other)
                self.assertEqual([(c["configs"][i], p) for i, p in calls],
                                 [(other[0]["configs"][i], p) for i, p in alt])

    def test_matched_live_ridge_and_probe_candidates(self):
        for family in (("probe12x5", "ridge12x5"), ("probe6x5", "ridge6x5", "blend6x5"),
                       ("probe6x10", "ridge6x10")):
            prefixes = []
            for name in family:
                calls, _ = run(name, self.model, make("held-out"))
                prefixes.append(tuple((i, p) for i, p in calls if p < 100))
            self.assertEqual(len(set(prefixes)), 1)

    def test_within_work_weight_and_nearest_reuse(self):
        row_a = make("a", winner=1)
        row_b = make("b", winner=0)
        model = learn.fit([row_a]*5 + [row_b])
        row = make("held-out", train_bytes=60_001)
        chosen = run("history1", model, row)[0][0][0]
        self.assertAlmostEqual(row[0]["configs"][chosen]["lr"], .0006)
        # Exact menu and architecture matter more than a different reuse value.
        a = make("a", arch="swiglu", train_bytes=105_000, winner=3)
        b = make("b", arch="gelu", train_bytes=60_000, winner=7)
        model = learn.fit([a, b])
        chosen = run("history1", model, row)[0][0][0]
        self.assertAlmostEqual(row[0]["configs"][chosen]["lr"], .0016)

    def test_guardrails(self):
        with self.assertRaisesRegex(ValueError, "Development work"):
            run("history1", self.model, make("a"))
        c, receipts = make("held-out")
        c["configs"][0]["lr"] = .0099
        with self.assertRaisesRegex(ValueError, "matched"):
            run("history1", self.model, (c, receipts))
        receipts[0]["test"] = 2.
        with self.assertRaisesRegex(ValueError, "Deployment"):
            learn.fit([(c, receipts)])
        receipts[0]["validation"][-1] = math.nan
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            learn.fit([(c, receipts)])
        c, data = make("new")
        c["configs"][0] = c["configs"][1]
        with self.assertRaisesRegex(ValueError, "distinct"):
            learn.fit([(c, data)])
