"""Known checkpoint winners and immutable purchase prefixes at the larger scale."""
from copy import deepcopy
import unittest
from unittest.mock import Mock

from scripts import overnight_dev as dev, overnight_stop as stop, retained_policy as rp


def fixture(c):
    # A low initial loss must never win. Improvements at 25% are too late
    # for a policy that has already seen two misses after 10%.
    return [dict(train=[3.]*21, validation=[.01, 2., 1., 1., 1.4]+[.02]*16)
            for _ in c["configs"]]


class RetainedPolicies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = dev.contexts(dev.books.DEVELOPMENT[:3])
        cls.model = stop.fit([(c, fixture(c)) for c in source])
        cls.cases = [dict(dev.context(b, "swiglu", "optimizer", r), width=512, depth=8)
                     for r, b in enumerate(dev.books.CONFIRMATION[:5])]

    def play(self, name, c, data):
        calls, seen = [], [0]*12

        def peek(i, pct):
            self.assertTrue(seen[i]+5 == pct or (seen[i] == 0 and pct == 10))
            seen[i] = pct
            calls.append([i, pct])
            self.assertLessEqual(sum(seen), rp.LIMITS[name])
            return {k: v[:1+pct//5] for k, v in data[i].items()}

        result = rp.decide(name, c, peek, self.model)
        observed = [(data[i]["validation"][j], i, j*5)
                    for i, end in enumerate(seen) for j in range(1, 1+end//5)]
        self.assertEqual(result, min(observed)[1:])
        return result, calls, seen

    def test_identical_historical_calls_and_no_unpaid_features(self):
        original = deepcopy(self.model)
        for c in self.cases:
            for name in rp.NAMES:
                data = fixture(c)
                outcome, calls, seen = self.play(name, c, data)
                if name in stop.NAMES:
                    old = stop.replay(name, c, data, self.model)
                    self.assertEqual((outcome, calls), ((old["choice"], old["pct"]), old["calls"]))
                for r, last in zip(data, seen, strict=True):
                    for values in r.values():
                        values[1+last//5:] = [float("nan")]*(20-last//5)
                self.assertEqual(self.play(name, c, data), (outcome, calls, seen))
        self.assertEqual(self.model, original)

    def test_permuted_menu_and_patience_ties(self):
        for c in self.cases:
            for name, rates in (("wide6", (.0002, .00055, .00075, .0026, .00175, .0031)),
                                ("default1", (.00075,))):
                ids = [i for i, v in enumerate(c["configs"]) if v["lr"] in rates]
                outcome, calls, seen = self.play(name, c, fixture(c))
                self.assertEqual(outcome, (min(ids), 10))
                self.assertEqual(seen, [20 if i in ids else 0 for i in range(12)])
                for i in ids:
                    self.assertEqual([p for j, p in calls if i == j], [5, 10, 15, 20])

    def test_race_retains_best_earlier_checkpoint_even_if_eliminated(self):
        c = self.cases[0]
        data = fixture(c)
        ids = [i for i, v in enumerate(c["configs"]) if v["lr"] in rp.WIDE]
        losing = ids[0]
        data[losing]["validation"][1:3] = [.2, 2.5]
        outcome, calls, seen = self.play("race6", c, data)
        self.assertEqual(outcome, (losing, 5))
        self.assertEqual([c["configs"][i]["lr"] for i, _ in calls[:6]], list(rp.WIDE))
        self.assertEqual([p for _, p in calls[:6]], [10]*6)
        self.assertEqual(calls[6:], [[i, p] for i in ids[1:3] for p in (15, 20)])
        self.assertEqual(sum(seen), 80)

    def test_budget_extremes_and_reset_after_single_miss(self):
        c = self.cases[0]
        data = fixture(c)
        for r in data:
            r["validation"] = [.01, 2., 2.1]+[2.-j/30 for j in range(3, 21)]
        for name in rp.NAMES:
            (_, pct), _, seen = self.play(name, c, data)
            self.assertEqual(sum(seen), rp.LIMITS[name])
            self.assertEqual(pct, 100)

    def test_reject_unknown_menu_bad_cell_and_invalid_observations(self):
        c = self.cases[0]
        peek = Mock(side_effect=AssertionError("Unexpected training"))
        wrong = deepcopy(c)
        wrong["configs"][0]["lr"] /= 2
        with self.assertRaisesRegex(ValueError, "optimizer menu"):
            rp.decide("wide6", wrong, peek, self.model)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            rp.decide("unknown", c, peek, self.model)
        with self.assertRaisesRegex(ValueError, "historical cell"):
            rp.decide("probe3pat", c, peek, dict(self.model, cells=[
                v for v in self.model["cells"] if v["architecture"] == "gelu"]))
        with self.assertRaisesRegex(ValueError, "measurement prefix"):
            rp.decide("race6", c, lambda i, p: fixture(c)[i], self.model)
        with self.assertRaisesRegex(ValueError, "Changed validation"):
            rp.decide("default1", c, lambda i, p: dict(train=[1.]*(1+p//5),
                                                       validation=[float(p)]*(1+p//5)), self.model)
