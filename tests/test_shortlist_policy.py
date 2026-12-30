"""Synthetic checks of the three-fit search protocol and information limits."""
from itertools import combinations
import math
import unittest
from unittest.mock import patch

from scripts import regret_policy as prior, shortlist_policy as p


def context(mixed=False, size=105_000):
    return dict(configs=prior.configs(mixed, 0), seed=9123, train_bytes=size,
                width=1152 if mixed else 320)


class Prefixes:
    def __init__(self, c, at60=None):
        self.seen, self.log = [0]*12, []
        self.final = [1.8-i*.01 for i in range(12)]
        self.at60 = at60 or [1.6+i*.01 for i in range(12)]

    def __call__(self, i, pct):
        if pct <= self.seen[i] or pct not in (20, 60, 100):
            raise AssertionError("Read without an advance")
        self.log.append((i, pct))
        self.seen[i] = pct
        values = [1.5+i*.01]*5 + [self.at60[i]]*8 + [self.final[i]]*8
        return dict(validation=values[:pct//5+1], train=[1.3+i*.01]*(pct//5+1))

    @property
    def finished(self):
        return [i for i, v in enumerate(self.seen) if v == 100]


class NumericalSearch(unittest.TestCase):
    def test_budgets_winners_and_applicability(self):
        for mixed in (False, True):
            for size in (60_000, 105_000, 180_000):
                c = context(mixed, size)
                self.assertEqual(len(p.names(c)), 15 if mixed else 20)
                for name, budget in p.BUDGETS.items():
                    with self.subTest(mixed=mixed, size=size, name=name):
                        peek = Prefixes(c)
                        if name not in p.names(c):
                            with self.assertRaisesRegex(ValueError, "incompatible"):
                                p.decide(name, c, peek)
                            self.assertEqual(peek.log, [])
                            continue
                        i = p.decide(name, c, peek)
                        self.assertEqual(i, max(peek.finished))
                        self.assertEqual(sum(peek.seen), round(100*budget))
                        if name in ("live3", "early3", "blind3", "shuffled3"):
                            self.assertEqual(sorted(peek.seen), [0]*7+[20]*2+[60]+[100]*2)
                        elif name == "half6":
                            self.assertEqual(sorted(peek.seen), [20]*6+[60]*3+[100]*3)
                        elif budget == 4.8:
                            self.assertEqual(sorted(peek.seen), [0]*6+[60]*3+[100]*3)
                        else:
                            self.assertEqual(len(peek.finished), budget)
                            self.assertEqual(len(peek.log), budget)

    def test_plan_reproduces_frozen_static_channel(self):
        for mixed in (False, True):
            for size in (60_000, 102_400, 102_401, 180_000):
                c = context(mixed, size)
                costs = [0.]*12
                expected = []
                offset = int(size > 102_400)
                for start in (0, 4, 8):
                    for i, j in combinations(range(start, start+4), 2):
                        pair = []
                        for index in (i, j):
                            cfg = c["configs"][index]
                            pair.append(dict(**cfg, width=c["width"], train_bytes=size,
                                             steps=p.FULL//(64*cfg["batch"]),
                                             train=[1.1]*13, validation=[1.4]*13))
                        a, b = prior.est.predict(prior.model(), pair)["cost_plan"]
                        costs[i] += a/3
                        costs[j] += b/3
                        if (i, j) == (start+offset, start+offset+1):
                            expected.append(i if a >= b else j)
                with patch.object(prior.est, "predict", side_effect=AssertionError("Saw a curve")):
                    for a, b in zip(costs, p.costs(c), strict=True):
                        self.assertAlmostEqual(a, b, places=8)
                    for name in ("plan3", "blind48", "plan2"):
                        peek = Prefixes(c)
                        p.decide(name, c, peek)
                        if name == "plan2":
                            self.assertTrue(set(peek.finished) <= set(expected))
                            if mixed:
                                self.assertEqual(peek.finished, expected[:2])
                        else:
                            self.assertEqual(peek.finished, expected)

    def test_identical_first_cut_and_nontrivial_second_cut(self):
        c = context()
        logs = {}
        for name in ("live3", "early3", "blind3", "shuffled3"):
            peek = Prefixes(c)
            with patch.object(prior.est, "predict", return_value={prior.PRIMARY: [0., 1.]}) as pred:
                p.decide(name, c, peek)
            self.assertEqual(pred.call_count, 3 if name in ("live3", "shuffled3") else 0)
            logs[name] = peek
        self.assertEqual(len({tuple(q.log[:8]) for q in logs.values()}), 1)
        # 105k bytes grants the two middle rates from each panel. Of the
        # first five the 20% leaders have indices 1, 2, 5. Our mock predicts
        # it is most costly to skip 5, while current loss favors 1 and 2.
        self.assertEqual(logs["live3"].finished, [2, 5])
        self.assertEqual(logs["early3"].finished, [1, 2])
        reversed_at60 = Prefixes(c, at60=[2-i*.01 for i in range(12)])
        p.decide("blind3", c, reversed_at60)
        self.assertEqual(logs["blind3"].finished, reversed_at60.finished)

    def test_gp3_uses_feedback_and_gp6_matches_reference(self):
        c = context()
        trials = []
        for first in (1., 2.):
            calls = []
            def peek(i, pct):
                calls.append(i)
                return dict(validation=[[first, 3-first, 1.5][len(calls)-1]]*21)
            p.decide("gp3", c, peek)
            trials.append(calls)
        self.assertEqual(trials[0][:2], trials[1][:2])
        self.assertNotEqual(trials[0][-1], trials[1][-1])
        ref, candidate = Prefixes(c), Prefixes(c)
        prior.base.scale_controls.choose("gp_ei", c["configs"],
            lambda i, pct: ref(i, pct)["validation"][-1], c["seed"]+c["train_bytes"])
        p.decide("gp6", c, candidate)
        self.assertEqual(candidate.log, ref.log)

    def test_bad_inputs_stop_before_spending(self):
        c = context()
        peek = Prefixes(c)
        c["configs"][2]["lr"] = math.nan
        with self.assertRaisesRegex(ValueError, "ordered rates"):
            p.decide("live3", c, peek)
        self.assertEqual(peek.log, [])
        with self.assertRaisesRegex(ValueError, "prefix"):
            p.decide("reuse6", context(), lambda i, pct: dict(validation=[1., 2.]))
