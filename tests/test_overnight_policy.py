"""Search policy checks using only synthetic training and validation losses."""
from copy import deepcopy
import math
import random
import unittest

import numpy as np

from scripts import overnight_policy as p, shortlist_policy as prev


def context(mixed=False, batch=16, steps=2600, size=110_000):
    return dict(width=256, depth=4, architecture="transformer", steps=steps,
                train_bytes=size, seed=984012,
                configs=[dict(v, batch=batch) for v in prev.prior.configs(mixed, 1)])


class Tape:
    def __init__(self):
        self.seen = [0]*12
        self.log = []
        self.validation = [[2+i/100]*20 + [1.7-i/100] for i in range(12)]
        self.train = [[1.5-i/100]*21 for i in range(12)]

    def peek(self, i, pct):
        if self.seen[i] >= pct or pct % 5 or pct > 100:
            raise AssertionError("Invalid purchase")
        self.seen[i] = pct
        self.log.append((i, pct))
        n = pct//5+1
        return dict(validation=self.validation[i][:n], train=self.train[i][:n])

    def completed(self):
        return [i for i, pct in enumerate(self.seen) if pct == 100]


class OvernightPolicyTests(unittest.TestCase):
    def test_exact_old_plan_and_pairs_on_original_workloads(self):
        for mixed in (False, True):
            for size in (60_000, 102_400, 102_401, 180_000):
                batch = 16 if mixed else 8
                c = context(mixed, batch, prev.FULL//(64*batch), size)
                c["width"] = 1152 if mixed else 320
                self.assertEqual(p._pairs(c), prev._pairs(c))
                for name in ("plan2", "plan3"):
                    self.assertEqual(p._shortlist(c, name), prev._shortlist(c, name))

    def test_actual_exposure_and_decay_interaction(self):
        for batch in (16, 32):
            for steps in (1237, 3700, 7700):
                boundary = steps*batch*64//32
                c = context(True, batch, steps, boundary)
                self.assertEqual(p._pairs(c), [(0, 1), (4, 5), (8, 9)])
                c["train_bytes"] += 1
                self.assertEqual(p._pairs(c), [(1, 2), (5, 6), (9, 10)])
                self.assertEqual(p._pairs(dict(c, context_length=128))[0], (0, 1))
                model, delta = p.model(), p._plan(c)
                for i, j in p._pairs(c):
                    pair = [dict(**c["configs"][k], width=c["width"], steps=steps,
                                 train_bytes=c["train_bytes"], train=[1.1]*13,
                                 validation=[1.2]*13) for k in (i, j)]
                    lo, hi = p.est.predict(model, pair)["cost_plan"]
                    self.assertAlmostEqual(delta(i, j), lo-hi, places=8)
                with self.assertRaisesRegex(ValueError, "Incomparable"):
                    delta(0, 4)
                self.assertEqual(p._shortlist(c, "plan2"), p._shortlist(c, "plan3")[:2])

    def test_budget_and_winner_every_policy(self):
        self.assertEqual(set(p.NAMES), set(p.LIMITS))
        rng = random.getstate()
        for mixed in (False, True):
            for batch in (16, 32):
                c = context(mixed, batch)
                original = deepcopy(c)
                for name in p.NAMES:
                    with self.subTest(mixed=mixed, batch=batch, name=name):
                        tape, replay = Tape(), Tape()
                        winner = p.decide(name, c, tape.peek)
                        self.assertEqual(winner, max(tape.completed()))
                        self.assertEqual(winner, p.decide(name, c, replay.peek))
                        self.assertEqual(tape.log, replay.log)
                        self.assertEqual(sum(tape.seen), 200 if name == "adaptive" else p.LIMITS[name])
                        if name not in ("reuse6", "gp6", "grid6"):
                            self.assertEqual(len(tape.completed()), 2)
                            self.assertLessEqual(sum(tape.seen), 240)
                self.assertEqual(c, original)
        self.assertEqual(random.getstate(), rng)

    def test_strict_trigger_uses_only_second_half_of_current_winner(self):
        c = context(True)
        a, b = p._shortlist(c, "plan2")
        for dip, value, expanded in ((9, .06, False), (10, .05, False), (10, .051, True),
                                     (19, .06, True), (20, .06, False)):
            tape = Tape()
            tape.validation[a] = [1.]*20+[value]
            tape.validation[a][dip] = 0.
            # The runner-up always has a large late reversal.
            tape.validation[b][18] = 0.
            winner = p.decide("adaptive", c, tape.peek)
            self.assertEqual(winner, a)
            self.assertEqual(tape.log[:2], [(a, 100), (b, 100)])
            eligible = [i for pair in p._pairs(c) for i in pair] if expanded else [a, b]
            self.assertEqual(set(tape.completed()), set(eligible))

    def test_expansion_can_recover_third_group(self):
        c = context(True)
        a, b = p._shortlist(c, "plan2")
        third = p._pairs(c)[2][1]
        tape = Tape()
        tape.validation[a][-1], tape.validation[b][-1] = 1.6, 1.5
        tape.validation[b][16], tape.validation[third][-1] = 1.4, 1.2
        self.assertEqual(p.decide("adaptive", c, tape.peek), third)
        self.assertEqual(sum(tape.seen), 600)

    def test_probe_controls_and_information_limits(self):
        c = context(True)
        leaders = p._shortlist(c, "plan3")
        for name in ("probe10", "probe20", "probe30", "probe40", "train20", "gap20",
                     "slope20", "random20"):
            a, b = Tape(), Tape()
            p.decide(name, c, a.peek)
            self.assertEqual(a.log[:3], [(i, int(name[-2:])) for i in leaders])
            # Alter every unpaid suffix. No purchased candidate or winner can change.
            for i, pct in enumerate(a.seen):
                n = pct//5+1
                b.validation[i][n:] = [0.]*(21-n)
                b.train[i][n:] = [999.]*(21-n)
            self.assertEqual(p.decide(name, c, b.peek), max(a.completed()))
            self.assertEqual(a.log, b.log)
        successive = Tape()
        p.decide("successive", c, successive.peek)
        self.assertEqual(sorted(successive.seen), [0]*6+[5]*3+[20]+[100]*2)

    def test_broad_rate_coverage_and_different_bundles(self):
        c = context()
        tape = Tape()
        p.decide("bracket2", c, tape.peek)
        a, b = tape.completed()
        self.assertNotEqual(a//4, b//4)
        mixed = context(True)
        tape = Tape()
        p.decide("diverse10", mixed, tape.peek)
        a, b = tape.completed()
        self.assertNotEqual(p._bundle(mixed["configs"][a]), p._bundle(mixed["configs"][b]))

    def test_invalid_plan_or_trace_stops(self):
        c = context()
        tape = Tape()
        for bad in (dict(c, steps=0), dict(c, train_bytes=0), dict(c, configs=c["configs"][:-1])):
            with self.assertRaises(ValueError):
                p.decide("gp6", bad, tape.peek)
        self.assertEqual(tape.log, [])
        with self.assertRaisesRegex(ValueError, "prefix"):
            p.decide("plan2", c, lambda i, pct: dict(train=[1.]*21, validation=[math.nan]*21))
