"""Only the paid validation scalar is accessible in these synthetic races."""
import math
import random
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.scale_controls import CONTROLS, _distances, _expected_improvement, choose


MENU = [dict(lr=k * .0001, wd=.075, batch=8, optimizer="adamw") for k in range(1, 13)]
JOINT = [dict(c, wd=(i % 3) * .075, batch=8 * 2**(i % 2),
              optimizer="adamw" if i < 6 else "adam") for i, c in enumerate(MENU)]


class ControlTests(unittest.TestCase):
    def race(self, method, loss, seed=0, menu=MENU):
        calls, progress, final = [], {}, {}

        def charge(i, pct):
            self.assertIs(type(i), int)
            self.assertIn(i, range(12))
            self.assertIn(pct, (25, 50, 100))
            self.assertGreater(pct, progress.get(i, 0))
            progress[i] = pct
            self.assertLessEqual(sum(progress.values()), 600)
            calls.append((i, pct))
            value = loss(i, pct)
            if pct == 100:
                final[i] = value
            return value

        best = choose(method, menu, charge, seed)
        self.assertEqual(sum(progress.values()), 600)
        self.assertEqual(best, min(final, key=lambda i: (final[i], i)))
        return best, calls

    def test_budget_ties_and_repeatability(self):
        rng = random.getstate()
        for name in CONTROLS:
            for seed in range(10):
                with self.subTest(name=name, seed=seed):
                    self.race(name, lambda i, pct: 1., seed)
                    args = (name, lambda i, pct: (i % 4) + pct / 100, seed, JOINT)
                    self.assertEqual(self.race(*args), self.race(*args))
        self.assertEqual(random.getstate(), rng)

    def test_halving_reorders_on_current_rung_only(self):
        def loss(i, pct):
            if pct == 25:
                return i
            if pct == 50:
                return 10 - i
            return 100 + i

        winner, calls = self.race("successive_halving", loss)
        self.assertEqual(sorted(calls[:12]), [(i, 25) for i in range(12)])
        self.assertEqual(calls[12:18], [(i, 50) for i in range(6)])
        self.assertEqual(calls[18:], [(5, 100), (4, 100), (3, 100)])
        self.assertEqual(winner, 3)

    def test_hyperband_has_disjoint_brackets_and_equal_work(self):
        _, calls = self.race("hyperband", lambda i, pct: -i)
        groups = (calls[:7], calls[7:11], calls[11:])
        self.assertEqual([list(p for _, p in group) for group in groups],
                         [[25] * 4 + [50] * 2 + [100], [50] * 3 + [100], [100] * 2])
        self.assertEqual(len({i for i, _ in calls}), 9)
        for group in groups:
            self.assertEqual(sum(dict(group).values()), 200)
            self.assertIn((max(dict(group)), 100), group)

    def test_bayes_initialization_and_feedback(self):
        _, increasing = self.race("gp_ei", lambda i, pct: i)
        _, decreasing = self.race("gp_ei", lambda i, pct: -i)
        self.assertEqual(increasing[:3], decreasing[:3])
        self.assertNotEqual(increasing[3:], decreasing[3:])
        self.assertEqual(len(increasing), 6)
        d2 = _distances(MENU)
        for n in (1, 2):
            distances = d2[:, [i for i, _ in increasing[:n]]].min(axis=1)
            self.assertEqual(increasing[n], (distances.argmax(), 100))

    def test_gp_geometry_and_expected_improvement(self):
        rows = [MENU[0], dict(MENU[0], optimizer="adam"),
                dict(MENU[0], wd=0.), dict(MENU[0], batch=16),
                dict(MENU[0], lr=.0002), dict(MENU[0], lr=.0004)]
        np.testing.assert_allclose(_distances(rows)[0], [0, 1, 1, 1, .25, 1])
        self.assertAlmostEqual(_expected_improvement(0, 1), 1 / math.sqrt(2 * math.pi))
        self.assertAlmostEqual(_expected_improvement(1, 1), 1.0833154705876864)
        self.assertEqual(_expected_improvement(-1, 0), 0.)
        self.assertEqual(_expected_improvement(1, 0), 1.)

    def test_invalid_config_or_loss_stops_search(self):
        observe = Mock()
        for method, menu in (("invalid", MENU), ("random", MENU[:-1]),
                             ("gp_ei", [dict(MENU[0], lr=0.), *MENU[1:]])):
            with self.assertRaises(ValueError):
                choose(method, menu, observe)
        observe.assert_not_called()
        for name in CONTROLS:
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                choose(name, MENU, lambda i, pct: math.nan)
