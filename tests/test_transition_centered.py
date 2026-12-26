import copy
import json
import unittest

import numpy as np

from scripts.transition_alignment import matched_shift
from scripts.transition_centered import fit, forecast
from scripts.transition_recheck import loss_only, paired
from tdmodel.transition_fit import CUTOFFS, GRID, _warp
from scripts.verify_transition import visible


class CenteredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = []
        for j, rate in enumerate((.0003, .0005, .0009, .0015, .0027)):
            for schedule in ("flat", "cosine"):
                for seed in range(4):
                    y = (3.2-1/(1+np.exp(-(GRID-310+15*seed+6*j)/75))).tolist()
                    state = [dict(grad_norm=seed+.01*i, adam_m=0.) for i in range(4)]
                    cls.rows.append(dict(cell="gru_large", lr=rate, schedule=schedule, seed=seed,
                        run_id=f"{j}-{schedule}-{seed}", loss=y, state=state))
        cls.model = json.loads(json.dumps(fit(cls.rows)))

    def test_seed_labels_center_per_recipe(self):
        means = np.array(self.model["centered_training_shifts"]).reshape(-1, 4).mean(axis=1)
        np.testing.assert_allclose(means, 0., atol=1e-12)
        self.assertEqual(fit(self.rows[::-1]), self.model)

    def test_loss_only_projection_and_visible_boundaries(self):
        for c in CUTOFFS:
            x = copy.deepcopy(visible(self.rows[4], c))
            x["lr"] = .00037
            shifts, ref = forecast(self.model, x)
            y, base, shift = loss_only(self.model, x["lr"], x["schedule"], x["loss"])
            np.testing.assert_allclose(y, _warp(ref, shifts["loss"]))
            np.testing.assert_allclose(base, ref[5:])
            self.assertAlmostEqual(shift, shifts["loss"])
            x["state"][0]["grad_norm"] = 1e7
            self.assertEqual(forecast(self.model, x)[0]["loss"], shifts["loss"])
            with self.assertRaises(ValueError):
                forecast(self.model, dict(x, seed=123))

    def test_reject_state_leak_and_unsupported_cutoff(self):
        corrupt = copy.deepcopy(self.model)
        corrupt["fitted"]["40"]["coefs"]["loss"][-1] = .01
        with self.assertRaises(ValueError):
            loss_only(corrupt, .001, "flat", [3., 2.])
        with self.assertRaises(ValueError):
            loss_only(self.model, .001, "flat", [3., 2., 1.])

    def test_nonmonotone_match_and_tie(self):
        self.assertEqual(matched_shift(np.ones(21), 120, 1.), 0.)
        self.assertEqual(matched_shift(5.-GRID/100, 40, 5.), -40.)
        self.assertEqual(matched_shift(5.-GRID/100, 120, 3.), 80.)

    def test_recipe_gain_direction(self):
        truth = np.zeros((2, 16))
        res = paired(truth, truth+1, truth, [{"lr": .001}, {"lr": .002}])
        self.assertEqual(res["mean_gain"], 1.)
        self.assertEqual(res["interval"], [1., 1.])
