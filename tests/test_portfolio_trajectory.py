"""Historical checks and one-run inference boundaries for 20% curve forecasts."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tdmodel import portfolio_trajectory as path


def example():
    return dict(steps=6400, lr=.0041, parameters=1700000, schedule="cosine", train_bytes=163840,
                train=[5.8, 2.2, 1.9, 1.75, 1.65], validation=[5.8, 2.22, 1.96, 1.84, 1.80])


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = path.fit()

    def test_pinned_training_and_serialization(self):
        model = self.model
        self.assertEqual(model, path.fit())
        self.assertEqual(model, json.loads(json.dumps(model, sort_keys=True, allow_nan=False)))
        training = model["training"]
        self.assertEqual((training["runs"], len(set(training["run_ids"])), training["panels"]), (320, 320, 80))
        self.assertEqual(training["source_sha256"], path.SOURCES)
        self.assertEqual(training["implementation_sha256"], hashlib.sha256(Path(path.__file__).read_bytes()).hexdigest())
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                path.fit()

    def test_historical_diagnostics(self):
        d = path.historical_diagnostics()
        self.assertEqual(d["trajectory"], self.model["uncertainty"])
        self.assertEqual({r["held"]: r["scored"] for r in d["trajectory"]["folds"]},
                         dict(war=96, lesmis=96, moby=64, middle=64))
        self.assertEqual(set(d["trajectory"]["metrics"]), set(path.METHODS))
        for name, expected in (("book", (42, 48)), ("study", (42, 47))):
            results = d["ranking"][name]["metrics"]["rp_local"]
            self.assertEqual((results["top1"], results["top2"]), expected)
            self.assertEqual(results["panels"], 48)

    def test_future_grid_and_purity(self):
        x = example()
        model = json.loads(json.dumps(self.model, sort_keys=True))
        before = deepcopy((model, x))
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Inference I/O")):
            out = path.predict(model, x)
            self.assertEqual(out, path.predict(self.model, x))
            bands = path.bands(model, x)
        self.assertEqual((model, x), before)
        self.assertEqual(model["future_percent"], list(range(25, 101, 5)))
        self.assertEqual(tuple(out), path.METHODS)
        for forecast in out.values():
            self.assertIs(type(forecast), list)
            self.assertEqual(len(forecast), 16)
            self.assertTrue(all(type(y) is float and 0 <= y < math.inf for y in forecast))
        median = np.median([out[k] for k in path.MEMBERS], axis=0)
        np.testing.assert_allclose(out[path.PRIMARY], median)
        radii = np.array(model["uncertainty"]["radius"])
        self.assertEqual(radii.shape, (16,))
        np.testing.assert_allclose(bands["lower"], np.maximum(0., median-radii))
        np.testing.assert_allclose(bands["upper"], median+radii)

    def test_known_power_and_log_curves(self):
        idx = np.arange(1, 21)
        for name, series in (("traj_power", 1.4 + .8/np.sqrt(idx)), ("traj_log", 2.2 - .15*np.log(idx))):
            x = dict(example(), validation=[5.6, *series[:4].tolist()])
            result = path.predict(self.model, x)
            np.testing.assert_allclose(result[name], series[4:], atol=1e-12)
            self.assertEqual(result["traj_last"], [series[3]]*16)
        flat = dict(example(), validation=[5., 2., 2., 2., 2.])
        self.assertEqual(path.predict(self.model, flat)["traj_power"], [2.]*16)

    def test_masked_features_and_level_transfer(self):
        x = example()
        base = path.predict(self.model, x)
        train = path.predict(self.model, dict(x, train=[5.8, 2., 1.8, 1.4, 1.2]))
        for name in (*path.STATIC, "traj_validation", "traj_log", "traj_power", "traj_neighbor_gain"):
            self.assertEqual(train[name], base[name])
        self.assertNotEqual(train["traj_analog"], base["traj_analog"])
        reuse = path.predict(self.model, dict(x, train_bytes=1048576))
        for name in ("traj_no_reuse", "traj_analog_no_reuse", "traj_shape", "traj_pca"):
            self.assertEqual(reuse[name], base[name])
        self.assertNotEqual(reuse["traj_analog"], base["traj_analog"])
        both = dict(x, train=[n+.5 for n in x["train"]], validation=[n+.5 for n in x["validation"]])
        shifted = path.predict(self.model, both)
        for name in path.STATIC:
            self.assertEqual(shifted[name], base[name])
        for name in ("traj_shape", "traj_analog", "traj_local_linear", "traj_pca"):
            np.testing.assert_allclose(shifted[name], np.array(base[name])+.5)

    def test_guard_against_labels_and_shape_drift(self):
        for key, value in (("train", [1.]*6), ("validation", [1.]*21), ("train", [1.]*4 + [math.nan]),
                           ("train_bytes", 0), ("parameters", 2**63), ("lr", -1.), ("steps", 5121),
                           ("test", 1.8), ("final", 1.8), ("architecture", "mixer"), ("run_id", "R000a")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                path.predict(self.model, {**example(), key: value})
        for key, value in (("primary", "traj_recipe"), ("future_percent", []), ("training", {}), ("bank", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                path.predict({**self.model, key: value}, example())

    def test_large_unseen_recipe_produces_finite_values(self):
        x = dict(example(), parameters=10**10, steps=100000, schedule="flat", train_bytes=10**9)
        out = path.predict(self.model, x)
        self.assertTrue(all(math.isfinite(y) for curve in out.values() for y in curve))
