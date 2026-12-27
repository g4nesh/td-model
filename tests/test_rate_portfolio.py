"""Reproducibility and information boundaries for the exploratory rate selectors."""
import copy
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tdmodel import rate_portfolio as rp


def example():
    # The identifiers deliberately disagree with rate order.
    return {name: dict(parameters=1800000, steps=6400, train_bytes=262144, lr=lr,
                       schedule="cosine", train=[5.6, 2.4, 2.1, 1.9, 1.8 - i*.05],
                       validation=[5.6, 2.4, 2.2, 2.1, 1.95 - i*.02])
            for i, (name, lr) in enumerate(zip("zaxb", (.001, .002, .004, .008)))}


class PortfolioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = rp.fit()

    def test_historical_provenance(self):
        m = self.model
        self.assertEqual(m, rp.fit())
        self.assertEqual(m, json.loads(json.dumps(m, allow_nan=False)))
        t = m["training"]
        self.assertEqual((t["runs"], t["panels"], len(set(t["groups"]))), (320, 80, 80))
        self.assertEqual(t["source_sha256"], rp.SOURCES)
        self.assertEqual(t["implementation_sha256"], hashlib.sha256(Path(rp.__file__).read_bytes()).hexdigest())
        self.assertEqual(len(m["bank"]), t["retrieval_panels"])
        self.assertEqual({r["group"] for r in m["bank"]}, {g for g in t["groups"] if g[0] in "SR"})
        for row in m["bank"]:
            self.assertAlmostEqual(sum(row["loss"]), 0.)
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                rp.fit()

    def test_forecasts_use_no_files_or_identifiers_and_do_not_mutate(self):
        x = example()
        model = json.loads(json.dumps(self.model, sort_keys=True))
        before = copy.deepcopy((x, model))
        renamed = dict(zip(reversed(x), "lkji"))
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Inference read")):
            result = rp.predict(model, x)
            other = rp.predict(self.model, {renamed[k]: x[k] for k in reversed(x)})
        self.assertEqual((x, model), before)
        self.assertEqual(tuple(result), rp.METHODS)
        self.assertEqual(len(result), len(set(rp.METHODS)))
        for name, ids in result.items():
            self.assertEqual(sorted(ids), sorted(x))
            self.assertEqual([renamed[i] for i in ids], other[name])
        pairs = {tuple(result[name][:2]) for name in rp.FIXED}
        self.assertEqual(pairs, {(list(x)[i], list(x)[j]) for i, j in rp.PAIRS})

    def test_strict_panel_and_cutoff(self):
        x = example()
        with self.assertRaisesRegex(ValueError, "four candidates"):
            rp.predict(self.model, {k: v for k, v in x.items() if k != "z"})
        for key, value in (("train", [1.]*21), ("train", [2.]*4),
                           ("validation", [2.]*5 + [.1]), ("validation", [math.inf]*5),
                           ("final", .5), ("architecture", "test"), ("group", "R000"),
                           ("lr", .008), ("train_bytes", 42), ("parameters", 99),
                           ("steps", 1280), ("schedule", "flat")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                rp.predict(self.model, {**x, "z": {**x["z"], key: value}})
        for key, value in (("schema_version", -1), ("cutoff", [20]), ("bank", []),
                           ("training", {}), ("targets_per_step", 32)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rp.predict({**self.model, key: value}, x)

    def test_ablations_reject_masked_information(self):
        x = example()
        original = rp.predict(self.model, x)
        changed = copy.deepcopy(x)
        changed["b"]["train"] = [5., 1., 1., 1., .7]
        changed["z"]["train"] = [2.]*5
        y = rp.predict(self.model, changed)
        for name in (*rp.STATIC, "rp_validation", "rp_point", "rp_log_time"):
            self.assertEqual(original[name], y[name])
        changed["a"]["validation"] = [5., 2., 2., 1., .5]
        y = rp.predict(self.model, changed)
        for name in rp.STATIC:
            self.assertEqual(original[name], y[name])
        self.assertNotEqual(original["rp_gap_growth"], y["rp_gap_growth"])
        fewer_bytes = {i: {**r, "train_bytes": 32768} for i, r in x.items()}
        reexposed = rp.predict(self.model, fewer_bytes)
        for name in ("rp_no_reuse", "rp_shape", "rp_local_curves"):
            self.assertEqual(original[name], reexposed[name])
        shifted = {i: {**r, "train": [z + .7 for z in r["train"]],
                       "validation": [z + .7 for z in r["validation"]]} for i, r in x.items()}
        result = rp.predict(self.model, shifted)
        for name in ("rp_shape", "rp_local_curves", "rp_local"):
            self.assertEqual(original[name], result[name])

    def test_hedge_is_different_from_selecting_two_best_means(self):
        # Rates 0 and 1 have the two lowest means but fail together.
        loss = np.array([[1., 1.1, 5., 6.], [3., 3.1, 1., 6.]])
        w = np.array([.5, .5])
        self.assertEqual(rp._order(w @ loss)[:2], [0, 1])
        self.assertEqual(rp._pair(loss, w)[:2], [0, 2])
        # Exact ties resolve by rate order.
        self.assertEqual(rp._pair(np.ones_like(loss), w), list(range(4)))

    def test_ranking_targets_are_panel_relative(self):
        f = rp._panel(example())[1]
        labels = np.array([[2., 1.], [2., 1.], [3., .5], [4., 1.]])
        ranks = rp._target(f, labels, "rank")
        self.assertEqual(list(ranks), [-2., -2., 1., 3.])
        for _, target, _ in rp.RIDGES.values():
            a = rp._target(f, labels, target)
            b = rp._target(f, labels + 2., target)
            np.testing.assert_allclose(a, b, atol=1e-12)
            self.assertAlmostEqual(a.mean(), 0.)
