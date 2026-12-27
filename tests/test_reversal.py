"""Training provenance, event semantics, model controls and prefix isolation."""
import copy
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from tdmodel import gap_forecast, reversal


def example():
    return dict(steps=3200, lr=.0041, schedule="cosine", parameters=429312, train_bytes=65536,
                train=[5.6, 2.1, 1.9, 1.7, 1.62], validation=[5.6, 2.4, 2.2, 2.1, 2.04])


class ReversalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = reversal.fit()

    def test_pinned_complete_and_deterministic(self):
        m = self.model
        self.assertEqual(m, reversal.fit())
        self.assertEqual(m, json.loads(json.dumps(m, sort_keys=True, allow_nan=False)))
        self.assertEqual(m["primary"], "reversal")
        t = m["training"]
        self.assertEqual((t["runs"], len(set(t["run_ids"])), len(t["groups"]), t["positives"]), (192, 192, 48, 12))
        self.assertEqual(t["source_sha256"], reversal.SOURCES)
        self.assertEqual(t["implementation_sha256"], hashlib.sha256(Path(reversal.__file__).read_bytes()).hexdigest())
        self.assertEqual(len(m["neighbors"]), 192)
        self.assertFalse(m["fixed"]["risk_calibrated"])

    def test_reject_modified_history(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                reversal.fit()

    def test_event_uses_both_strict_inequalities(self):
        self.assertTrue(reversal.is_reversal(1., 2., .5, 2.011))
        self.assertFalse(reversal.is_reversal(1., 2., .5, 2.01))
        self.assertFalse(reversal.is_reversal(1., 2., 1., 2.4))
        self.assertFalse(reversal.is_reversal(1., 2., 1.1, 2.4))
        self.assertFalse(reversal.is_reversal(1., 2., .7, 1.9))

    def test_prefix_contract(self):
        self.assertEqual(set(example()), gap_forecast.INPUT_KEYS)
        for key, value in (("validation", [1.] * 6), ("train", [1.] * 4), ("train", [1.]*4 + [math.nan]),
                           ("architecture", "ema_ssm"), ("future", 1.9), ("run_id", "held"),
                           ("steps", 3201), ("schedule", "unknown"), ("lr", -1.), ("train_bytes", 0)):
            with self.subTest(field=key, invalid=value), self.assertRaises(ValueError):
                reversal.predict(self.model, {**example(), key: value})

    def test_predict_is_pure_and_mixes_declared_components(self):
        x = example()
        m = json.loads(json.dumps(self.model, sort_keys=True))
        before = copy.deepcopy((m, x))
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Inference file access")):
            result = reversal.predict(m, x)
            self.assertEqual(result, reversal.predict(self.model, x))
        self.assertEqual(before, (m, x))
        self.assertEqual(tuple(result), reversal.METHODS)
        self.assertEqual(len(result), 8)
        for item in result.values():
            self.assertEqual(set(item), {"risk", "validation"})
            self.assertTrue(0 <= item["risk"] <= 1)
            self.assertTrue(0 <= item["validation"] < math.inf)
        for key in ("risk", "validation"):
            expected = .5*result["reversal_interpolate"][key] + .25*result["reversal_ridge"][key]
            expected += .25*result["reversal_neighbors"][key]
            self.assertAlmostEqual(result["reversal"][key], expected)

    def test_masked_features_do_not_affect_controls(self):
        x = example()
        original = reversal.predict(self.model, x)
        x["train"][4] += .28
        train_change = reversal.predict(self.model, x)
        self.assertEqual(original["reversal_validation"], train_change["reversal_validation"])
        self.assertNotEqual(original["reversal"], train_change["reversal"])
        x["validation"][4] -= .11
        changed = reversal.predict(self.model, x)
        self.assertEqual(original["reversal_metadata"], changed["reversal_metadata"])
        self.assertNotEqual(original["reversal_validation"], changed["reversal_validation"])
        x["train_bytes"] *= 8
        different_size = reversal.predict(self.model, x)
        self.assertEqual(changed["reversal_no_reuse"], different_size["reversal_no_reuse"])
        self.assertNotEqual(changed["reversal"], different_size["reversal"])

    def test_intermediate_reuse_and_rate(self):
        def interpolate(b, rate):
            x = dict(example(), train_bytes=b, lr=rate)
            return reversal.predict(self.model, x)["reversal_interpolate"]
        low, high = .00167, .00260
        middle = math.sqrt(low*high)
        ends = [interpolate(131072, rate) for rate in (low, high)]
        mid = interpolate(131072, middle)
        for key in ("risk", "validation"):
            self.assertAlmostEqual(mid[key], .5*(ends[0][key]+ends[1][key]))
            self.assertLess(interpolate(524288, middle)[key], mid[key])
            self.assertGreater(interpolate(65536, middle)[key], mid[key])


if __name__ == "__main__":
    unittest.main()
