"""Synthetic fit/inference boundaries and fixed historical-panel evaluation."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tdmodel import gap_forecast as gf


def records():
    rows = []
    for group in range(4):
        for i in range(6):
            x = dict(steps=16000+3200*(group%2), lr=.0004+.0002*(i//2), schedule="flat" if i%2 == 0 else "cosine",
                     parameters=5000000+1000*group, train_bytes=600000+100000*(group%2), train_cutoff=1.5+.03*group,
                     validation=[5., 2.4, 2.1, 1.8, 1.6+.04*group])
            gain = .25+.01*i+.02*group
            growth = .05+.01*group+.005*i
            rows.append(dict(run_id=f"{group}-{i}", group=str(group), x=x, train_gain=gain, gap_growth=growth,
                             validation_gain=gain-growth, train_end=x["train_cutoff"]-gain,
                             validation_end=x["validation"][-1]-gain+growth))
    return rows


def target():
    return dict(steps=24000, lr=.0007, schedule="cosine", parameters=450000, train_bytes=700000,
                train=[5., 2.2, 1.9, 1.7, 1.5], validation=[5.1, 2.3, 2.0, 1.8, 1.65])


class GapForecastTests(unittest.TestCase):
    def setUp(self):
        self.rows = records()
        self.model = gf._fit(self.rows, {name: "synthetic" for name in gf.FILES})

    def test_all_methods_finite_consistent_and_json_roundtrip(self):
        result = gf.predict(json.loads(json.dumps(self.model, allow_nan=False)), target())
        self.assertEqual(set(result), set(gf.METHODS))
        self.assertGreaterEqual(sum(k.startswith("gap_") for k in result), 7)
        for method, row in result.items():
            self.assertGreaterEqual(row["validation"], .01)
            if method.startswith("validation_"):
                self.assertIsNone(row["train"])
                self.assertIsNone(row["gap"])
            else:
                self.assertAlmostEqual(row["validation"]-row["train"], row["gap"])
        json.dumps(result, allow_nan=False)

    def test_ensemble_is_predeclared_median(self):
        result = gf.predict(self.model, target())
        for field in ("validation", "train"):
            self.assertEqual(result["gap_ensemble"][field], np.median([result[m][field] for m in gf.ENSEMBLE]))
        self.assertEqual(self.model["fixed"]["ensemble"], list(gf.ENSEMBLE))

    def test_validation_controls_ignore_train_and_early_train_unused(self):
        x = target()
        original = gf.predict(self.model, x)
        x["train"][:4] = [9., 8., 7., 6.]
        self.assertEqual(gf.predict(self.model, x), original)
        x["train"][-1] += .2
        changed = gf.predict(self.model, x)
        for method in original:
            if method.startswith("validation_"):
                self.assertEqual(original[method], changed[method])
        self.assertNotEqual(original["gap_ensemble"], changed["gap_ensemble"])

    def test_strict_prefix_contract_and_no_prediction_io(self):
        for key, value in (("future", [1.]*16), ("run_id", "new")):
            x = target(); x[key] = value
            with self.assertRaisesRegex(ValueError, "exactly"):
                gf.predict(self.model, x)
        x = target(); x["train"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            gf.predict(self.model, x)
        x = target(); before = copy.deepcopy((self.model, x))
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Prediction read a file")):
            gf.predict(self.model, x)
        self.assertEqual((self.model, x), before)

    def test_ablations_have_matching_penalties_and_explicit_features(self):
        fitted = self.model["fitted"]
        for variant in (*gf.VARIANTS, "strong"):
            a, b = fitted["validation_"+variant], fitted["joint_"+variant]
            self.assertEqual(a["ridge_alpha"], b["ridge_alpha"])
            self.assertEqual(a["features"]+["gap_cutoff"], b["features"])
        self.assertNotIn("log_exposure", fitted["joint_no_exposure"]["features"])
        self.assertNotIn("validation_recent_gain", fitted["joint_no_speed"]["features"])

    def test_public_fit_and_leave_group_out_use_only_history_loader(self):
        with patch.object(gf, "_load_history", return_value=(self.rows, {"history": "synthetic"})):
            model = gf.fit()
            diagnostics = gf.historical_diagnostics()
        self.assertEqual(model["training"]["runs"], 24)
        self.assertFalse(diagnostics["selection_performed"])
        self.assertEqual(len(diagnostics["folds"]), 4)
        for fold in diagnostics["folds"].values():
            self.assertEqual(fold["train_runs"], 18)
            self.assertEqual(fold["heldout_runs"], 6)
        json.dumps(diagnostics, allow_nan=False)

    def test_each_diagnostic_fit_excludes_one_entire_group(self):
        original = gf._fit
        fitted_groups = []
        def recording_fit(rows, hashes):
            fitted_groups.append({r["group"] for r in rows})
            return original(rows, hashes)
        with patch.object(gf, "_load_history", return_value=(self.rows, {"history": "synthetic"})), patch.object(gf, "_fit", recording_fit):
            gf.historical_diagnostics()
        self.assertEqual(fitted_groups, [{str(i) for i in range(4) if i != held} for held in range(4)])


if __name__ == "__main__":
    unittest.main()
