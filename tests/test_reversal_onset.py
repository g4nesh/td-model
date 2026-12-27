"""Synthetic timing tests with no fresh trajectories."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import reversal_onset as timing


def example():
    return dict(steps=2560, lr=.0041, schedule="cosine", parameters=429312, train_bytes=65536,
                train=[5.6, 2.1, 1.9, 1.7, 1.62], validation=[5.6, 2.4, 2.2, 2.1, 2.04])


class OnsetTests(unittest.TestCase):
    def test_both_measurements_twice_in_a_row(self):
        train, validation = [1.]*5+[.9]*16, [2.]*21
        validation[5:8] = [2.02, 2.01, 2.02]
        validation[19:21] = [2.02, 2.02]
        self.assertEqual(timing.onset(train, validation), 19)
        train[20] = 1.
        self.assertIsNone(timing.onset(train, validation))
        validation[6] = 2.02
        self.assertEqual(timing.onset(train, validation), 5)
        with self.assertRaises(ValueError):
            timing.onset(train[:-1], validation)

    def test_pinned_forecasts_monotone_and_masked(self):
        a, b = example(), example()
        b["train"][-1] += .3
        lock = timing.forecast({"a": a, "b": b})
        self.assertEqual(lock["history"]["runs"], 192)
        self.assertEqual(lock["history"]["positives"], 12)
        a, b = lock["predictions"].values()
        self.assertEqual(a["static"], b["static"])
        self.assertNotEqual(a["paired"], b["paired"])
        self.assertAlmostEqual(a["historical"][-1], 12/192)
        self.assertAlmostEqual(a["constant_hazard"][0], 12/2806)
        for cdf in a.values():
            self.assertEqual(sorted(cdf), cdf)
            self.assertEqual(len(cdf), 15)
            self.assertTrue(0 <= cdf[0] <= cdf[-1] <= 1)
        with self.assertRaises(ValueError):
            timing.forecast({"future": dict(example(), label=9.)})

    def test_equal_time_brier_and_conditional_median(self):
        curve = dict(train=[1.]*5+[.9]*16, validation=[2.]*5+[2.2]*16)
        stats = timing.summarize({"x": {"late": [0.]+[1.]*14, "never": [0.]*15}}, {"x": curve})
        self.assertEqual(stats["positives"], 1)
        self.assertAlmostEqual(stats["methods"]["late"]["mean_brier"], 1/15)
        self.assertEqual(stats["methods"]["late"]["conditional_mae_pp"], 5)
        self.assertIsNone(stats["methods"]["never"]["conditional_mae_pp"])
        self.assertEqual(stats["methods"]["never"]["mean_brier"], 1.)

    def test_issue_and_score_bind_inputs_and_preserve_lock(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            root = Path(d)/"runs"/"pilot"
            report = Path(d)/"reports"/"pilot"
            root.mkdir(parents=True)
            report.mkdir(parents=True)
            inputs = {str(i): example() for i in range(128)}
            raw = json.dumps(dict(inputs=inputs)).encode()
            (root/"issued.json").write_bytes(raw)
            timing.issue(root)
            with self.assertRaises(FileExistsError):
                timing.issue(root)
            (root/"final").mkdir()
            with self.assertRaisesRegex(ValueError, "already started"):
                timing.issue(root)
            gate = json.dumps(dict(issued=timing.digest(raw))).encode()
            (root/"gate.json").write_bytes(gate)
            (root/"finish-wave.json").write_text(json.dumps(dict(created="2100-01-01T00:00:00+00:00")))
            audit = dict(status="passed", completed=128, gate=timing.digest(gate))
            (report/"audit.json").write_text(json.dumps(audit))
            curves = {i: dict(train=x["train"]+[1.]*16, validation=x["validation"]+[2.3]*16) for i, x in inputs.items()}
            (report/"trajectories.json").write_text(json.dumps(curves))
            with patch.object(timing, "Path", side_effect=lambda p: Path(d)/p if p == "reports" else Path(p)):
                timing.score(root)
            self.assertEqual(json.loads((report/"timing.json").read_text())["positives"], 128)


if __name__ == "__main__":
    unittest.main()
