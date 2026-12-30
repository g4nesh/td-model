"""Synthetic checks for strict reversals and whole-work sensitivity."""
from pathlib import Path
from statistics import fmean, stdev
import tempfile
import unittest

from scripts import shortlist_stability as stability
from tests.test_shortlist_analysis import pilot


class StabilityTests(unittest.TestCase):
    def test_reversals_flips_ties_and_equal_choice(self):
        rows = pilot()
        # Binary fractions give exact ties. The last changed decision flips
        # across seeds but ties in the mean. All other decisions match.
        cases = [(-1, [1, 1, 1]), (1, [-1, -1, -1]), (-1, [1, -1, 1]),
                 (0, [1, 1, 1]), (1, [-1, 0, 1])]
        for r in rows:
            if r["policy"] in ("plan3", "reuse6"):
                r.update(choice=2, test=2., validation=2.)
            i = int(r["dataset"][1:])
            if r["tier"] == "rates" and r["seed"] == 1 and r["policy"] == "plan3" and i < len(cases):
                v, tests = cases[i]
                r.update(choice=0, validation=2.+v/8, test=2.+tests[r["deploy_seed"]-11]/8)
        result = stability.analyze(reversed(rows))
        self.assertEqual(len(result), 29)
        p = result[0]
        self.assertEqual((p["tier"], p["candidate"], p["reference"]), ("main", "plan3", "reuse6"))
        self.assertEqual((p["searches"], p["different_choice"], p["reversals"]), (48, 5, 3))
        self.assertEqual((p["val_win_test_loss"], p["val_loss_test_win"]), (2, 1))
        self.assertEqual((p["seed_flips"], p["validation_ties"], p["test_ties"]), (2, 1, 1))
        self.assertEqual(p["worst_work"], "b00")
        self.assertEqual(p["worst_delta"], 1/32)
        self.assertEqual(p["best_delta"], -1/32)
        self.assertFalse(any(r["tier"] == "agent" and r["candidate"] == "live3" for r in result))
        with self.assertRaises(ValueError):
            stability.analyze(rows[1:])

    def test_leave_one_work_out_including_all_searches(self):
        rows = pilot()
        result = stability.analyze(rows)
        pair = result[0]
        values = [i/10000+.0005 for i in range(12)]
        means, limits = [], []
        for index in range(12):
            other = values[:index] + values[index+1:]
            means.append(fmean(other))
            limits.append(fmean(other) + 1.812461122811676*stdev(other)/11**.5)
        self.assertEqual(pair["worst_work"], "b11")
        self.assertAlmostEqual(pair["test_delta"], fmean(values))
        self.assertAlmostEqual(pair["loo_delta_min"], min(means))
        self.assertAlmostEqual(pair["loo_delta_max"], max(means))
        self.assertAlmostEqual(pair["loo_upper95_t_min"], min(limits))
        self.assertAlmostEqual(pair["loo_upper95_t_max"], max(limits))

    def test_csv_only_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows, _ = stability.base._ledger(pilot())
            (folder/"decisions.csv").write_text(stability.base._csv(rows, raw=True))
            self.assertEqual(stability.export(folder), stability.export(folder, write=False))
            (folder/"stability.csv").write_text("different")
            with self.assertRaisesRegex(ValueError, "drift"):
                stability.export(folder)
