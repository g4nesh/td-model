"""Synthetic first-job ledgers. No GPU or campaign receipts required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import firstjob_report as report


def ledger(stress=0):
    rows = []
    for label, n, selected in (("main", 24, 2), ("stress", stress, 4)):
        for i in range(n):
            for name in report.NAMES:
                first = name == "pilot" and i == 0
                choice = {"default": 2, "fixed2": 0}.get(name, selected)
                fits = 6 if first or name == "wide6" else 2 if name == "fixed2" else 1
                seconds = {1: 6, 2: 16, 6: 36}[fits]
                rows.append(dict(campaign=label, ordinal=i, dataset=f"book{i}", seed=100+i, gpu=i%2,
                                 name=name, seconds=seconds, routing_s=.25 if name == "pilot" else 0.,
                                 targets=seconds*100, eval_targets=100, fits=fits,
                                 test_loss=1.0 if choice == selected else 1.125,
                                 validation=1.1 if choice == selected else 1.2, choice=choice,
                                 lr=report.RATES[choice], pct=60, window=3,
                                 weights=f"{i*6+choice:064x}"))
    return rows


class FirstJobReportTests(unittest.TestCase):
    def test_campaign_pays_pilot_once_and_counts_delivered_first_job(self):
        result = report.summarize(reversed(ledger()), pod_usd_per_hour=7.2)
        self.assertTrue(result["primary_pass_zero"])
        main = result["campaigns"]["main"]
        self.assertEqual(main["pilot"], dict(dataset="book0", choice=2, lr=.00075))
        p = main["methods"]["pilot"]
        self.assertEqual(p["total"]["seconds"], 174)
        self.assertEqual(p["total"]["fits"], 29)
        self.assertEqual(p["total"]["routing_s"], 6)
        self.assertAlmostEqual(p["total"]["usd"], .174)
        self.assertAlmostEqual(p["per_job"]["usd"], .174/24)
        fixed = p["vs"]["fixed2"]
        self.assertEqual(fixed["first_cumulative_job"], dict(parity=3, half_cost=15, half_cost_no_loss=15))
        self.assertEqual((fixed["better"], fixed["worse"], fixed["ties"]), (24,0,0))
        self.assertEqual(fixed["test_delta"], -.125)
        self.assertEqual(fixed["seconds_saving"], 1-174/384)
        self.assertEqual(fixed["targets_saving"], 1-174/384)
        self.assertEqual(fixed["all_targets_saving"], 1-198/408)
        self.assertEqual(p["vs"]["wide6"]["same_weights"], 24)
        self.assertFalse(p["vs"]["default"]["pass_zero"])
        self.assertEqual(result["total"]["searches"], 96)
        self.assertEqual(result["total"]["fits"], 245)
        self.assertEqual(result["campaigns"]["stress"]["status"], "not_run")

    def test_separate_stress_prefix_and_unchanged_main(self):
        main = report.summarize(ledger())["campaigns"]["main"]
        for count in (1, 5, 12):
            result = report.summarize(ledger(count))
            self.assertEqual(main, result["campaigns"]["main"])
            stress = result["campaigns"]["stress"]
            self.assertEqual(stress["jobs"], count)
            self.assertEqual(stress["status"], "complete" if count == 12 else "partial")
            self.assertEqual(stress["pilot"]["choice"], 4)
            self.assertFalse(stress["passes_both_references"])
            self.assertTrue(result["primary_pass_zero"])

    def test_reversal_after_first_crossing_and_separate_target_gate(self):
        for k in ("seconds", "targets"):
            rows = ledger()
            for row in rows:
                if row["ordinal"] == 23 and row["name"] == "pilot":
                    row[k] *= 5
            result = report.summarize(rows)
            fixed = result["campaigns"]["main"]["methods"]["pilot"]["vs"]["fixed2"]
            self.assertEqual(fixed["first_cumulative_job"]["half_cost"], 15)
            self.assertFalse(fixed["pass_"+k])
            self.assertTrue(fixed["pass_loss"])
            self.assertFalse(result["primary_pass_zero"])

    def test_small_positive_test_difference_is_a_failure(self):
        rows = ledger()
        for row in rows:
            if row["name"] == "fixed2":
                row["test_loss"] = .99999
        result = report.summarize(rows)
        fixed = result["campaigns"]["main"]["methods"]["pilot"]["vs"]["fixed2"]
        self.assertEqual(fixed["worse"], 24)
        self.assertIsNone(fixed["first_cumulative_job"]["half_cost_no_loss"])
        self.assertFalse(fixed["pass_loss"])
        self.assertFalse(result["primary_pass_zero"])

    def test_malformed_or_unpaired_ledgers_are_rejected(self):
        rows = ledger(4)
        for data in (rows[4:], rows[:-1], rows+rows[:1], rows[:-12]+rows[-8:]):
            with self.assertRaises(ValueError):
                report.summarize(data)
        for bad in (dict(ordinal=1), dict(gpu=1), dict(dataset="unknown"), dict(seed=55),
                    dict(routing_s=37), dict(lr=.1), dict(weights="bad"), dict(fits=1),
                    dict(test_loss=float("nan")), dict(seconds=-1), dict(targets=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                report.summarize([dict(rows[0], **bad), *rows[1:]])
        rows[4].update(choice=5, lr=.0031)
        with self.assertRaises(ValueError):
            report.summarize(rows)

    def test_export_and_telemetry_uses_actual_price(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for name in ("freeze", "verified"):
                (root/(name+".json")).write_text("{}")
            (root/"telemetry.csv").write_text("2026/12/31 12:00:00.000, 0, 85 %\n"
                                               "2026/12/31 12:01:00.000, 1, 95 %\n")
            (root/"attempts").mkdir()
            (root/"attempts"/"failed.json").write_text("{}")
            mock = SimpleNamespace(ROOT=root, audit=ledger)
            out = root/"report"
            with patch("scripts.firstjob_queue", mock, create=True), patch.object(report, "OUT", out), \
                    patch("builtins.print"):
                report.run(6.)
            result = json.loads((out/"firstjob.json").read_text())
            self.assertTrue(result["requires_cost_reconciliation"])
            self.assertEqual(result["estimated_window_usd"], .1)
            self.assertEqual(result["telemetry"]["0"]["mean_utilization"], 85)
            with (out/"firstjob-searches.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 96)
