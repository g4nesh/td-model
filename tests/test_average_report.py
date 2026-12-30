"""Synthetic ledger checks for the fresh-seed checkpoint-averaging study."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import average_report as report


def ledger():
    rows, overhead = [], []
    for rep in (0, 1):
        overhead.append(dict(rep=rep, seconds=24.*(1+2*rep), targets=240*(1+2*rep), eval_targets=48))
        for i in range(24):
            for name in report.NAMES:
                wide = name in report.REFERENCES
                rows.append(dict(dataset=f"book{i:02d}", name=name, seed=2*i+rep, gpu=(i+rep)%2, rep=rep,
                                 seconds=16. if wide else 6., targets=160 if wide else 60, eval_targets=20,
                                 test_loss=2., choice=0, pct=20, lr=.0026, fits=6 if wide else 1,
                                 window=2+rep if name.endswith("Avg") else 1, weights="ab"*32, validation=2.))
    return rows, overhead


class AverageReportTests(unittest.TestCase):
    def test_exact_half_charges_and_per_rep(self):
        rows, setup = ledger()
        result = report.summarize(rows, setup)
        self.assertEqual(result, report.summarize(reversed(rows), reversed(setup)))
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["primary_pass"])
        self.assertTrue(result["primary_pass_zero"])
        self.assertEqual(result["half_cost_no_loss_books_all_refs"], 24)
        for name, m in result["methods"].items():
            if name not in ("single", "singleAvg"):
                for k, v in m["warm"].items():
                    self.assertEqual(m[k], v)
                continue
            self.assertEqual((m["seconds"], m["targets"], m["eval_targets"], m["all_targets"]),
                             (8., 80., 22., 102.))
            self.assertAlmostEqual(m["usd"], 8*4.39/7200)
            self.assertEqual(m["warm"]["seconds"], 6.)
            for v in m["vs"].values():
                self.assertEqual((v["seconds_saving"], v["targets_saving"]), (.5, .5))
                self.assertEqual((v["seconds_half_upper"], v["targets_half_upper"]), (0., 0.))
                self.assertEqual((v["seconds_ratio_upper"], v["targets_ratio_upper"]), (.5, .5))
                self.assertFalse(v["pass_all_targets"])
            for j, r in enumerate(m["by_rep"]):
                self.assertEqual((r["rep"], r["seconds"], r["targets"]), (j, 7+2*j, 70+20*j))
                self.assertEqual(r["vs"]["wideAvg"]["pass_all"], j == 0)
        primary = result["methods"]["singleAvg"]
        self.assertEqual(primary["window_counts"], {"1": 0, "2": 24, "3": 24})
        self.assertEqual(primary["ablations"]["single"]["ties"], 24)
        self.assertLess(primary["ablations"]["defaultAvg"]["seconds_saving"], 0.)

    def test_pair_seeds_within_each_work_and_intersect_observed_successes(self):
        rows, setup = ledger()
        for row in rows:
            if row["name"] == "singleAvg":
                i = int(row["dataset"][-2:])
                row["test_loss"] += (i-8)/1024 + (2*row["rep"]-1)/4
            if row["name"] == "wide6" and row["dataset"] == "book00":
                row["seconds"] = 15.
            if row["name"] == "wideAvg" and row["dataset"] == "book01":
                row["seconds"] = 15.
        result = report.summarize(rows, setup)
        self.assertFalse(result["primary_pass"])
        self.assertEqual(result["half_cost_no_loss_books_all_refs"], 7)
        for v in result["methods"]["singleAvg"]["vs"].values():
            self.assertEqual((v["wins"], v["ties"], v["losses"]), (8, 1, 15))
            self.assertEqual(v["half_cost_no_loss_books"], 8)
            self.assertAlmostEqual(v["test_delta"], 3.5/1024)
            self.assertAlmostEqual(v["test_upper"], (3.5+1.713871527747048*math.sqrt(50/24))/1024)
            self.assertFalse(v["pass_loss"])
            self.assertGreater(v["seconds_ratio_upper"], .5)

    def test_both_references_and_stricter_zero(self):
        rows, setup = ledger()
        for row in rows:
            row["test_loss"] = .007 if row["name"] == "singleAvg" else .005
        result = report.summarize(rows, setup)
        self.assertTrue(result["primary_pass"])
        self.assertFalse(result["zero_loss_both"])
        self.assertFalse(result["primary_pass_zero"])
        for row in rows:
            if row["name"] == "wideAvg":
                row["test_loss"] = .002
        result = report.summarize(rows, setup)
        vs = result["methods"]["singleAvg"]["vs"]
        self.assertTrue(vs["wide6"]["pass_all"])
        self.assertEqual(vs["wideAvg"]["test_upper"], .005)
        self.assertFalse(result["primary_pass"])

    def test_ratio_of_pooled_costs_and_unbounded_case(self):
        rows, setup = ledger()
        for row in rows:
            if row["name"] == "wide6":
                row["seconds"] = 1000. if row["dataset"] == "book00" else 15.
        result = report.summarize(rows, setup)
        v = result["methods"]["singleAvg"]["vs"]["wide6"]
        self.assertAlmostEqual(v["seconds_saving"], 1-8*24/(1000+15*23))
        self.assertIsNone(v["seconds_ratio_upper"])
        self.assertFalse(v["pass_seconds"])
        self.assertFalse(result["primary_pass"])

    def test_reject_malformed_ledgers(self):
        rows, setup = ledger()
        bad = [rows[1:], rows+[rows[0]], [r for r in rows if r["dataset"] != "book23"],
               [dict(r, seed=1) for r in rows[:5]]+rows[5:]]
        for edit in (dict(rep=False), dict(name="unknown"), dict(seed=1), dict(gpu=1), dict(dataset=""),
                     dict(seconds=math.inf), dict(targets=61), dict(lr=.0001), dict(eval_targets=0),
                     dict(test_loss=math.nan), dict(extra=True), dict(window=2), dict(fits=2)):
            bad.append([dict(rows[0], **edit), *rows[1:]])
        for j, data in enumerate(bad):
            with self.subTest(j=j), self.assertRaises(ValueError):
                report.summarize(data, setup)
        for entries in (setup[1:], setup+setup, [dict(setup[0], seconds=0.), setup[1]]):
            with self.assertRaises(ValueError):
                report.summarize(rows, entries)

    def test_report_exports_and_physical_calibration_counted_once(self):
        rows, setup = ledger()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"freeze.json").write_text("{}")
            (root/"telemetry.csv").write_text("timestamp,index,utilization\n"
                "2026/12/30 12:00:00.000, 0, 85 %\n2026/12/30 12:01:00.000, 1, 95 %\n")
            fake = SimpleNamespace(ROOT=root, audit=lambda: (rows, setup), sha=lambda p: p.name,
                                   read=lambda p: {"results": [{"lr": .0026}]*2})
            out = root/"report"
            with patch("scripts.average_queue", fake, create=True), patch.object(report, "OUT", out), \
                    patch("builtins.print"):
                report.run()
            result = json.loads((out/"average.json").read_text())
            self.assertEqual((out/"average-freeze.json").read_text(), "{}")
            self.assertEqual(result["total"]["fits"], 48*15+24)
            self.assertEqual(result["total"]["seconds"], 48*50+96)
            self.assertEqual(result["telemetry"]["0"]["mean_utilization"], 85.)
            self.assertAlmostEqual(result["estimated_window_usd"], 4.39/60)
            with (out/"average-searches.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 240)
