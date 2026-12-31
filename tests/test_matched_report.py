"""Synthetic accounting and pairing tests. No training or outcome files needed."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import matched_report as report


def ledger():
    rows, fees = [], []
    for j, model in enumerate(report.MODELS):
        for rep in report.REPS:
            amount = 24*(1+j+2*rep)
            fees.append(dict(rep=rep, model=model, seconds=amount, targets=10*amount, eval_targets=48))
            for i in range(24):
                for index, name in enumerate(report.NAMES):
                    seconds = 16+2*j if name in report.REFERENCES else 6
                    rows.append(dict(dataset=f"book{i:02}", model=model, name=name, rep=rep,
                                     seed=j*100+i*2+rep, gpu=(i+rep)%2, seconds=seconds, targets=seconds*10,
                                     eval_targets=20, test_loss=2., choice=index, pct=20, lr=.00175,
                                     window=2+rep, fits=int(name[-1]), weights=f"{index:064x}", validation=2.))
    return rows, fees


class MatchedReportTests(unittest.TestCase):
    def test_full_setup_charge_per_policy_and_book_pairing(self):
        rows, fees = ledger()
        result = report.summarize(reversed(rows), reversed(fees), pod_usd_per_hour=5.)
        self.assertTrue(result["primary_pass"])
        self.assertTrue(result["primary_pass_zero"])
        self.assertFalse(result["primary_pass_including_eval"])
        for name, method in result["methods"].items():
            if name not in report.CALIBRATED:
                for key, value in method["warm"].items():
                    self.assertEqual(method[key], value)
                continue
            self.assertEqual((method["seconds"], method["targets"], method["eval_targets"],
                              method["all_targets"]), (8.5, 85, 22, 107))
            self.assertEqual(method["warm"]["seconds"], 6.)
            self.assertAlmostEqual(method["usd"], 8.5*5/7200)
            self.assertEqual(method["decisions"], 96)
            self.assertEqual(method["half_cost_no_loss_books_all_refs"], 24)
            for ref in report.REFERENCES:
                v = method["vs"][ref]
                self.assertEqual(v["ties"], 24)
                self.assertEqual(v["jobs_to_half_cost"], {"seconds": 24, "targets": 24})
                self.assertEqual(v["seconds_ratio_upper"], .5)
                self.assertFalse(v["pass_all_targets"])
            for j, model in enumerate(report.MODELS):
                m = result["by_model"][model]["methods"][name]
                self.assertEqual(m["seconds"], 8+j)
                self.assertEqual([r["seconds"] for r in m["by_rep"]], [7+j, 9+j])
                self.assertEqual(m["window_counts"], {"1": 0, "2": 24, "3": 24})
        self.assertEqual(result["total"]["searches"], 960)
        self.assertEqual(result["total"]["seconds"], sum(r["seconds"] for r in rows+fees))
        self.assertEqual(result["total"]["fits"], sum(r["fits"] for r in rows)+48)

    def test_favorable_pooled_and_diagnostic_results_cannot_override_failed_model(self):
        rows, fees = ledger()
        for r in rows:
            if r["name"] == "fixed2":
                r["seconds"] += 4 if r["model"] == "s640" else -1
        result = report.summarize(rows, fees)
        self.assertFalse(result["primary_pass"])
        self.assertTrue(result["by_model"]["s640"]["primary_pass"])
        self.assertFalse(result["by_model"]["g768"]["primary_pass"])
        self.assertTrue(result["methods"]["matched2"]["vs"]["fixed2"]["pass_all"])
        methods = result["by_model"]["g768"]["methods"]
        self.assertTrue(methods["prior1"]["vs"]["fixed2"]["pass_all"])
        self.assertTrue(methods["matched2"]["vs"]["wide6"]["pass_all"])
        self.assertFalse(methods["matched2"]["vs"]["fixed2"]["pass_seconds"])

    def test_paired_t_bound_averages_seeds_before_inference(self):
        rows, fees = ledger()
        for r in rows:
            if r["name"] == report.PRIMARY:
                i = int(r["dataset"][-2:])
                r["test_loss"] += (i-8)/1024+(2*r["rep"]-1)/4
        result = report.summarize(rows, fees)
        self.assertFalse(result["primary_pass"])
        for scope in [result, *result["by_model"].values()]:
            for v in scope["methods"][report.PRIMARY]["vs"].values():
                self.assertEqual((v["wins"], v["ties"], v["losses"]), (8, 1, 15))
                self.assertAlmostEqual(v["test_upper"], (3.5+1.713871527747048*math.sqrt(50/24))/1024)
                self.assertFalse(v["pass_loss"])

    def test_strict_no_increase_is_separate_from_margin(self):
        rows, fees = ledger()
        for r in rows:
            r["test_loss"] = .007 if r["name"] == report.PRIMARY else .005
        result = report.summarize(rows, fees)
        self.assertTrue(result["primary_pass"])
        self.assertFalse(result["primary_pass_zero"])
        for r in rows:
            if r["name"] == "wide6":
                r["test_loss"] = .002
        self.assertFalse(report.summarize(rows, fees)["primary_pass"])

    def test_bad_or_partial_ledger_errors(self):
        rows, fees = ledger()
        for bad in (dict(rep=False), dict(name="unknown"), dict(model="extra"), dict(gpu=1),
                    dict(seed=2), dict(dataset=""), dict(test_loss=math.inf), dict(weights=""),
                    dict(window=4), dict(fits=1), dict(choice=rows[1]["choice"]), dict(seconds=0.)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                report.summarize([dict(rows[0], **bad), *rows[1:]], fees)
        for data, charges in [(rows, fees+fees), (rows, fees[1:]), (rows[1:], fees),
                              (rows+[rows[0]], fees), (rows, [dict(fees[0], targets=0), *fees[1:]])]:
            with self.assertRaises(ValueError):
                report.summarize(data, charges)

    def test_export_reports_overhead_rate_and_telemetry(self):
        rows, fees = ledger()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"freeze.json").write_text("{}")
            (root/"telemetry.csv").write_text("timestamp,index,utilization\n"
                "2026/12/30 12:00:00.000, 0, 85 %\n2026/12/30 12:01:00.000, 1, 95 %\n")
            fake = SimpleNamespace(ROOT=root, audit=lambda: (rows, fees), sha=lambda p: p.name,
                                   read=lambda p: {"results": []})
            out = root/"report"
            with patch("scripts.matched_queue", fake, create=True), patch.object(report, "OUT", out), \
                    patch("builtins.print"):
                report.run(6.)
            result = json.loads((out/"matched.json").read_text())
            self.assertEqual((out/"matched-freeze.json").read_text(), "{}")
            self.assertEqual(result["estimated_window_usd"], .1)
            self.assertEqual(result["telemetry"]["0"]["mean_utilization"], 85.)
            with (out/"matched-searches.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 960)
