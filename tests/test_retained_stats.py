"""Mechanical checks of the retained study using synthetic measurements."""
import json
import math
import unittest

from scripts import retained_stats as stats
from scripts.overnight_text import CONFIRMATION, expected_manifest


def ledger():
    rows = []
    for i, work in enumerate(CONFIRMATION):
        size = expected_manifest(work)["files"]["test.txt"]["bytes"]
        for j in range(3):
            for k, name in enumerate(stats.NAMES):
                blocks = (32, 40, 16, 12, 12, 20)[k]
                started = (6, 6, 3, 1, 1, 6)[k]
                rows.append(dict(dataset=work, seed=3*i+j, name=name,
                                 seconds=blocks*.5, targets=blocks*163840,
                                 eval_targets=(blocks+started+1)*16384 + (size-1)//64*64,
                                 test_loss=2. if name in stats.REFERENCES else 2.003,
                                 choice=k, pct=10+5*j))
    return rows


class RetainedTests(unittest.TestCase):
    def test_accounting_exact_half_and_distinct_zero_margin(self):
        rows = ledger()
        result = stats.summarize(rows)
        self.assertEqual(result, stats.summarize(reversed(rows)))
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["works"], result["seeds_per_work"]), (24, 3))
        self.assertTrue(result["primary_pass"])
        self.assertFalse(result["zero_loss_both"])
        m = result["methods"]["probe3pat"]
        self.assertEqual((m["seconds"], m["targets"], m["median_pct"]), (8., 16*163840, 15.))
        self.assertEqual(m["eval_targets"], sum(r["eval_targets"] for r in rows[2::6])/72)
        self.assertAlmostEqual(m["usd"], 8*4.39/7200)
        v = m["vs"]["patience6"]
        self.assertEqual((v["seconds_saving"], v["targets_saving"]), (.5, .5))
        self.assertEqual((v["seconds_half_upper"], v["targets_half_upper"]), (0., 0.))
        self.assertAlmostEqual(v["test_upper"], .003)
        self.assertEqual((v["wins"], v["ties"], v["losses"]), (0, 0, 24))
        for name in ("tuned1", "default1", "race6"):
            self.assertEqual(result["methods"][name]["vs"]["probe3pat"]["ties"], 24)

    def test_paired_within_work_then_between_works(self):
        rows = ledger()
        for r in rows:
            i, j = divmod(r["seed"], 3)
            r["test_loss"] = 2.+j/2
            if r["name"] == "probe3pat":
                r["test_loss"] += (i-8)/1024 + (j-1)/4
        result = stats.summarize(rows)
        v = result["methods"]["probe3pat"]["vs"]["wide6"]
        self.assertEqual((v["wins"], v["ties"], v["losses"]), (8, 1, 15))
        self.assertEqual((v["worst_work"], v["worst_delta"]), (CONFIRMATION[-1], 15/1024))
        # Sample variance of the integers 0,...,23 equals 50.
        self.assertAlmostEqual(v["test_upper"], (3.5 + 1.713871527747048*math.sqrt(50/24))/1024)
        self.assertLess(v["test_delta"], .005)
        self.assertFalse(v["pass_loss"])
        self.assertFalse(result["primary_pass"])

    def test_margin_itself_is_not_a_pass(self):
        rows = ledger()
        for r in rows:
            r["test_loss"] = .01 if r["name"] == "probe3pat" else .005
        result = stats.summarize(rows)
        self.assertEqual(result["methods"]["probe3pat"]["vs"]["wide6"]["test_upper"], .005)
        self.assertFalse(result["primary_pass"])

    def test_cost_uncertainty_and_ratio_of_pooled_costs(self):
        rows = ledger()
        for r in rows:
            if r["name"] == "patience6":
                large = r["dataset"] == CONFIRMATION[0]
                r["seconds"] = 40. if large else 15.2
                blocks = 68 if large else 31
                r["targets"] = blocks*163840
                r["eval_targets"] += (blocks-32)*16384
        result = stats.summarize(rows)
        a = result["methods"]["probe3pat"]["vs"]
        v = a["patience6"]
        self.assertAlmostEqual(v["seconds_saving"], 1-8*24/(15.2*23+40))
        self.assertAlmostEqual(v["targets_saving"], 1-16*24/(31*23+68))
        for label in ("seconds", "targets"):
            self.assertGreater(v[label+"_saving"], .5)
            self.assertGreater(v[label+"_half_upper"], 0.)
            self.assertFalse(v["pass_"+label])
        self.assertTrue(a["wide6"]["pass_all"])
        self.assertFalse(result["primary_pass"])

    def test_require_both_references_and_all_endpoints(self):
        for measure in ("seconds", "targets", "test_loss"):
            rows = ledger()
            for r in rows:
                if r["name"] == "probe3pat":
                    r["test_loss"] = 2.
                if r["name"] == "wide6":
                    if measure == "seconds":
                        r["seconds"] = 15.
                    elif measure == "targets":
                        r["targets"] = 30*163840
                        r["eval_targets"] -= 10*16384
                    else:
                        r["test_loss"] = 1.994
            result = stats.summarize(rows)
            a = result["methods"]["probe3pat"]["vs"]
            self.assertTrue(a["patience6"]["pass_all"])
            self.assertFalse(a["wide6"]["pass_all"])
            self.assertFalse(result["primary_pass"])
            self.assertEqual(result["zero_loss_both"], measure != "test_loss")

    def test_invalid_or_incomplete_ledgers_fail_closed(self):
        rows = ledger()
        bad = [rows[1:], rows[6:], rows[18:], rows+[rows[0]],
               [dict(r, seed=0) for r in rows[18:24]] + rows[:18] + rows[24:],
               [dict(r, dataset="other") for r in rows[:18]] + rows[18:]]
        for edit in (dict(name="unknown"), dict(seed=17), dict(seed=False), dict(seed=-1),
                     dict(choice=12), dict(choice=False), dict(pct=0), dict(pct=6), dict(pct=105),
                     dict(test_loss=math.inf), dict(test_loss=0.), dict(seconds=math.nan),
                     dict(seconds=-1.), dict(targets=0), dict(targets=1.5), dict(eval_targets=False),
                     dict(eval_targets=0), dict(extra=True), dict(targets=1),
                     dict(eval_targets=rows[0]["eval_targets"]-16384),
                     dict(targets=121*163840), dict(choice=2)):
            bad.append([dict(rows[0], **edit), *rows[1:]])
        for i, attempt in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                stats.summarize(attempt)
