"""Synthetic calibration bills and held-out decisions for the cold-start audit."""
import json
import math
import unittest

from scripts import cold_stats as stats


def ledger():
    rows = []
    setup = []
    for rep in range(3):
        setup.append(dict(rep=rep, seconds=24.*(rep+1), targets=240*(rep+1), eval_targets=48*(rep+1)))
        for i in range(24):
            for name in stats.NAMES:
                cost = 16 if name == "wide6" else 6
                rows.append(dict(dataset=f"book{i:02d}", name=name, rep=rep, seconds=float(cost),
                                 targets=cost*10, eval_targets=20,
                                 test_loss=2.003 if name == "paired" else 2.))
    return rows, setup


class ColdTests(unittest.TestCase):
    def test_charge_entire_setup_to_each_calibrated_policy_once(self):
        rows, setup = ledger()
        result = stats.summarize(rows, setup)
        self.assertEqual(result, stats.summarize(reversed(rows), list(reversed(setup))))
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["works"], result["seeds_per_work"]), (24, 3))
        for name, m in result["methods"].items():
            if name not in ("paired", "single"):
                for key, value in m["warm"].items():
                    self.assertEqual(m[key], value)
                continue
            self.assertEqual((m["seconds"], m["targets"], m["eval_targets"], m["all_targets"]),
                             (8., 80., 24., 104.))
            self.assertAlmostEqual(m["usd"], 8*4.39/7200)
            self.assertEqual(m["warm"]["seconds"], 6.)
            self.assertAlmostEqual(m["warm"]["usd"], 6*4.39/7200)
            for i, rep in enumerate(m["by_rep"]):
                self.assertEqual(rep["rep"], i)
                self.assertEqual(rep["seconds"], 7.+i)
                self.assertEqual(rep["all_targets"], 92+12*i)
                self.assertEqual(rep["warm"]["targets"], 60)
                self.assertEqual(rep["vs"]["wide6"]["seconds_saving"], 1-(7+i)/16)
        self.assertTrue(result["primary_pass"])
        self.assertTrue(result["secondary_pass"])
        self.assertFalse(result["zero_margin"])
        self.assertTrue(result["methods"]["single"]["vs"]["wide6"]["zero_margin"])
        v = result["methods"]["paired"]["vs"]["wide6"]
        self.assertEqual((v["seconds_half_upper"], v["targets_half_upper"]), (0., 0.))
        self.assertEqual((v["seconds_saving"], v["targets_saving"]), (.5, .5))
        self.assertAlmostEqual(v["all_targets_saving"], 1-104/180)
        self.assertFalse(v["pass_all_targets"])
        self.assertAlmostEqual(v["test_upper"], .003)
        self.assertEqual(v["leave_one_out"]["passes"], 24)

    def test_pair_repetitions_before_work_level_inference(self):
        rows, setup = ledger()
        for r in rows:
            if r["name"] == "paired":
                i = int(r["dataset"][-2:])
                r["test_loss"] = 2. + (i-8)/1024 + (r["rep"]-1)/4
        result = stats.summarize(rows, setup)
        m = result["methods"]["paired"]
        v = m["vs"]["wide6"]
        self.assertEqual((v["wins"], v["ties"], v["losses"]), (8, 1, 15))
        self.assertEqual((v["worst_work"], v["worst_delta"]), ("book23", 15/1024))
        self.assertEqual((v["test_delta"], v["median_delta"]), (3.5/1024, 3.5/1024))
        self.assertAlmostEqual(v["test_upper"], (3.5+1.713871527747048*math.sqrt(50/24))/1024)
        self.assertLess(v["test_delta"], .005)
        self.assertFalse(result["primary_pass"])
        self.assertTrue(result["secondary_pass"])
        for j, rep in enumerate(m["by_rep"]):
            self.assertEqual(rep["vs"]["wide6"]["test_delta"], 3.5/1024+(j-1)/4)
        loo = v["leave_one_out"]
        self.assertEqual(loo["test_delta"], {"low": 3/1024, "high": 4/1024})
        # Fan out over 23 works. Dropping book00 leaves consecutive indices 1..23.
        self.assertAlmostEqual(loo["test_upper"]["high"], (4+1.717144374380242*math.sqrt(2))/1024)
        self.assertEqual(loo["passes"]+len(loo["failed_omissions"]), 24)

    def test_strict_quality_margin(self):
        rows, setup = ledger()
        for r in rows:
            r["test_loss"] = .01 if r["name"] == "paired" else .005
        result = stats.summarize(rows, setup)
        self.assertEqual(result["methods"]["paired"]["vs"]["wide6"]["test_upper"], .005)
        self.assertFalse(result["primary_pass"])

    def test_pooled_cost_and_baseline_variability_both_matter(self):
        for measure in ("seconds", "targets"):
            rows, setup = ledger()
            for r in rows:
                if r["name"] == "wide6":
                    r[measure] = (40 if r["dataset"] == "book00" else 15.2)*(10 if measure == "targets" else 1)
                    r[measure] = int(r[measure]) if measure == "targets" else float(r[measure])
            result = stats.summarize(rows, setup)
            v = result["methods"]["paired"]["vs"]["wide6"]
            self.assertAlmostEqual(v[measure+"_saving"], 1-8*24/(15.2*23+40))
            self.assertGreater(v[measure+"_saving"], .5)
            self.assertGreater(v[measure+"_half_upper"], 0.)
            self.assertFalse(v["pass_"+measure])
            self.assertFalse(result["primary_pass"])

    def test_fail_closed_on_unpaired_or_invalid_data(self):
        rows, setup = ledger()
        bad = [rows[1:], rows[6:], rows+[rows[0]], [r for r in rows if r["dataset"] != "book23"],
               [dict(r, dataset="other") for r in rows[:6]]+rows[6:]]
        for edit in (dict(name="other"), dict(rep=True), dict(rep=3), dict(rep=-1), dict(rep=1.),
                     dict(dataset=""), dict(dataset=None), dict(dataset=" book"), dict(test_loss=math.inf),
                     dict(test_loss=0.), dict(seconds=math.nan), dict(seconds=-1.), dict(targets=False),
                     dict(eval_targets=0), dict(eval_targets=1.), dict(targets=1.5), dict(extra=0)):
            bad.append([dict(rows[0], **edit), *rows[1:]])
        for i, data in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                stats.summarize(data, setup)
        bad_setup = [[], setup[1:], setup+[setup[0]], setup[:2]+setup[:1]]
        for edit in (dict(rep=3), dict(rep=False), dict(seconds=math.inf), dict(seconds=True),
                     dict(targets=-1), dict(eval_targets=0), dict(test_loss=2.)):
            bad_setup.append([dict(setup[0], **edit), *setup[1:]])
        for i, data in enumerate(bad_setup):
            with self.subTest(i=i), self.assertRaises(ValueError):
                stats.summarize(rows, data)
