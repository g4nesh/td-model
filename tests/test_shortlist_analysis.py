"""Test cluster weights, paired uncertainty, measurement eligibility and drift."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import shortlist_analysis as analysis


def pilot():
    rows = []
    for tier in analysis.TIERS:
        extra = ("live48", "blind48", "early48") if tier == "agent" else ("live3", "blind3", "early3")
        policies = ("plan3", "plan2", "reuse6", "gp6", "qwen3", "qwen_plan3", *extra)
        for i in range(12):
            for seed in (1, 2):
                for choice, policy in enumerate(policies):
                    fits = analysis.FITS[policy]
                    search = float(fits) + (1. if i == 0 and policy == "plan3" else 0.)
                    for deploy in (11, 12, 13):
                        test = 2.0 + deploy/1000
                        if policy == "plan3":
                            test += i/10000 + (.001 if tier == "novel" else 0.)
                        rows.append(dict(key=f"{tier}-{i}-{seed}", dataset=f"b{i:02}", tier=tier, seed=seed,
                                         deploy_seed=deploy, parameters=1825280, train_bytes=60000,
                                         policy=policy, choice=choice, fits=fits, search_s=search,
                                         deploy_s=1., total_s=search+1., usd=.01*(search+1.),
                                         input_tokens=100 if policy.startswith("qwen") else 0,
                                         output_tokens=3 if policy.startswith("qwen") else 0,
                                         test=test, validation=2.01,
                                         live=policy in ("plan3", "plan2", "reuse6", "gp6", "live3", "live48")))
    return rows


class PilotTests(unittest.TestCase):
    def test_work_paired_statistics(self):
        rows = pilot()
        methods, info = analysis.analyze(rows)
        summary = next(r for r in methods if (r["tier"], r["policy"]) == ("main", "plan3"))
        self.assertEqual((summary["books"], summary["searches"], summary["deployments"]), (12, 48, 144))
        self.assertEqual(summary["searches"], summary["live_searches"])
        self.assertAlmostEqual(summary["search_s"], 3+1/12)
        self.assertNotIn("live48", info["tiers"]["main"])  # agent-only controls stay separate
        self.assertIn("blind48", info["tiers"]["agent"]["live48"])
        pair = info["tiers"]["main"]["plan3"]["reuse6"]
        diff = np.arange(12)/10000 + .0005
        self.assertAlmostEqual(pair["test_delta"], diff.mean())
        self.assertAlmostEqual(pair["test_upper95_t"], diff.mean()+1.7958848187040437*diff.std(ddof=1)/math.sqrt(12))
        samples = np.random.default_rng(analysis.SEED).integers(12, size=(20000, 12))
        self.assertAlmostEqual(pair["test_upper95_boot"], np.quantile(diff[samples].mean(axis=1), .95))
        self.assertTrue(pair["pilot_pass"])
        self.assertEqual((pair["wins"], pair["ties"], pair["losses"]), (0, 0, 12))
        self.assertFalse(pair["half_search"])
        self.assertAlmostEqual(pair["search_saving"], 1-37/72)
        self.assertAlmostEqual(pair["total_saving"], 1-49/84)
        self.assertTrue(info["decisions"]["main"]["plan2"]["half_total"])
        self.assertFalse(info["tiers"]["main"]["plan3"]["qwen3"]["all_live"])
        self.assertFalse(info["tiers"]["main"]["plan3"]["qwen3"]["pilot_pass"])

    def test_ratio_of_sums_and_cap_failure(self):
        rows = pilot()
        for r in rows:
            if r["policy"] == "gp6" and r["dataset"] == "b11":
                r.update(search_s=18., total_s=19., usd=.19, over_search=1)
            if r["policy"] == "plan2" and r["tier"] == "novel":
                r["test"] += .012
        methods, info = analysis.analyze(rows)
        gp = next(r for r in methods if (r["tier"], r["policy"]) == ("main", "gp6"))
        self.assertEqual(gp["over_search"], 4)
        pair = info["tiers"]["main"]["plan3"]["gp6"]
        self.assertAlmostEqual(pair["search_saving"], 1-37/84)
        self.assertGreater(pair["search_saving"], .50)
        self.assertFalse(pair["within_caps"])
        self.assertFalse(info["decisions"]["main"]["plan3"]["pilot_pass"])
        self.assertFalse(info["decisions"]["main"]["plan2"]["noninferior"])

    def test_reject_drift(self):
        rows = pilot()
        bad = [rows[1:], rows+[rows[0]], [r for r in rows if r["dataset"] != "b01"],
               [r for r in rows if r["key"] != "agent-11-2"]]
        for patch in (dict(choice=2), dict(test=math.nan), dict(total_s=99), dict(fits=2),
                      dict(deploy_seed=1), dict(deploy_seed=100), dict(live="false")):
            bad.append([dict(rows[0], **patch), *rows[1:]])
        for i, changed in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                analysis.analyze(changed)

    def test_export_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            _, info = analysis.export(reversed(pilot()), p)
            self.assertEqual(info, json.loads((p/"contrasts.json").read_text()))
            analysis.export(analysis.read_rows(p/"decisions.csv"), p, write=False)
            (p/"methods.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Analysis drift"):
                analysis.export(analysis.read_rows(p/"decisions.csv"), p, write=False)
            self.assertEqual((p/"methods.csv").read_text(), "changed")
