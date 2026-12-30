"""Mechanical checks only. No experimental measurements."""
import json
import math
import unittest

import numpy as np

from scripts import overnight_stats as stats


def ledger():
    rows = []
    for i in range(24):
        for menu in ("rate", "optimizer"):
            for arch in ("gelu", "swiglu"):
                for seed in (10, 20):
                    for j, name in enumerate((*stats.CONTROLS, "candidate")):
                        rows.append(dict(dataset=f"w{i:02}", architecture=arch, menu=menu, seed=seed,
                                         name=name, choice=j, test_loss=2.-.01*(name=="candidate"),
                                         search_s=(6., 7., 4., 2.5)[j], deployment_s=1.,
                                         search_targets=250 if j == 3 else 600, deployment_targets=100))
    return rows


class StatsTests(unittest.TestCase):
    def test_at_half_includes_deployment_and_grid_is_descriptive(self):
        rows = ledger()
        result = stats.summarize(rows)
        self.assertEqual(result, stats.summarize(reversed(rows)))
        json.dumps(result, allow_nan=False)
        c = result["rate"]["candidate"]
        self.assertEqual((c["works"], c["contexts"]), (24, 96))
        self.assertAlmostEqual(c["usd"], 3.5*4.39/7200)
        self.assertTrue(c["pass_both"])
        self.assertTrue(c["family_pass"])
        self.assertTrue(c["zero_margin_both"])
        self.assertTrue(c["bootstrap_pass_both"])
        self.assertFalse(c["vs"]["grid6"]["pass_all"])
        self.assertFalse(c["vs"]["grid6"]["family_pass"])
        v = c["vs"]["reuse6"]
        self.assertEqual((v["wins"], v["ties"], v["losses"]), (24, 0, 0))
        self.assertEqual(v["targets_saving"], .5)
        self.assertEqual(v["seconds_saving"], .5)
        self.assertEqual(v["seconds_half_upper"], 0.)
        self.assertEqual(v["targets_half_upper"], 0.)

    def test_four_claim_gate_is_additive_and_stricter(self):
        rows = ledger()
        for r in rows:
            if r["name"] == "candidate":
                sign = 1 if int(r["dataset"][1:]) < 12 else -1
                r.update(test_loss=2.0028+.0048*sign, search_s=2.05+.98*sign, search_targets=205+98*sign)
        c = stats.summarize(rows)["rate"]["candidate"]
        v = c["vs"]["reuse6"]
        self.assertTrue(v["pass_all"])
        self.assertTrue(c["pass_both"])
        self.assertFalse(v["family_pass"])
        self.assertFalse(c["family_pass"])
        for label, mean, amplitude in (("test", .0028, .0048), ("seconds", -.45, .98), ("targets", -45, 98)):
            self.assertAlmostEqual(v[f"family_{label}_upper"], mean+2.397875064657099*amplitude/math.sqrt(23))

    def test_mixed_horizons_and_direct_deployment(self):
        rows = ledger()
        additions = []
        for r in rows:
            if r["name"] == "candidate":
                for name in ("budget1", "direct"):
                    additions.append(dict(r, name=name, search_s=0., search_targets=0))
                additions.append(dict(r, name="patience6", search_s=4., deployment_s=.5,
                                      search_targets=480, deployment_targets=60))
                additions.append(dict(r, name="stop", search_s=1., deployment_s=.5,
                                      search_targets=100, deployment_targets=50))
        rows.extend(additions)
        controls = (*stats.CONTROLS, "patience6")
        primary = (*stats.PRIMARY, "patience6")
        result = stats.summarize(rows, controls=controls, primary=primary)["optimizer"]
        self.assertEqual(set(result["stop"]["vs"]), set(controls))
        self.assertTrue(result["stop"]["family_pass"])
        self.assertFalse(result["candidate"]["family_pass"])
        self.assertFalse(result["candidate"]["pass_both"])
        self.assertTrue(result["candidate"]["vs"]["gp6"]["family_pass"])
        self.assertFalse(result["candidate"]["vs"]["patience6"]["family_pass"])
        for name in ("budget1", "direct"):
            self.assertEqual(result[name]["total_targets"], 100)
            self.assertEqual(result[name]["total_s"], 1.)
        pair = [r for r in rows if r["name"] in ("stop", "patience6")]
        one = stats.summarize(pair, controls="patience6", primary="patience6")["optimizer"]["stop"]
        self.assertEqual(one["vs"]["patience6"], result["stop"]["vs"]["patience6"])
        with self.assertRaisesRegex(ValueError, "Unequal deployment"):
            stats.summarize(rows)
        rows[0].update(search_targets=540, deployment_targets=90)
        with self.assertRaisesRegex(ValueError, "Unequal deployment"):
            stats.summarize(rows, controls=controls, primary=primary)

    def test_invalid_direct_deployment_or_primary_set(self):
        rows = ledger()
        for edit in (dict(search_targets=0), dict(name="budget1", search_targets=-1),
                     dict(name="direct", search_s=-1), dict(name="direct", deployment_s=0.)):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "Invalid measurement"):
                stats.summarize([dict(rows[3], **edit), *rows[:3], *rows[4:]])
        for primary in ((), ("gp6", "gp6"), ("missing",)):
            with self.subTest(primary=primary), self.assertRaisesRegex(ValueError, "Invalid primary"):
                stats.summarize(rows, primary=primary)

    def test_pairing_architectures_and_whole_book_bootstrap(self):
        rows = ledger()
        for r in rows:
            if r["name"] == "candidate" and r["menu"] == "optimizer":
                i = int(r["dataset"][1:])
                # Exact fractions cancel the large opposing architecture offsets.
                r["test_loss"] = 2. + (i-6)/2048 + (.25 if r["architecture"] == "gelu" else -.25)
        c = stats.summarize(rows)["optimizer"]["candidate"]
        v = c["vs"]["reuse6"]
        delta = (np.arange(24)-6)/2048
        width = 2.06865761 * delta.std(ddof=1) / math.sqrt(24)
        self.assertEqual((v["wins"], v["ties"], v["losses"]), (6, 1, 17))
        self.assertAlmostEqual(v["test_delta"], delta.mean())
        self.assertAlmostEqual(v["test_upper"], delta.mean()+width)
        self.assertAlmostEqual(v["test_ci95"][0], delta.mean()-width)
        samples = np.random.default_rng(123041).integers(24, size=(20000, 24))
        self.assertAlmostEqual(v["bootstrap"]["test_upper"], np.quantile(delta[samples].mean(1), .975))
        self.assertTrue(c["pass_both"])
        self.assertFalse(c["zero_margin_both"])

    def test_savings_needs_upper_limit_and_both_references(self):
        rows = ledger()
        for r in rows:
            if r["menu"] == "rate":
                if r["name"] == "reuse6":
                    r["search_s"] = 7. if r["dataset"] != "w00" else 13.
                if r["name"] == "gp6":
                    r["search_s"] = 6.
                if r["name"] == "candidate":
                    r["search_s"] = 2. if r["dataset"] != "w00" else 9.
                    r["search_targets"] = 240 if r["dataset"] != "w00" else 400
            if r["menu"] == "optimizer" and r["name"] == "gp6":
                r["test_loss"] = 1.98
        results = stats.summarize(rows)
        c = results["rate"]["candidate"]
        v = c["vs"]["reuse6"]
        self.assertAlmostEqual(v["seconds_saving"], 1-(3*23+10)/(8*23+14))
        self.assertTrue(v["pass_seconds"])
        self.assertGreater(v["targets_saving"], .5)
        self.assertFalse(v["pass_targets"])
        self.assertGreater(c["vs"]["gp6"]["seconds_saving"], .5)
        self.assertFalse(c["vs"]["gp6"]["pass_seconds"])
        self.assertFalse(c["pass_both"])
        other = results["optimizer"]["candidate"]
        self.assertTrue(other["vs"]["reuse6"]["pass_all"])
        self.assertFalse(other["vs"]["gp6"]["pass_loss"])
        self.assertFalse(other["pass_both"])

    def test_invalid_or_unmatched_rows(self):
        rows = ledger()
        bad = [rows[1:], rows+[rows[0]], rows[16:], [r for r in rows if r["menu"] != "rate"],
               [r for r in rows if r["name"] != "grid6"], [r for r in rows if r["dataset"] != "w23"]]
        for edit in (dict(test_loss=math.nan), dict(choice=13), dict(search_s=0),
                     dict(search_targets=601), dict(deployment_targets=0)):
            bad.append([dict(rows[0], **edit), *rows[1:]])
        for i, trial in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                stats.summarize(trial)
