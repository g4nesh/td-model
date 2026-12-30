"""Paired post-run summaries from small in-memory receipt fixtures."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import overnight_diagnostics as diag


def fixture():
    rows, files = [], {}
    for menu in ("rate", "optimizer"):
        for j, (book, size) in enumerate((("a", 60_000), ("b", 180_000))):
            for arch in ("gelu", "swiglu"):
                key = f"{book}-{menu}-{arch}"
                start = j
                expanded = not (book == "a" and arch == "gelu")
                second = start+4
                pool = [start+k for k in (0, 1, 4, 5, 8, 9)]
                # Work A misses the third quartet. Work B has a within-group
                # miss on GELU and no opportunity on SwiGLU.
                best = start+(8 if book == "a" else 1 if arch == "gelu" else 0)
                # Probe beats plan by .25 on work A and loses .125 on B.
                for name in diag.REQUIRED:
                    i = start
                    if name in ("reuse6", "adaptive"):
                        i = best if expanded or name == "reuse6" else start
                    if name == "probe20":
                        i = second
                    seen = [0]*12
                    seen[start] = seen[second] = 100
                    if name == "reuse6" or (name == "adaptive" and expanded):
                        for candidate in pool:
                            seen[candidate] = 100
                    if name in ("probe20", "random20", "lower20"):
                        seen[start+8] = 20
                    v = 2. if i == start else 1.75
                    valid = [3.]*19 + [v-.1 if expanded else v, v]
                    if i == second:
                        test = 1.75 if j == 0 else 2.125
                        fresh = 1.875 if j == 0 else 2.25
                    elif i == start:
                        test = fresh = 2.
                    else:
                        test = 2.5 if j == 0 and arch == "swiglu" else 1.75
                        fresh = 1.75
                    rows.append(dict(key=key, dataset=book, architecture=arch, train_bytes=size,
                                     menu=menu, seed=1, name=name, choice=i, pct=100, paid=sum(seen),
                                     search_s=sum(seen)/100, deployment_s=1.,
                                     search_targets=sum(seen)*32_768, deployment_targets=3_276_800,
                                     losses=[test]*3, test_loss=test))
                    files[Path("search")/key/f"{name}.json"] = dict(
                        name=name, key=key, choice=i, pct=100, seen=seen,
                        receipts={str(i): dict(validation=valid)})
                    for rep in (1, 2, 3):
                        files[Path("tests")/key/f"{i}-100-{rep}.json"] = dict(
                            key=key, choice=i, pct=100, repeat=rep, test_loss=test,
                            receipt=dict(validation=[fresh]*21))
    return rows, files


class Diagnostics(unittest.TestCase):
    def test_paired_contrasts_and_expansion(self):
        rows, files = fixture()
        with patch.object(diag, "read", files.__getitem__):
            report = json.loads(json.dumps(diag.analyze(rows, "."), allow_nan=False))
            self.assertEqual(report, diag.analyze(reversed(rows), "."))
        for menu in report.values():
            panel = menu["all"]
            self.assertEqual((panel["works"], panel["contexts"]), (2, 4))
            exp = panel["expansion"]
            self.assertEqual((exp["expanded"], exp["expanded_works"]), (3, 2))
            self.assertEqual((exp["missed"], exp["recovered"], exp["expanded_no_gain"]), (3, 2, 1))
            self.assertEqual((exp["missed_group"], exp["recovered_group"]), (2, 1))
            self.assertEqual((exp["test_wins"], exp["test_losses"], exp["missed_test_win"]), (1, 1, 1))
            self.assertEqual(exp["recovered_group_test_wins"], 0)
            self.assertEqual(panel["adaptive_vs_plan2"]["fresh_test_reversals"], 1)
            self.assertEqual(set(panel["vs_history2"]), set(diag.CHALLENGERS))
            stats = panel["vs_history2"]["probe20"]
            self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (1, 0, 1))
            self.assertEqual(stats["validation_fresh_reversals"], 1)
            self.assertEqual(stats["validation_test_reversal_contexts"], 2)
            self.assertEqual(stats["validation_test_reversals"], 1)
            self.assertAlmostEqual(stats["test_delta"], -.0625)
            self.assertAlmostEqual(stats["test_se"], .1875)
            self.assertEqual(stats["test_boot_ci95"], [-.25, .125])
            self.assertAlmostEqual(stats["targets_saving"], 1-3.2/3)
            self.assertEqual(panel["probe20_vs_random20"]["targets_saving"], 0.)
            self.assertEqual(menu["by_architecture"]["gelu"]["expansion"]["expanded"], 1)
            low = menu["by_train_bytes"]["180000"]
            self.assertEqual(low["reuse"], 3_276_800/180_000)
            self.assertIsNone(low["vs_history2"]["probe20"]["test_se"])

    def test_rejects_missing_pairs_and_unmatched_receipts(self):
        rows, files = fixture()
        with patch.object(diag, "read", files.__getitem__):
            with self.assertRaisesRegex(ValueError, "Missing fixed"):
                diag.analyze(rows[1:], ".")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                diag.analyze(rows+rows[:1], ".")
            files[Path("tests/a-rate-gelu/0-100-1.json")]["test_loss"] += .1
            with self.assertRaisesRegex(ValueError, "Fresh receipt"):
                diag.analyze(rows, ".")
