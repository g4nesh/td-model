"""Check the three-page paper against the paired search records. No GPU needed."""
import csv
import hashlib
import json
from pathlib import Path
import re
import unittest

import numpy as np

PAPER = Path(__file__).resolve().parent
STUDY = PAPER.parent / "reports" / "agent-2026-12-28"
BOOKS = {
    "grant": "Grant's memoirs", "ulysses": "Ulysses", "germinal": "Germinal",
    "honglou": "Dream of the Red Chamber", "sposi": "I promessi sposi",
    "kant": "Critique of Pure Reason", "federalist": "The Federalist Papers", "maias": "Os Maias",
}


class SearchPaper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tex = (PAPER / "main.tex").read_text()
        cls.results = json.loads((STUDY / "summary.json").read_text())
        with (STUDY / "decisions.csv").open() as f:
            cls.records = list(csv.DictReader(f))
        cls.rows = {(r["policy"], r["dataset"]): r for r in cls.records if r["cap"] == "600"}

    def values(self, policy, field="test"):
        return np.array([float(self.rows[policy, book][field]) for book in BOOKS])

    def test_choices_and_budget(self):
        choices = json.loads((STUDY / "choices.json").read_text())
        self.assertEqual(hashlib.sha256((STUDY / "choices.json").read_bytes()).hexdigest(),
                         self.results["choices_sha256"])
        self.assertEqual(len(choices["queries"]), 742)
        self.assertEqual(len(self.rows), 21 * 8)
        self.assertEqual(len({(r["dataset"], r["index"]) for r in self.records}), 45)
        self.assertEqual(len({(r["dataset"], r["index"]) for r in self.rows.values()}), 35)
        for (policy, book), row in self.rows.items():
            self.assertEqual(int(row["index"]), choices["selected"][book][policy])
            self.assertNotEqual(row["search_seed"], row["deploy_seed"])
            self.assertEqual(int(row["targets"]), 12 * 6400 * 512)
            self.assertEqual(int(row["all_train_targets"]), 13 * 6400 * 512)
            search = sum(float(row[k]) for k in ("worker_s", "extra_io_s", "lm_s", "numeric_s"))
            self.assertLessEqual(search, 600)
            self.assertLessEqual(float(row["deploy_s"]), 75)
            self.assertAlmostEqual((search + float(row["deploy_s"])) * 4.39 / 7200, float(row["usd"]))

    def test_table_and_figures(self):
        table = re.findall(r"^(.+?) \\\\ % (\w+)$", self.tex, re.M)
        self.assertEqual(len(set(k for _, k in table)), 11)
        for line, k in table:
            rounds = set(self.values(k, "rounds"))
            self.assertEqual(len(rounds), 1)
            expected = [str(int(rounds.pop())), f"{self.values(k).mean():.5f}",
                        *[f"{int(self.values(k, f).sum()):,}" for f in ("input_tokens", "output_tokens")],
                        f"{self.values(k, 'usd').sum():.4f}"]
            line = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", line)
            self.assertEqual(line.split(" & ")[1:], expected, k)
        for book, name in BOOKS.items():
            a, b = (float(self.rows[k, book]["test"]) for k in ("all", "reversal_split"))
            delta = "0" if a == b else f"{b-a:.5f}"
            self.assertIn(f"/{name}/{a:.5f}/{b:.5f}/{delta}", self.tex)
        for k, n, tried, done in (("all", 3, 12, 12), ("qwen", 5, 20, 10), ("high_recipe", 6, 12, 12)):
            for field, count in (("rounds", n), ("started", tried), ("completed", done)):
                self.assertEqual(set(self.values(k, field)), {count})

    def test_reversal_example(self):
        curves = {r["lr"]: r for r in json.loads((STUDY / "curves.json").read_text())["honglou"]}
        with (STUDY / "rounds.csv").open() as f:
            third = next(r for r in csv.DictReader(f) if r["dataset"] == "honglou"
                         and r["policy"] == "qwen" and r["round"] == "3")
        fast, slow = .00062, .00032
        self.assertTrue({fast, slow}.issubset(map(float, third["proposed"].split())))
        self.assertNotIn(slow, map(float, third["completed"].split()))
        for k, rate in (("qwen", fast), ("reversal_split", slow), ("high_recipe", slow)):
            row = self.rows[k, "honglou"]
            self.assertEqual(float(row["lr"]), rate)
            self.assertIn(f"{float(row['test']):.3f}", self.tex)
        for series in (curves[fast]["train"], curves[fast]["validation"], curves[slow]["validation"]):
            for value in (series[4], series[-1]):
                self.assertIn(f"{value:.3f}", self.tex)

    def test_paired_claims(self):
        primary = self.values("high_rp_local")
        rank, plan = self.values("qwen"), self.values("high_recipe")
        self.assertEqual([sum(self.values(k, "first_kept")) for k in
                          ("high_rp_local", "qwen", "high_recipe")], [8, 6, 6])
        self.assertEqual((sum(primary < rank), sum(primary < plan),
                          sum(primary < np.minimum(rank, plan))), (3, 1, 1))
        self.assertGreater(primary.mean(), plan.mean())
        self.assertIn(f"{(primary - plan).mean():.5f}", self.tex)
        self.assertEqual([sum(self.values(k, "found_best")) for k in ("high_rp_local", "high_recipe")],
                         [7, 7])
        for control in (rank, plan):
            self.assertIn(f"{max(primary-control):.4f}", self.tex)
        np.testing.assert_array_equal(self.values("early", "index"), self.values("qwen", "index"))
        split = self.values("reversal_split")
        self.assertEqual(split.mean(), min(self.values(k).mean() for k in self.results["policies"]))
        high_reuse = [i for i, b in enumerate(BOOKS) if b in ("honglou", "maias")]
        self.assertIn(f"{(rank-split)[high_reuse].sum()/(rank-split).sum()*100:.1f}\\%", self.tex)
        diff = split - self.values("all")
        self.assertGreater(np.delete(diff, list(BOOKS).index("maias")).mean(), 0)
        for k in ("all", "grid"):
            d = split - self.values(k)
            sample = np.random.default_rng(281201).choice(d, (20000, len(d))).mean(axis=1)
            low, high = np.quantile(sample, [.025, .975])
            self.assertIn(f"{d.mean():.5f}", self.tex)
            self.assertIn(f"[{low:+.5f},{high:+.5f}]", self.tex)
        for k in ("qwen", "all"):
            for fields in (("input_tokens", "output_tokens"), ("usd",)):
                ours, base = [sum(self.values(method, f).sum() for f in fields)
                              for method in ("reversal_split", k)]
                self.assertIn(f"{abs(100 * (ours / base - 1)):.1f}\\%", self.tex)


if __name__ == "__main__":
    unittest.main()
