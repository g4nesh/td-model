"""Synthetic traces using the same reduction as the deployment runner."""
from copy import deepcopy
import csv
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import retrieval_limits as runner, retrieval_limits_report as report
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json
from tests.test_retrieval_report import traces


def _fixture():
    paths, records = traces()
    data = {}
    for pair in range(3):
        rows, selected = [], {}
        for i, size, seed in product((2*pair, 2*pair+1), report.TRAIN_BYTES, (0, 1)):
            book, offset = report.CORPORA[i], 2*i+seed
            dataset = f"{book}-{size//1000}k-s{seed}"
            selected[dataset] = {}
            for rec in records:
                rec["row"].update(train_bytes=size, seed=900000+offset)
            for p, k in product((*runner.METHODS, "reuse_32"), runner.CAPS):
                decision = runner.decision(paths.get(p), records, k)
                selected[dataset][f"{p}@{k}"] = decision["index"]
                rows.append(dict(decision, book=book, train_bytes=size, dataset=dataset, seed_index=seed,
                                 deploy_seed=902000+offset))
        choices = dict(rows=rows, selected=selected, source=file_sha(runner.SOURCE))
        outcomes = dict(deployments=sum(len(set(d.values())) for d in selected.values()),
                        rows=[dict(r, test=2.+r["index"]*(r["search_seed"]-899999)/1000
                                   + r["train_bytes"]/1e6, deploy_s=40.+r["index"]) for r in rows])
        data[f"pair{pair}"] = choices, outcomes
    return data


def _stage(root, choices, outcomes):
    root.mkdir(parents=True)
    write_json(root/"choices.json", choices)
    write_json(root/"outcomes.json", dict(outcomes, choices=file_sha(root/"choices.json")))


class LimitsTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _fixture()

    def test_paired_book_means_budgets_and_no_scale_access(self):
        with TemporaryDirectory() as folder, patch.object(report.stats, "DRAWS", 500):
            base = Path(folder)
            for pair, values in self.data.items():
                _stage(base/pair/"limits", *values)
            (base/"scale").write_text("must not read this")
            output = base/"summary"
            result = report.report(base, output)
            self.assertEqual(result, read(output/"limits.json"))
            self.assertEqual(file_sha(output/"limits.csv"), result["csv_sha256"])
            with (output/"limits.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3*17*4)
            self.assertEqual(result["decisions"], 24*17*4)
            self.assertEqual(result["deployments"], sum(values[1]["deployments"] for values in self.data.values()))
            for cap in runner.CAPS:
                pooled = result["panels"]["pooled"][str(cap)]
                blend = pooled["blend50"]
                self.assertEqual(blend["contexts"], 24)
                self.assertEqual(blend["average"]["targets"], (cap*5//12)*12*report.FULL//5)
                self.assertEqual(pooled["grid_full"]["average"]["targets"], cap*report.FULL)
                self.assertEqual(pooled["reuse_32"]["average"]["targets"], min(cap, 10)*report.FULL)
                self.assertEqual(pooled["reuse_32"]["totals"]["llm_tokens"], 0)
                self.assertEqual(blend["paired"]["grid_full"]["equal_targets"], cap == 12)
                self.assertEqual(blend["paired"]["qwen"]["delta_output_tokens"], -4*(cap*5//12))
                self.assertAlmostEqual(blend["average"]["usd"], report.PRICE*blend["average"]["total_s"])
                for ref, comparison in blend["paired"].items():
                    self.assertAlmostEqual(comparison["delta"], blend["average"]["test"]-pooled[ref]["average"]["test"])
                    self.assertEqual(comparison["wins"]+comparison["ties"]+comparison["losses"], 6)
                    self.assertEqual(len(comparison["bootstrap95"]), 2)
                    for book, delta in comparison["by_book"].items():
                        rows = [r for _, o in self.data.values() for r in o["rows"] if r["book"] == book and r["cap"] == cap]
                        means = [fmean(r["test"] for r in rows if r["policy"] == p) for p in ("blend50", ref)]
                        self.assertAlmostEqual(delta, means[0]-means[1])
                for level in ("60000", "180000"):
                    split = result["panels"][level][str(cap)]["blend50"]
                    self.assertEqual(split["contexts"], 12)
                    expected = blend["average"]["test"] + (int(level)-120000)/1e6
                    self.assertAlmostEqual(split["average"]["test"], expected)
            with self.assertRaises(FileExistsError):
                report.report(base, output)

    def test_invalid_measurements_rejected(self):
        row = self.data["pair0"][1]["rows"][0]
        for k in ("seed_index", "search_seed", "deploy_seed", "train_bytes", "cap", "index", "lr",
                  "targets", "output_tokens", "search_s", "deploy_s", "test", "validation"):
            value = float("nan") if k in ("test", "validation") else (
                0 if k in ("search_s", "deploy_s") else row[k]+1)
            with self.subTest(key=k), self.assertRaises(ValueError):
                report._decision(dict(row, **{k: value}), report.CORPORA[:2])
        for p in ("grid_full", "reuse_32", "slate_early"):
            r = next(r for r in self.data["pair0"][1]["rows"] if r["policy"] == p)
            with self.assertRaisesRegex(ValueError, "outside funded"):
                report._decision(dict(r, index=23, lr=report.RATES[23]), report.CORPORA[:2])

    def test_reject_missing_context_duplicate_changed_seal_and_bad_accounting(self):
        for error in ("missing", "duplicate", "hash", "selected", "seal", "count", "shared", "trace"):
            with self.subTest(error=error), TemporaryDirectory() as folder, self.assertRaises(ValueError):
                root = Path(folder)/"limits"
                choices, outcomes = deepcopy(self.data["pair0"])
                rows = outcomes["rows"]
                if error == "missing":
                    rows.pop()
                elif error == "duplicate":
                    rows.append(rows[0])
                elif error == "selected":
                    choices["selected"].clear()
                elif error == "seal":
                    choices["rows"][0]["search_s"] += .4
                elif error == "count":
                    outcomes["deployments"] += 1
                elif error == "shared":
                    shared = next(r for r in rows if sum(x["index"] == r["index"] and
                                  x["dataset"] == r["dataset"] for x in rows) > 1)
                    shared["test"] += .1
                elif error == "trace":
                    rows[1]["search_s"] = choices["rows"][1]["search_s"] = .01
                _stage(root, choices, outcomes)
                if error == "hash":
                    with (root/"choices.json").open("a") as f:
                        f.write(" ")
                report._load(root, report.CORPORA[:2])
