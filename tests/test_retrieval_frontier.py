"""Exploratory validation analysis on synthetic, test-free search receipts."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts import retrieval_frontier as f
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json
from tests.test_agent_search import records
from tests.test_retrieval_report import rows


def fixtures():
    first = rows()[:len(f.POLICIES)]
    panel = {r["policy"]: r for r in first}
    recs = records()
    return panel, [r["validation"][-1] for r in recs], [r["elapsed_s"] for r in recs]


def export(root, name, fixture):
    """Write the minimum necessary fields. No deployment or test labels included."""
    panel, losses, _ = fixture
    start = 0 if name == "scale" else f.STUDIES.index(name)*2
    books = f.CORPORA[start:start+2]
    width = 512 if name == "scale" else 320
    design = dict(study=name, width=width, steps=6400, books=sorted(books), train_bytes=list(f.TRAIN_BYTES),
                  rates=list(f.RATES), policies=list(f.POLICIES), cap=600, max_search_targets=12*f.FULL)
    inputs = {"freeze.json": "fake"}
    data = []
    (root/"search"/"final").mkdir(parents=True)
    for gpu in (0, 1):
        ledger = {}
        for book in books:
            for size in f.TRAIN_BYTES:
                dataset = f"{book}-{size//1000}k-s{gpu}"
                seed = 900000+2*f.CORPORA.index(book)+gpu
                for p, row in panel.items():
                    kept = {k: row[k] for k in ("trajectory", "rounds", "targets", "index", "validation", "search_s")}
                    data.append(dict(kept, dataset=dataset, policy=p, book=book, search_seed=seed,
                                     train_bytes=size, seed_index=gpu))
                for i, lr in enumerate(f.RATES):
                    rid = f"{dataset}-{i:02d}"
                    path = root/"search"/"final"/(rid+".json")
                    row = dict(dataset=dataset, seed=seed, steps=6400, train_bytes=size,
                               run_id=rid, width=width, lr=lr)
                    write_json(path, dict(row=row, binding="fake", stage="full", status="completed", gpu=str(gpu),
                                         targets=f.FULL, validation=[5.]*6+[losses[i]], elapsed_s=40.,
                                         grid=[0, 320, 640, 960, 1280, 1920, 6400]))
                    ledger[rid] = dict(targets=f.FULL, elapsed_s=40., final=file_sha(path))
        receipt = f"search/complete{gpu}.json"
        write_json(root/receipt, dict(phase="search", gpu=gpu, status="completed",
                                     interrupted=[], binding="fake", records=ledger))
        inputs[receipt] = file_sha(root/receipt)
    write_json(root/"decisions.json", data)
    write_json(root/"summary.json", dict(design=design, inputs=inputs,
                                         decisions_sha256=file_sha(root/"decisions.json")))


class FrontierTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = fixtures()

    def test_exact_random_baseline_matches_all_subsets_with_ties(self):
        losses = [1., 2., 1., 1.5, 1.7]
        for k in range(1, len(losses)+1):
            self.assertAlmostEqual(f.uniform_regret(losses, k),
                                   fmean(min(x)-min(losses) for x in combinations(losses, k)))
        for k in (False, 0, 6, 1.5):
            with self.assertRaises(ValueError):
                f.uniform_regret(losses, k)

    def test_ceiling_uses_only_whole_already_funded_rounds(self):
        panel, losses, times = self.fixture
        result = f._observations(panel, losses, times)
        for k, paid in zip(f.CEILINGS, (1, 2, 3, 5), strict=True):
            points = result["ceilings"][str(k)]
            self.assertEqual(points["grid_full"]["target_fraction"], 1.)
            self.assertEqual(points["uniform_k"]["seconds"], 40*k)
            self.assertEqual(points["grid_full"]["regret"], min(losses[i] for i in f.NO_AGENT[:k])-min(losses))
            self.assertAlmostEqual(points["qwen"]["target_fraction"], 2.4*paid/k)
            self.assertEqual(points["qwen"]["seconds"], panel["qwen"]["trajectory"][paid-1]["seconds"])
            self.assertEqual(points["qwen"]["regret"], panel["qwen"]["trajectory"][paid-1]["regret"])
        self.assertNotIn("grid", points)

    def test_shorter_slate_limits_matched_rounds_only(self):
        panel, losses, _ = deepcopy(self.fixture)
        q = panel["slate_qwen"]
        trace = q["trajectory"][:3]
        final = trace[-1]
        q.update(trajectory=trace, targets=final["targets"], rounds=3, search_s=final["seconds"],
                 index=final["incumbent"], validation=losses[final["incumbent"]])
        obs = f._observations(panel, losses, [55.]*24)
        self.assertEqual({r["rounds"] for r in obs["matched"].values()}, {3})
        self.assertEqual(obs["ceilings"]["12"]["slate_early"]["target_fraction"], 1.)
        self.assertEqual(obs["ceilings"]["12"]["slate_qwen"]["target_fraction"], .6)
        self.assertEqual(f._panel([obs])["ceilings"]["12"]["uniform_k"]["contexts_possible_over_600"], 1)

    def test_reject_invented_regret_or_over_budget_completion(self):
        panel, losses, _ = self.fixture
        for field, value in (("regret", 3.), ("seconds", 601.), ("targets", 1)):
            row = deepcopy(panel["rp_local"])
            row["trajectory"][0][field] = value
            with self.assertRaises(ValueError):
                f._curve(row, losses)

    def test_compact_export_verification_and_scale_separation(self):
        with TemporaryDirectory() as path:
            base = Path(path)
            for name in f.STUDIES:
                export(base/name, name, self.fixture)
            result = f.report(base, base/"paper")
            self.assertEqual(result, read(base/"paper"/"frontier.json"))
            self.assertIn("Qwen", (base/"paper"/"frontier.md").read_text())
            for width, count in (("320", 24), ("512", 8)):
                study = result["widths"][width]
                self.assertEqual(study["panels"]["pooled"]["contexts"], count)
                self.assertEqual(study["regret_60k_minus_180k"]["3"]["blend50"], 0.)
            record = next((base/"pair0"/"search"/"final").glob("*.json"))
            with record.open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "Changed search record"):
                f.analyze(base)
