"""Synthetic post-seal accounting and portable report checks. No GPU calls."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import agent_search, exposure_bank as bank, exposure_report as report
from scripts import exposure_search as study, exposure_snapshot as snapshot, exposure_stats as stats
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json


def _save(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    write_json(path, record)
    return file_sha(path)


def _inputs(root):
    """Small receipt bodies for every policy and context, with two distinct fits per cell."""
    selected, queries, traces = {}, {}, {}
    for dataset in bank.CORPORA:
        meta = bank.metadata(dataset)
        # The safeguard selects a better rate only under heavy reuse.
        selected[dataset] = {p: int(p == "grid" or p == report.GUARD and meta["train_bytes"] == 60000)
                             for p in study.POLICIES}
        for policy, i in selected[dataset].items():
            calls = [] if policy == "grid" else ["call"]
            rnd = dict(proposed=[i], observed=[dict(seen=100, validation=1.)], best=i,
                       targets=stats.FULL, eval_targets=256, input_tokens=320*len(calls),
                       output_tokens=7*len(calls), worker_s=40., extra_io_s=.2,
                       lm_s=.25*len(calls), numeric_s=.1, calls=calls,
                       cumulative_s=40.3+.25*len(calls))
            path = root / "agent" / str(meta["seed_index"]) / f"{dataset}-{policy}.json"
            traces[path.name] = _save(path, dict(dataset=dataset, policy=policy, rounds=[rnd]))
    for gpu in (0, 1):
        directory = root / "agent" / str(gpu)
        _save(directory / "startup-fixture.json", dict(elapsed_s=12., verify_s=1., parameters=32,
                                                      warmup=dict(elapsed_s=.1)))
        for kind in ("propose", "rank"):
            key = f"query-{gpu}-{kind}"
            queries[key] = _save(directory / f"{key}.json",
                                 dict(query=dict(kind=kind), answer="A", input_tokens=320,
                                      output_tokens=1, steps=[dict(allowed_mass=.95)], elapsed_s=.25))
        for phase in ("agent", "deploy"):
            _save(root / "logs" / f"{phase}-{gpu}.json", dict(exit=0, completed="2026-12-28T01:00:00Z"))
        for name in ("verify", "profile"):
            _save(root / f"profile{gpu}" / f"{name}.json", dict(elapsed_s=5., runtime=dict(device="fixture")))
        jobs = bank._assignment(gpu)
        _save(root / "search" / f"complete{gpu}.json",
              dict(records={r["run_id"]: {} for r in jobs}, targets=len(jobs)*stats.FULL, execution_s=50.))
    plan = dict(selected=selected, queries=queries, traces=traces, freeze="fixture",
                sources={}, inference_lock="fixture")
    digest = _save(root / "choices.json", plan)
    _save(root / "weights.json", dict(elapsed_s=1.))
    _save(root / "search/final/first.attempt.json", dict(created="2026-12-28T00:00:00Z"))
    for gpu in (0, 1):
        receipt = {}
        for job in bank._assignment(gpu, selected):
            rid = job["run_id"]
            common = dict(row=job, binding=digest, status="completed", checkpoint_sha256="fixture")
            info = bank.text.expected_manifest(job["dataset"])["files"]["test.txt"]
            targets = (info["bytes"]-1)//64*64
            loss = 2. if job["lr"] == bank.RATES[0] else 1.875
            final = _save(root / "deploy/final" / f"{rid}.json",
                          dict(**common, stage="full", validation=[1.], eval_targets=256,
                               elapsed_s=40., targets=stats.FULL))
            test = _save(root / "deploy/test" / f"{rid}.json",
                         dict(**common, stage="test", parent_binding=digest, parent_sha256="fixture",
                              validation=1., test_sha256=info["sha256"], test_targets=targets,
                              targets=0, eval_targets=targets, test=loss, test_sum=loss*targets, elapsed_s=1.))
            receipt[rid] = dict(final=final, test=test, elapsed_s=40., test_s=1.)
        _save(root / "deploy" / f"complete{gpu}.json",
              dict(records=receipt, targets=len(receipt)*stats.FULL, binding=digest, status="completed",
                   interrupted=[], execution_s=41.*len(receipt)))
    return plan


class ExposureReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / snapshot.ROOTS[0]
        self.output = self.root / "report"

    def _mock_replay(self):
        plan = _inputs(self.root)
        self.seal = self.enterContext(patch.object(study, "seal", return_value=plan))
        self.enterContext(patch.object(agent_search, "validate", return_value={}))
        self.enterContext(patch.object(agent_search, "load_bank", side_effect=lambda _, receipt, d:
                                      [dict(row=bank.row(d, i), validation=[1.]) for i in (0, 1)]))

    def test_complete_accounting_and_snapshot_compatibility(self):
        self._mock_replay()
        with redirect_stdout(StringIO()):
            report.main([str(self.root), str(self.output)])
        self.seal.assert_called_once_with(self.root, audit=True)
        self.assertFalse((self.root / "deployment-budget.json").exists())
        self.assertEqual({f.name for f in self.output.iterdir()},
                         {"README.md", "summary.json", "metrics.csv", "decisions.csv", "deployment-budget.json"})
        for file in self.output.iterdir():
            snapshot._safe(str(snapshot.ROOTS[0] / "report" / file.name), file.stat().st_size)
            snapshot.transfer._scan(file)
        summary = read(self.output / "summary.json")
        self.assertEqual(summary["physical"]["search_count"], 864)
        self.assertEqual(summary["physical"]["deployment_count"], 72)
        self.assertEqual(summary["physical"]["through_deployment_usd"], 4.39)
        self.assertEqual(summary["physical"]["unique"]["count"], 4)
        self.assertEqual(read(self.output / "deployment-budget.json"), summary["deployment"])
        with (self.output / "decisions.csv").open() as f:
            decisions = list(csv.DictReader(f))
        self.assertEqual(len(decisions), 1152)
        with (self.output / "metrics.csv").open() as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 4*32)
        guard = {r["panel"]: r for r in table if r["policy"] == report.GUARD}
        self.assertEqual(float(guard["60000"]["delta_vs_reversal_split"]), -.125)
        self.assertEqual(int(guard["60000"]["wins_vs_reversal_split"]), 6)
        self.assertEqual(int(guard["540000"]["ties_vs_reversal_split"]), 6)
        self.assertEqual(float(guard["pooled"]["delta_input_tokens_vs_grid"]), 320.)
        self.assertEqual(float(guard["pooled"]["mean_unused_search_targets"]), 11*stats.FULL)
        self.assertIn("split_low_reuse | reversal_split | -0.125000", (self.output / "README.md").read_text())
        with self.assertRaisesRegex(ValueError, "empty report"):
            report.report(self.root, self.output)

    def test_bad_receipts_leave_no_report(self):
        self._mock_replay()
        path = self.root / "deploy/complete0.json"
        receipt = read(path)
        next(iter(receipt["records"].values()))["elapsed_s"] = 76.
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "exceeded reserve"):
            report.report(self.root, self.output)
        self.assertFalse(self.output.exists())
        (self.root / "failure.failed.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "requires review"):
            report.report(self.root, self.output)
        self.assertFalse(self.output.exists())
