"""Bank integrity, controlled CPU integration and interruption checks."""
import contextlib
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import agent_bank as bank
from tdmodel.trajectory_collect import file_sha, write_json


class PlanTests(unittest.TestCase):
    def test_complete_search_and_paired_deployment(self):
        self.assertEqual(len(bank.RATES), 24)
        self.assertEqual(tuple(sorted(set(bank.RATES))), bank.RATES)
        self.assertEqual((bank.RATES[0], bank.RATES[-1]), (.00024, .0064))
        cohorts = [bank._assignment(i) for i in (0, 1)]
        self.assertEqual(len({r["run_id"] for jobs in cohorts for r in jobs}), 192)
        for gpu, jobs in enumerate(cohorts):
            self.assertEqual(jobs, bank._assignment(gpu))
            self.assertEqual(len(jobs), 96)
            self.assertEqual({j["train_bytes"] for j in jobs}, {800000, 400000, 120000, 60000})
            for corpus in bank.CORPORA[4*gpu:4*gpu+4]:
                rows = [j for j in jobs if j["dataset"] == corpus]
                self.assertEqual(tuple(sorted(r["lr"] for r in rows)), bank.RATES)
                self.assertEqual(len({r["seed"] for r in rows}), 1)
                self.assertEqual(rows[0]["parameters"], 1825280)
                self.assertEqual(rows[0]["steps"], 6400)
                self.assertNotEqual(rows[0]["seed"], bank.row(corpus, 0, True)["seed"])
        choices = {c: dict(first=2, second=2, third=0) for c in bank.CORPORA}
        self.assertEqual(len(bank._assignment(0, choices)), 8)
        self.assertEqual(len(bank._assignment(1, choices)), 8)

    def test_invalid_indices_gpus_and_choices(self):
        choices = {c: dict(first=2) for c in bank.CORPORA}
        for i in (True, -1, 24, 1.0, "7"):
            with self.assertRaises(ValueError):
                bank.row("grant", i)
        for invalid in ({}, dict(choices, grant={}), dict(choices, maias=dict(second=1)),
                        dict(choices, germinal=dict(first=None))):
            with self.assertRaises(ValueError):
                bank._assignment(0, invalid)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"), self.assertRaisesRegex(ValueError, "GPU mismatch"):
            bank.run("unused", "search", 1)

    def test_gpu_profile_binds_sources_and_physical_device(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            root = Path(tmp)
            worker = bank.train.Worker(root/"search")
            for i in (0, 1):
                directory = root/f"profile{i}"
                checkpoint = directory/"resumed"/"prefix"/"fixture.pt"
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_bytes(b"fixture")
                common = dict(status="passed", runtime=dict(gpu=str(i), backend="cuda", fused_adamw=True),
                              sources=worker.sources, probe30=True, row={"width": 320, "parameters": 1825280})
                write_json(directory/"verify.json", dict(common, atol=0, rtol=0, checkpoint_sha256=file_sha(checkpoint)))
                write_json(directory/"profile.json", dict(common, fixture_only=True, prefix_s=1., suffix_s=1.,
                           validation=[5,4,3,2,1,.9,.8], verify_sha256=file_sha(directory/"verify.json")))
            with patch.object(bank.train, "_runtime", return_value=dict(gpu="0", backend="cuda", fused_adamw=True)):
                self.assertEqual(set(bank._profiles(root, worker)), {"0", "1"})
                checkpoint.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "Invalid GPU 1"):
                    bank._profiles(root, worker)


@unittest.skipUnless(find_spec("torch"), "Optional PyTorch required for tiny CPU workers")
class FixtureTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        write_json(self.root/"freeze.json", dict(fixture=True))
        worker = bank.train.Worker
        stack.enter_context(patch.object(bank.train, "Worker",
                            side_effect=lambda root, device, **kw: worker(root, "cpu", **kw)))
        stack.enter_context(patch.multiple(bank, WIDTH=16, STEPS=20, TRAIN_BYTES=(256,)*8, RATES=(.001, .003)))
        stack.enter_context(patch.object(bank, "_profiles", return_value={"0": "mock", "1": "mock"}))
        stack.enter_context(patch.object(bank.text, "load_subset", return_value=(
            dict(train=np.arange(256), validation=np.arange(512)%253), dict(manifest_sha256="mock"))))
        test = np.arange(1025) % 251
        self.load_test = stack.enter_context(patch.object(bank.text, "load_test", return_value=test))
        info = dict(bytes=len(test), sha256=bank.train._bytes_sha(test))
        stack.enter_context(patch.object(bank.text, "expected_manifest", return_value={"files": {"test.txt": info}}))
        stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_test_access_is_delayed_and_duplicates_reuse_one_rate(self):
        for gpu in (0, 1):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
            result = bank.run(self.root, "search", gpu)
            self.assertEqual(result["targets"], 8*20*512)
            self.assertEqual(result, bank.run(self.root, "search", gpu))
        self.load_test.assert_not_called()
        with self.assertRaises(FileNotFoundError):
            bank.run(self.root, "deploy", 1)
        self.load_test.assert_not_called()
        choices = dict(freeze=file_sha(self.root/"freeze.json"),
                       selected={c: {"a": 0, "b": 0} for c in bank.CORPORA})
        write_json(self.root/"choices.json", choices)
        deployed = bank.run(self.root, "deploy", 1)
        self.assertEqual(deployed["targets"], 4*20*512)
        self.assertEqual(self.load_test.call_count, 4)
        self.assertTrue(all(r["test_targets"] == 1024 for r in deployed["records"].values()))
        self.assertEqual(deployed, bank.run(self.root, "deploy", 1))
        self.assertEqual(self.load_test.call_count, 4)
        (self.root/"choices.json").write_text(json.dumps(dict(choices, freeze="changed")))
        with self.assertRaisesRegex(ValueError, "Unbound choices"):
            bank.run(self.root, "deploy", 1)

    def test_resume_complete_and_interrupted_without_overwriting(self):
        first, second = bank._assignment(0)[:2]
        worker = bank.train.Worker(self.root/"search", "cuda", probe30=True)
        data, _ = bank.text.load_subset(first)
        binding = file_sha(self.root/"freeze.json")
        worker.run(first, data, "full", binding)
        folder = self.root/"search"/"final"
        path = folder/(first["run_id"]+".json")
        before = file_sha(path)
        cfg, _ = bank.train._prepare(second, data, "cpu")
        marker = folder/(second["run_id"]+".attempt.json")
        write_json(marker, dict(status="started", stage="full", config=cfg, row=second,
                               binding=binding, gpu="0", sources=worker.sources))
        original = file_sha(marker)
        summary = bank.run(self.root, "search", 0)
        self.assertEqual((summary["fresh"], summary["reused"]), (7, 1))
        self.assertEqual(file_sha(path), before)
        event = self.root/"search"/summary["interrupted"][0]
        self.assertEqual(file_sha(event.parent/marker.name), original)
        self.assertIsNone(json.loads(event.read_text())["incurred_s"])
        with path.with_suffix(".pt").open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "Invalid training"):
            bank.run(self.root, "search", 0)

    def test_failure_never_retried(self):
        first = bank._assignment(0)[0]
        folder = self.root/"search"/"final"
        folder.mkdir(parents=True)
        write_json(folder/(first["run_id"]+".failed.json"), dict(status="failed"))
        with self.assertRaisesRegex(ValueError, "Recorded failure"):
            bank.run(self.root, "search", 0)
        self.load_test.assert_not_called()
