"""Controls for exact candidate promotion and independent, delayed test scoring."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import agent_train as t
from tdmodel.branching import _assert_equal
from tdmodel.trajectory_collect import file_sha


class ContractTests(unittest.TestCase):
    def test_known_size_and_nested_training_subset(self):
        self.assertEqual(t.parameters(128), 346880)
        self.assertEqual(t.parameters(384), 2580224)
        row, data = t._fixture(384, 200)
        row["train_bytes"] = 8192
        cfg, arrays = t._prepare(row, data, "cpu")
        self.assertEqual(cfg["training"]["warmup_steps"], 10)
        self.assertEqual(cfg["training"]["eval_batches"] * t.TARGETS, 8192)
        np.testing.assert_array_equal(arrays["train"], data["train"][:8192])
        np.testing.assert_array_equal(arrays["validation"], data["validation"])
        self.assertEqual(cfg["data"]["sha256"]["train"], t._bytes_sha(data["train"][:8192]))

    def test_reject_bad_model_size_data_or_id_before_training(self):
        row, data = t._fixture(16, 20)
        for override in (dict(width=8), dict(parameters=100), dict(width=True), dict(train_bytes=100000),
                         dict(steps=21), dict(lr=float("nan")), dict(run_id="../outside")):
            with self.subTest(override=override), self.assertRaises(ValueError):
                t._prepare(dict(row, **override), data, "cpu")
        for bad in (dict(data, test=data["train"]), dict(data, validation=np.repeat(-1, 70)),
                    dict(data, train=data["train"].astype(float))):
            with self.assertRaises(ValueError):
                t._prepare(row, bad, "cpu")


@unittest.skipUnless(find_spec("torch"), "Requires optional torch")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.worker = t.Worker(self.root, "cpu")
        self.row, self.data = t._fixture(16, 20)

    def test_preflight_and_accounting(self):
        result = t.verify(self.root, 16, "cpu")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["atol"], 0)
        self.assertEqual(result["runtime"]["backend"], "cpu")
        with self.assertRaisesRegex(ValueError, "matching restoration receipt"):
            t.profile(self.root, 24, 20, "cpu")
        speed = t.profile(self.root, 16, 20, "cpu")
        self.assertEqual(speed["targets"], 20*512)
        self.assertEqual(speed["eval_targets"], 12*8192)
        self.assertEqual(speed["verify_sha256"], file_sha(self.root/"verify.json"))
        self.assertGreater(speed["updates_per_s"], 0)

    def test_optional_probe_is_pure_and_costed(self):
        result = t.verify(self.root, 16, "cpu", probe30=True)
        self.assertTrue(result["probe30"])
        with self.assertRaisesRegex(ValueError, "matching restoration receipt"):
            t.profile(self.root, 16, 20, "cpu")
        speed = t.profile(self.root, 16, 20, "cpu", probe30=True)
        self.assertEqual(speed["eval_targets"], 14*8192)
        prefix = json.loads((self.root/"profile"/"prefix"/"fixture.json").read_text())
        promoted = json.loads((self.root/"profile"/"final"/"fixture.json").read_text())
        self.assertEqual(prefix["grid"], [0, 1, 2, 3, 4])
        self.assertEqual(promoted["grid"], [0, 1, 2, 3, 4, 6, 20])
        self.assertEqual(promoted["eval_targets"], 4*8192)
        self.assertEqual([(s["start"], s["stop"]) for s in promoted["segments"]], [(4, 6), (6, 20)])
        ordinary = self.worker.run(self.row, self.data, "full", "a"*64)
        for key in ("train", "validation"):
            self.assertEqual(ordinary[key], promoted[key][:5] + promoted[key][-1:])
        # The extra probe can add to the telemetry but cannot change any optimizer,
        # sampler or RNG state. Compare the complete terminal state in both cases.
        cfg, data = t._prepare(self.row, self.data, "cpu")
        normal, _ = self.worker._restore(self.row, cfg, data, "final")
        expected = normal.snapshot()
        extended, _ = t.Worker(self.root/"profile", "cpu", probe30=True)._restore(
            self.row, cfg, data, "final")
        observed = extended.snapshot()
        for key in ("curve", "telemetry"):
            observed[key].pop(-2)
        _assert_equal(expected, observed)

    def test_four_way_matched_prefix_and_dense_test(self):
        prefixes = []
        states = []
        for i, lr in enumerate((.00167, .0026, .0041, .0064)):
            row = dict(self.row, run_id=f"candidate{i}", lr=lr)
            p = self.worker.run(row, self.data, "prefix", "a"*64)
            prefixes.append(p)
            self.assertEqual(p["grid"], [0, 1, 2, 3, 4])
            self.assertEqual(p["targets"], 4*512)
            self.assertEqual(p["eval_targets"], 10*8192)
            self.assertNotIn("test", p)
            self.assertEqual(len(p["train"]), len(p["validation"]))
            states.append(t._load(self.root/"prefix"/(row["run_id"]+".pt"), p["checkpoint_sha256"]))
        self.assertEqual(len({p["validation"][0] for p in prefixes}), 1)
        self.assertEqual(len({p["validation"][-1] for p in prefixes}), 4)
        for state in states[1:]:
            for key in ("samples_consumed", "data_rng", "rng_torch", "rng_numpy", "rng_python"):
                _assert_equal(states[0][key], state[key])
        last = prefixes[-1]
        result = self.worker.run(row, self.data, "suffix", "b"*64)
        self.assertEqual(result["targets"], 16*512)
        self.assertEqual(result["parent_sha256"], last["checkpoint_sha256"])
        self.assertEqual(result["validation"][:5], last["validation"])
        self.assertEqual(result["grid"], [0, 1, 2, 3, 4, 20])
        self.assertEqual(result["telemetry"][-1]["learning_rate"], row["lr"]*.1)
        test_ids = np.arange(64*131+5) % 256
        receipt = self.worker.test(row, self.data, test_ids, "c"*64)
        self.assertEqual(receipt["validation"], result["validation"][-1])
        self.assertEqual(receipt["test_targets"], 64*131)
        self.assertEqual(receipt["targets"], 0)
        self.assertEqual(receipt["test_sum"]/receipt["test_targets"], receipt["test"])
        self.assertEqual(receipt["checkpoint_sha256"], result["checkpoint_sha256"])
        with self.assertRaises(FileExistsError):
            self.worker.run(row, self.data, "prefix", "a"*64)

    def test_reject_corruption_despite_memory_cache_and_preserve_attempt(self):
        p = self.worker.run(self.row, self.data, "prefix", "a"*64)
        self.assertIn(p["checkpoint_sha256"], self.worker.cache)
        with (self.root/"prefix"/"fixture.pt").open("ab") as f:
            f.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            self.worker.run(self.row, self.data, "suffix", "b"*64)
        failure = json.loads((self.root/"final"/"fixture.failed.json").read_text())
        self.assertEqual((failure["status"], failure["targets"]), ("failed", 0))
        with self.assertRaises(FileExistsError):
            self.worker.run(self.row, self.data, "suffix", "b"*64)

    def test_reject_modified_data_or_recipe_and_missing_binding(self):
        self.worker.run(self.row, self.data, "prefix", "a"*64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.worker.run(self.row, self.data, "suffix", "")
        for r, d in ((dict(self.row, lr=.006), self.data),
                     (self.row, dict(self.data, validation=self.data["validation"][::-1]))):
            cfg, arrays = t._prepare(r, d, "cpu")
            with self.assertRaisesRegex(ValueError, "Changed run binding"):
                self.worker._restore(r, cfg, arrays, "prefix")

    def test_cuda_restore(self):
        if not t._torch().cuda.is_available():
            self.skipTest("Requires actual CUDA device")
        checks = t.verify(self.root, 128, "cuda", probe30=True)
        self.assertEqual(checks["status"], "passed")
        self.assertTrue(checks["runtime"]["fused_adamw"])
