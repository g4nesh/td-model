"""Mechanical integrity only. Run the same preflight on every study GPU."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import agent_train as train, scale_kernel as kernel
from tdmodel.branching import _torch
from tdmodel.trajectory_collect import file_sha


class ConfigurationTests(unittest.TestCase):
    def test_width_and_context_accounting(self):
        for w in (16, 320, 512, 1024):
            self.assertEqual(kernel.parameters(w), train.parameters(w))
        for w in (1152, 2432):
            # 2 channel matrices, biases, two temporal maps, two layer
            # norms per block. The outer layers add 514 weights per channel.
            one_block = 8 * w**2 + 5*w + 2*64*65 + 4*w
            self.assertEqual(kernel.parameters(w), 2*one_block + 514*w)
        for w in (0, 7, 32., True, 8192, 1025):
            with self.assertRaises(ValueError):
                kernel.parameters(w)

    def test_shim_scoped_and_sealed_splits(self):
        row, data = train._fixture(16, 20)
        row.update(optimizer="adam", batch=16, width=1152, parameters=kernel.parameters(1152))
        prior = train.parameters, train.BATCH, train.TARGETS
        with kernel._binding(row):
            cfg, _ = kernel._prepare(row, data, "cuda")
            self.assertEqual(cfg["model"]["width"], 1152)
            self.assertEqual(cfg["optimizer"]["name"], "adam")
            self.assertEqual((train.BATCH, train.TARGETS), (16, 1024))
            self.assertEqual(cfg["training"]["eval_every"], 1)
            with self.assertRaises(ValueError):
                kernel._prepare(row, dict(data, test=data["train"]), "cpu")
            with self.assertRaises(ValueError):
                kernel._prepare(row, dict(data, validation=data["train"]), "cpu")
            with self.assertRaisesRegex(ValueError, "Nested"):
                with kernel._binding(row):
                    self.fail("Nested")
        self.assertEqual(prior, (train.parameters, train.BATCH, train.TARGETS))

    def test_invalid_config(self):
        for batch, optimizer in ((4, "adam"), (16., "adam"), (16, "adma")):
            with self.assertRaises(ValueError):
                with kernel._binding(dict(batch=batch, optimizer=optimizer)):
                    self.fail("Accepted unsupported configuration")


@unittest.skipUnless(find_spec("torch"), "Needs optional training dependencies")
class MechanicsTests(unittest.TestCase):
    def test_preflight_equality_and_uninterrupted_replay(self):
        row, data = train._fixture(16, 20)
        digests = set()
        for batch, name in ((8, "adamw"), (16, "adam")):
            row.update(batch=batch, optimizer=name)
            proof = kernel.preflight(row, device="cpu")
            self.assertEqual(proof["status"], "passed")
            self.assertGreater(proof["projected_fit_s"], 0.)
            run = kernel.fit(row, data, device="cpu")
            self.assertEqual(proof["state_sha256"], run["state_sha256"])
            digests.add(run["state_sha256"])
            self.assertNotIn("test", run)
            self.assertEqual(run["targets"], 20 * batch * 64)
            self.assertEqual(run["grid"], list(range(21)))
            self.assertEqual(len(run["train"]), 21)
            self.assertEqual(len(run["validation"]), 21)
            self.assertEqual(len(run["seconds"]), 21)
            self.assertTrue(all(np.diff(run["seconds"]) > 0))
            self.assertGreater(run["elapsed_s"], run["seconds"][-1])
            self.assertEqual(run["config"]["optimizer"]["name"], name)
            json.dumps((proof, run), allow_nan=False)
        self.assertEqual(len(digests), 2)

    def test_test_fold_isolation_and_complete_checkpoint(self):
        row, data = train._fixture(16, 20)
        row.update(batch=8, optimizer="adam")
        test = np.arange(520) % 256
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trial.pt"
            result = kernel.fit(row, data, test, device="cpu", state_path=path)
            self.assertEqual(result["checkpoint_sha256"], file_sha(path))
            self.assertEqual(result["test_targets"], 512)
            self.assertAlmostEqual(result["test"], result["test_sum"] / 512)
            record = _torch().load(path, map_location="cpu", weights_only=False)
            self.assertEqual(record["state_sha256"], kernel._digest(record["state"]))
            self.assertEqual(result["state_sha256"], record["state_sha256"])
            self.assertGreater(len(record["state"]["optimizer"]["state"]), 0)
            self.assertEqual(record["state"]["samples_consumed"], 160)
            self.assertEqual(record["state"]["scheduler"]["step"], 20)
            with self.assertRaises(FileExistsError):
                kernel.fit(row, data, test, device="cpu", state_path=path)
            self.assertEqual(result["checkpoint_sha256"], file_sha(path))
            with self.assertRaisesRegex(ValueError, "Repeated test"):
                kernel.fit(row, data, test=data["validation"], device="cpu")
        repeat = kernel.fit(row, data, test[::-1].copy(), device="cpu")
        self.assertEqual(result["state_sha256"], repeat["state_sha256"])
        self.assertNotEqual(result["test_sha256"], repeat["test_sha256"])

    def test_adam_and_adamw_are_distinct(self):
        row, data = train._fixture(16, 20)
        row.update(batch=8, optimizer="adam")
        run_a = kernel.fit(row, data, device="cpu")
        run_b = kernel.fit(dict(row, optimizer="adamw"), data, device="cpu")
        self.assertEqual(run_a["train"][0], run_b["train"][0])
        self.assertNotEqual(run_a["train"][1:], run_b["train"][1:])

    def test_cuda_graph(self):
        if not _torch().cuda.is_available() or not _torch().cuda.is_bf16_supported():
            self.skipTest("Requires BF16 CUDA")
        row, data = train._fixture(128, 20)
        for batch, name in ((8, "adamw"), (16, "adam")):
            row.update(batch=batch, optimizer=name)
            proof = kernel.preflight(row)
            self.assertEqual(proof["state_sha256"], kernel.fit(row, data)["state_sha256"])
