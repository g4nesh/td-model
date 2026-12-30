"""Promotion, sampler, state, and charged-work invariants for the live search."""
from importlib.util import find_spec
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from scripts import agent_train as train, scale_kernel as kernel, shortlist_fit as live
from tdmodel.branching import _torch
from tdmodel.trajectory_collect import file_sha


def fixture():
    row, data = train._fixture(16, 20)
    return dict(row, batch=8, optimizer="adamw"), data


class BoundaryTests(unittest.TestCase):
    def test_no_unpaid_observations(self):
        r, data = fixture()
        with self.assertRaises(ValueError):
            live.Live(r, dict(data, test=data["validation"]))
        obj = live.Live(r, data)
        for pct in (0, 20., 50, 101, True, "60"):
            with self.assertRaises(ValueError):
                obj.advance(pct)
        with self.assertRaises(ValueError):
            obj.advance(20, test=data["validation"])
        obj.close()
        with self.assertRaises(ValueError):
            obj.advance(100)


@unittest.skipUnless(find_spec("torch"), "Needs the optional training extra")
class PromotionTests(unittest.TestCase):
    def test_independent_six_candidate_replay(self):
        row, _ = fixture()
        proof = live.preflight(row, "cpu")
        self.assertEqual(proof["status"], "passed")
        self.assertEqual(proof["state_sha256"], proof["live_digests"][0])
        self.assertEqual(len(set(proof["live_digests"])), 6)
        self.assertIsNone(proof["live_segments"][1]["state_sha256"])
        json.dumps(proof, allow_nan=False)

    def test_interleaved_mixed_optimizers_prefix_purity_and_cost(self):
        torch = _torch()
        row, data = fixture()
        other = dict(row, batch=16, seed=101, optimizer="adam")
        a, b = live.Live(row, data, "cpu"), live.Live(other, data, "cpu")
        reference = kernel.fit(row, data, device="cpu")
        other_ref = kernel.fit(other, data, device="cpu")
        host = random.getstate(), np.random.get_state(), torch.get_rng_state()
        p = a.advance(20)
        self.assertIsNone(p["state_sha256"])
        self.assertNotIn("test", p)
        self.assertEqual(p["status"], "paused")
        self.assertEqual(random.getstate(), host[0])
        np.testing.assert_equal(np.random.get_state(), host[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), host[2]))
        with self.assertRaises(ValueError):
            a.advance(20)
        with self.assertRaises(ValueError):
            a.advance(100, test=np.arange(256))
        p["train"].clear()
        p["row"]["steps"] = 5
        p["telemetry"][0]["step"] = -1
        b.advance(60)
        m = a.advance(60)
        t = b.advance(100)
        random.random()
        np.random.random()
        torch.rand(5)
        end = a.advance(100)
        for r, ref in ((end, reference), (t, other_ref)):
            for k in ("state_sha256", "grid", "train", "validation", "telemetry", "targets", "updates"):
                self.assertEqual(r[k], ref[k])
            self.assertEqual(r["targets"], sum(s["targets"] for s in r["segments"]))
            self.assertEqual(r["elapsed_s"], sum(s["wall_s"] for s in r["segments"]))
            self.assertGreater(r["elapsed_s"], r["seconds"][-1])
            self.assertGreater(r["seconds"][0], r["setup_s"])
            self.assertGreater(r["resume_s"], 0)
            self.assertTrue(np.all(np.diff(r["seconds"]) > 0))
            self.assertEqual(r["status"], "completed")
            self.assertIsNone(r["cuda_s"])
            json.dumps(r, allow_nan=False)
        self.assertEqual(m["train"], end["train"][:13])
        self.assertEqual(m["seconds"], end["seconds"][:13])
        self.assertEqual(m["segments"], end["segments"][:2])
        self.assertEqual(len(m["telemetry"]), 12)
        for obj in (a, b):
            with self.assertRaises(ValueError):
                obj.advance(100)
            obj.close()

    def test_separate_deployment_and_receipt(self):
        row, data = fixture()
        test = np.arange(566) % 256
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.pt"
            result = live.fit(row, data, test, device="cpu", state_path=path)
            control = kernel.fit(row, data, test, device="cpu")
            for k in ("test", "test_sha256", "test_targets", "test_sum", "state_sha256"):
                self.assertEqual(result[k], control[k])
            self.assertGreater(result["test_s"], 0)
            state = _torch().load(path, map_location="cpu", weights_only=False)
            self.assertEqual(kernel._digest(state["state"]), result["state_sha256"])
            with self.assertRaises(FileExistsError):
                live.fit(row, data, device="cpu", state_path=path)
            self.assertEqual(file_sha(path), result["checkpoint_sha256"])
        with self.assertRaisesRegex(ValueError, "Repeated test"):
            live.fit(row, data, test=data["train"], device="cpu")

    def test_cuda_preflight(self):
        torch = _torch()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("Requires BF16 CUDA")
        row, _ = fixture()
        proof = live.preflight(dict(row, width=128))
        self.assertEqual(proof["state_sha256"], proof["live_digests"][0])
        for segment in proof["live_segments"]:
            self.assertGreater(segment["cuda_s"], 0.)
