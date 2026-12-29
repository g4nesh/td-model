"""Controls for GPU staging, numerical parity and benchmark receipts."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import agent_train as train, retrieval_fast as fast
from tdmodel.branching import _assert_equal, _torch
from tdmodel.trajectory_collect import file_sha, write_json


class BindingTests(unittest.TestCase):
    def test_context_is_scoped_and_backend_is_bound(self):
        reference = (train._Engine, train._prepare, train._runtime, train.SOURCES)
        row, arrays = train._fixture(16, 20)
        old, _ = train._prepare(row, arrays, "cpu")
        for mode in fast.MODES:
            with self.subTest(mode=mode):
                with fast.binding(mode):
                    cfg, _ = train._prepare(row, arrays, "cpu")
                    self.assertEqual(cfg["metadata"].pop("retrieval_backend"), mode)
                    self.assertEqual(cfg, old)
                    self.assertIn(fast.SOURCE, train.SOURCES)
                    with self.assertRaisesRegex(ValueError, "nested"):
                        with fast.binding("resident"):
                            self.fail("Nested worker")
                self.assertEqual((train._Engine, train._prepare, train._runtime, train.SOURCES),
                                 reference)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            with fast.binding("auto"):
                self.fail("Silent fallback")

    def test_reject_graph_on_cpu_and_invalid_horizon(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(ValueError, "mode/device"):
                fast.compare(path, 16, 20, "cpu", "graph")
            with self.assertRaisesRegex(ValueError, "horizon"):
                fast.compare(path, 16, 21, "cpu", "resident")
            self.assertEqual(list(Path(path).iterdir()), [])

    def test_reject_different_mode_or_changed_profile(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for gpu in (0, 1):
                folder = root / f"profile{gpu}"
                (folder / "reference").mkdir(parents=True)
                verify = folder / "reference" / "verify.json"
                write_json(verify, dict(status="passed"))
                profile = dict(runtime=dict(retrieval_backend="graph", gpu=str(gpu), backend="cuda"),
                               row=train._fixture(16, 20)[0],
                               sources={fast.SOURCE: file_sha(Path(fast.__file__))})
                write_json(folder / "profile.json", profile)
                write_json(folder / "comparison.json", dict(
                    profile, status="passed", mode="graph", fixture_only=True, atol=0, rtol=0,
                    profile_sha256=file_sha(folder / "profile.json"),
                    reference_verify_sha256=file_sha(verify)))
            fast.check_profiles(root)
            with self.assertRaisesRegex(ValueError, "profile"):
                fast.check_profiles(root, "resident")
            with (root / "profile1" / "profile.json").open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "GPU 1"):
                fast.check_profiles(root)

    def test_missing_utilization_is_not_fabricated(self):
        with patch.object(fast.subprocess, "Popen", side_effect=FileNotFoundError), \
                patch.dict(fast.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
                patch.object(fast, "_torch"):
            with fast._utilization("cuda") as samples:
                pass
        self.assertEqual(samples, [])


@unittest.skipUnless(find_spec("torch"), "Requires optional torch")
class StagingTests(unittest.TestCase):
    def test_cpu_complete_equality(self):
        with tempfile.TemporaryDirectory() as path:
            report = fast.compare(path, 16, 40, "cpu", "resident")
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["candidate"]["targets"], 40 * train.TARGETS)
            self.assertGreater(report["speedup"], 0)
            self.assertIsNone(report["candidate"]["gpu_utilization_pct"])

    def test_resident_nonfinite_does_not_apply_update_or_advance_cursor(self):
        row, data = train._fixture(16, 20)
        cfg, arrays = train._prepare(row, data, "cpu")
        obj = fast._Resident(cfg, arrays)
        expected = fast._Resident(cfg, arrays)
        fast._draw(expected.data_rng, len(expected._views), 2)
        gradients = obj._gradients

        def fail_third(ids):
            loss, norm, valid = gradients(ids)
            return loss, norm, valid if obj.step < 2 else _torch().tensor(False)

        with patch.object(obj, "_gradients", side_effect=fail_third), \
                self.assertRaisesRegex(FloatingPointError, "update 3"):
            obj.train_to(15)
        self.assertEqual((obj.step, obj.samples_consumed), (2, 2 * train.BATCH))
        _assert_equal(obj.data_rng.get_state(), expected.data_rng.get_state())
        self.assertTrue(all(v["step"].item() == 2 for v in obj.optimizer.state.values()))

    def test_multiple_checkpoints_and_schedule_actions(self):
        row, data = train._fixture(16, 40)
        cfg, arrays = train._prepare(row, data, "cpu")

        def trace(cls):
            obj = cls(cfg, arrays)
            obj.action.update(lr_multiplier=.5, wd_multiplier=2.)
            states = obj.train_to(40, (1, 3, 27, 40))
            self.assertEqual(states[27]["samples_consumed"], 27 * train.BATCH)
            return states

        _assert_equal(trace(train._Engine), trace(fast._Resident))

    def test_cuda_graph_matches_eager_and_resumed(self):
        if not _torch().cuda.is_available():
            self.skipTest("Requires actual CUDA")
        with tempfile.TemporaryDirectory() as path:
            report = fast.compare(path, 128, 100, "cuda", "graph")
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["eager"]["test"], report["candidate"]["test"])
            self.assertGreater(report["candidate"]["peak_allocated_bytes"], 0)
