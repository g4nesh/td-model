"""Failure and provenance checks for the unattended exposure queue."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import exposure_pipeline as runner
from tdmodel.trajectory_collect import file_sha, write_json


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.final = self.root/"search"/"final"
        self.final.mkdir(parents=True)
        (self.root/"logs").mkdir()

    def test_deadline_and_failures(self):
        with self.assertRaisesRegex(ValueError, "Timeout"):
            runner.wait_bank(self.root, 0, 0, 0)
        (self.final/"x.failed.json").touch()
        with self.assertRaisesRegex(ValueError, "Failed search"):
            runner.wait_bank(self.root, 0, float("inf"), 0)

    def test_checkpoint_hash_checked(self):
        pt = self.final/"x.pt"
        pt.write_bytes(b"fixture")
        receipt = self.final/"x.json"
        write_json(receipt, {})
        write_json(self.final.parent/"complete0.json", dict(
            phase="search", gpu=0, interrupted=[], status="completed",
            records={"x": dict(final=file_sha(receipt), checkpoint=file_sha(pt))}))
        runner.wait_bank(self.root, 0, float("inf"), 0)
        runner.check_checkpoints(self.root, "search", 0)
        pt.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Changed"):
            runner.check_checkpoints(self.root, "search", 0)

    def test_receipts_and_cache_boundaries(self):
        with self.assertRaisesRegex(ValueError, "scratch cache"):
            runner.release_cache(self.root, self.root)
        path = self.root/"logs"/"agent-1.log"
        path.write_text("closed")
        write_json(path.with_suffix(".json"), dict(
            phase="agent", gpu=1, exit=0, log=file_sha(path)))
        with patch.object(runner.agent_pipeline, "run_child") as run:
            runner.worker(self.root, 1, "agent", [])
            run.assert_not_called()
            path.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "review"):
                runner.worker(self.root, 1, "agent", [])

    def test_browser_bundle(self):
        asset = self.root/"part"
        asset.write_text("immutable")
        result = dict(archive_bytes=9, directory=str(self.root), sha256="example",
                      assets=[dict(name=asset.name, sha256=file_sha(asset))])
        with patch("builtins.print"):
            runner.browser_bundle(self.root, result)
        with ZipFile(next(self.root.glob("*.zip"))) as z:
            self.assertEqual(z.read(asset.name), asset.read_bytes())
        with self.assertRaises(FileExistsError):
            runner.browser_bundle(self.root, result)
