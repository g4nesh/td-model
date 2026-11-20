import copy
import gzip
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tdmodel.ingest_benchmarks import (
    _JSONStream, download_atomic, fetch_and_normalize, iter_lcbench, normalize_run,
)
from tdmodel.schema import read_jsonl


def source(name):
    return {"name": name, "url": "https://example.test/fixture", "revision": "fixture-1",
            "artifact_sha256": "a" * 64, "license": "fixture"}


def lc_run():
    return {"config": {"optimizer": "sgd", "network": "shapedmlpnet", "learning_rate": .01},
            "results": {"seed": 1, "model_parameters": 100, "budget": 50, "OpenML_task_id": 123},
            "log": {"epoch": [0, 1, 51], "Train/val_cross_entropy": [1.5, 1., .4],
                    "Train/val_balanced_accuracy": [.4, .6, .8]}}


def pd_run():
    return {"dataset": "cifar10", "model": "wide_resnet", "status": "done",
            "hps.optimizer": "nesterov", "hps.batch_size": 256, "hps.rng_seed": 1,
            "hps.lr_hparams.initial_value": .01, "global_step": [100, 200, 400],
            "valid/ce_loss": [2., 1., .5], "valid/error_rate": [.7, .4, .2]}


class IngestBenchmarkTests(unittest.TestCase):
    def test_json_stream_crosses_chunk_boundaries(self):
        document = json.dumps({"data\\name": {"0": lc_run(), "1": lc_run()}, "other": {"2": lc_run()}})
        class TinyReader(io.StringIO):
            def read(self, n=-1):
                return super().read(min(n, 7))
        rows = list(iter_lcbench(TinyReader(document)))
        self.assertEqual([(a, b) for a, b, _ in rows], [("data\\name", "0"), ("data\\name", "1"), ("other", "2")])
        self.assertEqual(rows[0][2], lc_run())
        with self.assertRaises(ValueError):
            list(iter_lcbench(io.StringIO(document + " garbage")))

    def test_number_at_read_boundary(self):
        parser = _JSONStream(io.StringIO("12345 "), chunk_size=2)
        self.assertEqual(parser.value(), 12345)

    def test_seed_and_metric_siblings_share_group(self):
        raw = pd_run()
        first = normalize_run(raw, source=source("pd1"), artifact_id="phase0", row_id=0)
        raw["hps.rng_seed"] = 77
        second = normalize_run(raw, source=source("pd1"), artifact_id="phase1", row_id=9)
        self.assertEqual(first[0]["group_id"], first[1]["group_id"])
        self.assertEqual(first[0]["group_id"], second[0]["group_id"])
        self.assertNotEqual(first[0]["run_id"], second[0]["run_id"])
        self.assertEqual(first[0]["budget"]["axis"], "optimizer_steps")
        self.assertEqual(first[0]["outcome"]["status"], "completed")

    def test_metric_units_and_epoch_labels_preserved(self):
        records = normalize_run(lc_run(), source=source("lcbench"), artifact_id="x", row_id="1", dataset_name="adult")
        self.assertEqual([p["step"] for p in records[0]["curve"]], [0, 1, 51])
        self.assertEqual(records[1]["metric"]["unit"], "fraction")
        self.assertEqual(records[1]["metric"]["direction"], "max")
        self.assertEqual(records[1]["outcome"]["value"], .8)
        self.assertEqual(records[0]["outcome"]["status"], "unknown")

    def test_invalid_points_audited_failed_run_kept(self):
        raw = pd_run()
        raw.update(status="diverged", global_step=[100, 200, 200, 400], **{"valid/ce_loss": [2., float("nan"), 1., float("inf")]})
        audits = []
        records = normalize_run(raw, source=source("pd1"), artifact_id="x", row_id=0,
                                metrics=["valid/ce_loss"], audit=audits.append)
        self.assertEqual(records[0]["outcome"]["status"], "failed")
        self.assertEqual(records[0]["curve"], [{"step": 100., "value": 2.}, {"step": 200., "value": 1.}])
        self.assertEqual(len(audits), 2)
        self.assertFalse(records[0]["provenance"]["filtered_failures"])
        self.assertIsNone(records[0]["outcome"]["value"])
        self.assertEqual(records[0]["metadata"]["ingestion_rejections"], 2)
        self.assertFalse(records[0]["metadata"]["source_endpoint_available"])

    def test_unaligned_array_not_silently_truncated(self):
        raw = pd_run()
        raw["valid/ce_loss"] = [1.]
        audits = []
        records = normalize_run(raw, source=source("pd1"), artifact_id="x", row_id=0,
                                metrics=["valid/ce_loss"], audit=audits.append)
        self.assertEqual(records[0]["curve"], [])
        self.assertEqual(audits[0]["reason"], "unaligned_arrays")

    def test_archive_fixture_end_to_end_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lc_path, pd_path = root / "lc.zip", root / "pd.tar.gz"
            with zipfile.ZipFile(lc_path, "w") as archive:
                archive.writestr("data.json", json.dumps({"adult": {"0": lc_run()}}))
            data = gzip.compress((json.dumps(pd_run()) + "\n").encode())
            with tarfile.open(pd_path, "w:gz") as archive:
                info = tarfile.TarInfo("../../must-not-extract.jsonl.gz")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            result = fetch_and_normalize(root / "out", local_artifacts={"pd1": pd_path, "lcbench": lc_path})
            records = list(read_jsonl(root / "out/records.jsonl"))
            self.assertEqual(result["counts"]["raw_runs"], 2)
            self.assertEqual(len(records), 4)
            self.assertEqual(result["counts"]["curve_points"], 12)
            self.assertEqual({r["provenance"]["kind"] for r in records}, {"measured"})
            self.assertEqual(result["sources"]["lcbench"]["unique_config_groups"], 1)
            with self.assertRaises(FileExistsError):
                fetch_and_normalize(root / "out", sources=("lcbench",), local_artifacts={"lcbench": lc_path})

    def test_download_cap_never_leaves_artifact(self):
        class Response(io.BytesIO):
            headers = {"Content-Length": "100"}
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", return_value=Response(b"x" * 100)), patch("time.sleep"):
            path = Path(tmp) / "artifact"
            with self.assertRaises(ValueError):
                download_atomic("https://example.test", path, max_bytes=10)
            self.assertFalse(path.exists())

    def test_byte_cap_checked_before_network(self):
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen") as request:
            with self.assertRaises(ValueError):
                fetch_and_normalize(Path(tmp), max_download_bytes=1)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
