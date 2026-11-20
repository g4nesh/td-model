import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import io

from tdmodel.ingest_ncpl import fetch_and_normalize, normalize_row, curve_points, download

SOURCE = {"url": "https://example.org/pinned", "revision": "a" * 40,
          "artifact_sha256": "b" * 64, "license": "unspecified"}


def fixture(part="marin", seed=1):
    row = {"source": part, "name": f"run-seed-{seed}", "max_step": 2, "final_loss": 1.0,
           "conf": {"model size": 10, "data size": 1, "optimizer": "adamw", "seed": seed,
                    "learning rate": 0.001, "num layers": 2}}
    if part == "marin":
        row.update(c4en_steps=[1, 2], c4en_losses=[2., 1.])
    else:
        row.update(smoothed_loss_steps=[1, 2], smoothed_loss=[2., 1.])
    return row


class NCPLTests(unittest.TestCase):
    def test_download_caps_stream_and_leaves_no_partial_artifact(self):
        class Response(io.BytesIO):
            headers = {}
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "raw.jsonl"
            with patch("tdmodel.ingest_ncpl.urlopen", return_value=Response(b"12345")):
                with self.assertRaises(ValueError):
                    download("https://example.org/test", target, max_bytes=4)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_seeds_group_together_and_metrics_remain_distinct(self):
        a = normalize_row(fixture(seed=1), "marin", SOURCE)
        b = normalize_row(fixture(seed=2), "marin", SOURCE)
        c = normalize_row(fixture("steplaw"), "steplaw", SOURCE)
        self.assertEqual(a["group_id"], b["group_id"])
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertEqual(a["metric"]["split"], "validation")
        self.assertEqual(c["metric"]["split"], "train")
        self.assertTrue(a["provenance"]["filtered_failures"])
        self.assertEqual(a["outcome"]["status"], "unknown")

    def test_corrupt_curves_rejected(self):
        for steps, values in [([2, 1], [1, 2]), ([1, 1], [1, 2]),
                              ([1], [float("nan")]), ([1, 2], [1]), ([], [])]:
            with self.assertRaises(ValueError):
                curve_points(steps, values)

    def test_full_fixture_ingestion_audits_rejects_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for part in ("marin", "steplaw"):
                files[part] = root / (part + ".jsonl")
                files[part].write_text(json.dumps(fixture(part)) + "\n")
            with files["marin"].open("a") as stream:
                stream.write('{"conf":{}}\n')
            out = root / "out"
            result = fetch_and_normalize(out, local_files=files)
            self.assertEqual(result["records"], 2)
            self.assertEqual(len(result["rejected_rows"]), 1)
            self.assertEqual(len(result["artifacts"][0]["sha256"]), 64)
            with self.assertRaises(FileExistsError):
                fetch_and_normalize(out, local_files=files)


if __name__ == "__main__":
    unittest.main()
