import json
from pathlib import Path
import tempfile
import unittest

from tdmodel.ingest_delphi import PARTS, fetch_and_normalize, normalize_row

SOURCE = {"url": "https://example.org/pinned", "revision": "a" * 40,
          "artifact_sha256": "b" * 64, "license": "unspecified"}


def fixture():
    return {"kind": "isoflop", "quantizer": "Delphi Scaling Suite (AdamH)",
            "run_name": "isoflop-1e18-d512-L6-B32-adamh", "state": "finished",
            "tokens": 1000., "loss": 2., "params": 100000., "total_gflops": 1e9,
            "gflops_bucket_flops": 1e18, "wandb_url": "https://wandb.ai/test/run"}


class DelphiTests(unittest.TestCase):
    def test_hparam_preserves_unknown_size_and_authoritative_identifier(self):
        row = {"id": "real-run-id", "name": "different-display-name", "state": "finished",
               "train_length": 100, "hidden_dim": 256, "paloma_macro_loss": 2.5,
               "tokens": 999, "lr": .01}
        rec = normalize_row(row, "hparam-scaling", SOURCE)
        self.assertIn("real-run-id", rec["run_id"])
        self.assertIsNone(rec["model"]["parameter_count"])
        self.assertEqual(rec["recipe"]["learning_rate"], .01)
        self.assertNotIn("observed_tokens", rec["recipe"])

    def test_derived_data_are_not_measurements(self):
        for kind in ("fit", "optimum", "forecast"):
            with self.assertRaises(ValueError):
                normalize_row(dict(fixture(), kind=kind), "delphi-ladder", SOURCE)

    def test_failure_retained_as_failure(self):
        rec = normalize_row(dict(fixture(), state="crashed"), "first-ladder", SOURCE)
        self.assertEqual(rec["outcome"]["status"], "failed")
        self.assertTrue(rec["metadata"]["endpoint_only"])
        self.assertEqual(rec["budget"]["planned"], 1e18)

    def test_seeds_group_without_using_observed_compute(self):
        a = normalize_row(dict(fixture(), seed="1"), "delphi-ladder", SOURCE)
        # A parsed batch/shape is part of recipe, so preserve it in seed variants.
        b = normalize_row(dict(fixture(), run_name=fixture()["run_name"] + "-seed2", seed="2",
                               total_gflops=1e9 + 1), "delphi-ladder", SOURCE)
        self.assertEqual(a["group_id"], b["group_id"])

    def test_fixture_deduplicates_figures_and_tracks_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for part in PARTS:
                files[part] = root / (part + ".jsonl")
                rows = []
                if part in {"delphi-ladder", "overtraining-forecast"}:
                    rows = [fixture()]
                if part == "first-ladder":
                    rows = [dict(fixture(), kind="fit")]
                files[part].write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = fetch_and_normalize(root / "out", local_files=files)
            self.assertEqual(result["records"], 1)
            self.assertEqual(len(result["duplicate_rows"]), 1)
            self.assertEqual(result["excluded_rows"][0]["kind"], "derived")
            with self.assertRaises(FileExistsError):
                fetch_and_normalize(root / "out", local_files=files)


if __name__ == "__main__":
    unittest.main()
