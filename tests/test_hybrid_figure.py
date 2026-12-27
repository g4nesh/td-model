"""Synthetic aggregate-only checks for the transfer comparison figure."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from scripts.hybrid_figure import ARCHITECTURES, METHODS, axis_limit, compact, main, render, write_figure


SVG = "{http://www.w3.org/2000/svg}"


def fixture(value=.2):
    reports = []
    for index, horizon in enumerate((1600, 3200)):
        methods = [m for m, _ in METHODS][:6+2*index]
        population = dict(horizon=horizon, cutoff=horizon//5, architectures=list(ARCHITECTURES),
                          query_steps=list(range(horizon//4, horizon+1, horizon//20)),
                          runs_per_architecture=24 if index == 0 else 8, live_methods=methods)
        population.update(dict(target_rate_groups=6, matched_seeds_per_rate=2) if index == 0 else
                          dict(rate_groups=4, seeds_per_rate=1))
        scores = {a: {m: {"all": dict(runs=population["runs_per_architecture"], trajectory_mae=value,
                                       endpoint_mae=value*2)} for m in methods} for a in ARCHITECTURES}
        reports.append(dict(population=population, methods_by_scope=scores, status="passed"))
    return reports


class HybridFigureTests(unittest.TestCase):
    def test_exact_values_missing_clock_and_fixed_order(self):
        short, long = fixture()
        long["methods_by_scope"]["tcn"]["pca"]["all"]["endpoint_mae"] = .731
        tree = ET.fromstring(render(short, long))
        bars = [e for e in tree.iter(SVG+"rect") if "data-value" in e.attrib]
        self.assertEqual(len(bars), 84)
        self.assertEqual(sum(b.attrib["data-method"] == "doubled_lr_clock" for b in bars), 6)
        self.assertFalse(any(b.attrib["data-method"] == "doubled_lr_clock" and b.attrib["data-horizon"] == "1600" for b in bars))
        found = [b for b in bars if b.attrib["data-architecture"] == "tcn" and b.attrib["data-method"] == "pca"
                 and b.attrib["data-metric"] == "endpoint_mae" and b.attrib["data-horizon"] == "3200"]
        self.assertEqual(float(found[0].attrib["data-value"]), .731)
        labels = [e.text for e in tree.iter(SVG+"text")]
        self.assertEqual(labels.count("—"), 12)
        self.assertLess(labels.index("Fixed hybrid"), labels.index("PCA"))
        self.assertIn("unseen architecture", labels)
        self.assertIn("Duration effects cannot be isolated", " ".join(labels))

    def test_equal_zero_and_small_values_have_finite_geometry(self):
        for value in (0., 1e-12, .000013, .2, 1000.):
            with self.subTest(value=value):
                tree = ET.fromstring(render(*fixture(value)))
                for rect in tree.iter(SVG+"rect"):
                    if "data-value" in rect.attrib:
                        width = float(rect.attrib["width"])
                        self.assertGreaterEqual(width, 0.)
                        self.assertLessEqual(width, 216.)
                        if value > 0:
                            self.assertGreater(width, 0.)
                self.assertGreater(axis_limit([value]), 0.)
                if value:
                    self.assertNotEqual(compact(value), "0")

    def test_rejects_wrong_grid_nonfinite_missing_and_exploratory_methods(self):
        for mutation, message in (
            (lambda s, d: s["population"].update(cutoff=160), "cutoff"),
            (lambda s, d: d["population"].update(query_steps=[800]), "grid"),
            (lambda s, d: d["methods_by_scope"]["gru"]["pca"]["all"].update(trajectory_mae=float("nan")), "Invalid"),
            (lambda s, d: s["methods_by_scope"]["tcn"].pop("pca"), "Missing"),
            (lambda s, d: d["population"]["live_methods"].remove("pca"), "not a live"),
            (lambda s, d: d.update(status="failed"), "not passed"),
        ):
            short, long = fixture()
            mutation(short, long)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                render(short, long)

    def test_inputs_unchanged_and_optional_absent_at_both_horizons(self):
        reports = fixture()
        for a in ARCHITECTURES:
            reports[1]["methods_by_scope"][a].pop("doubled_lr_clock")
        before = copy.deepcopy(reports)
        svg = render(*reports)
        self.assertEqual(reports, before)
        self.assertNotIn("LR clock", svg)

    def test_report_only_io_provenance_cli_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            short, long = fixture()
            raw = json.dumps(short).encode()
            (root/"metrics.json").write_bytes(raw)
            long["provenance"] = {"parent_metrics_sha256": hashlib.sha256(raw).hexdigest()}
            (root/"double.json").write_text(json.dumps(long))
            actual = Path.read_bytes
            allowed = {root/"metrics.json", root/"double.json", Path(__file__).resolve().parents[1]/"scripts/hybrid_figure.py"}
            def guarded(path):
                self.assertIn(path.resolve(), {p.resolve() for p in allowed})
                return actual(path)
            with patch.object(Path, "read_bytes", guarded), patch("builtins.print"):
                self.assertEqual(main([str(root)]), 0)
            data = (root/"transfer.svg").read_bytes()
            metadata = ET.fromstring(data).find(SVG+"metadata")
            self.assertEqual(json.loads(metadata.text)["sources"]["metrics.json"], hashlib.sha256(raw).hexdigest())
            self.assertNotIn(b"\r", data)
            with self.assertRaisesRegex(ValueError, "already exists"):
                write_figure(root)

    def test_parent_hash_mismatch_creates_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            short, long = fixture()
            long["provenance"] = {"parent_metrics_sha256": "wrong"}
            for name, payload in (("metrics.json", short), ("double.json", long)):
                (root/name).write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "different parent"):
                write_figure(root)
            self.assertFalse((root/"transfer.svg").exists())


if __name__ == "__main__":
    unittest.main()
