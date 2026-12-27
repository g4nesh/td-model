"""Synthetic four-panel replay validation and artifact checks."""
import copy
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.simulation_replay import DEFAULTS, RESTRICTED, prepare, run


def fixture():
    panels = {p: [p+str(i) for i in range(1, 7)] for p in "ABCD"}
    runs = {rid: dict(architecture="gated_cnn" if p in "AB" else "gru", steps=6400,
                     schedule="flat" if p in "AC" else "cosine", lr=.0004+i*.0002,
                     loss=[4.-.04*q+i*.003 for q in range(21)])
            for p, ids in panels.items() for i, rid in enumerate(ids)}
    shortlists = {m: {p: [ids[0], ids[2]] for p, ids in panels.items()} for m in (*DEFAULTS, "screen")}
    shortlists["gain_ridge"] = {p: [ids[1], ids[0]] for p, ids in panels.items()}
    screen = {rid for ids in shortlists["screen"].values() for rid in ids}
    predictions = {m: {rid: [v+.01*(j+1) for v in row["loss"][5:]] for rid, row in runs.items()
                       if m not in RESTRICTED or rid in screen} for j, m in enumerate((*DEFAULTS, *RESTRICTED))}
    return dict(panels=panels, runs=runs, predictions=predictions, shortlists=shortlists)


def hostile_fixture():
    data = fixture()
    payload = '\"><img src=x onerror="window.__xss=1"><script>window.__xss=1</script>'
    old, new = "A1", "A1"+payload
    data["runs"][new] = data["runs"].pop(old)
    data["runs"][new]["architecture"] = payload
    data["runs"][new]["schedule"] = payload
    data["panels"]["A"][0] = new
    for forecasts in data["predictions"].values():
        forecasts[new] = forecasts.pop(old)
    for groups in data["shortlists"].values():
        groups["A"] = [new if rid == old else rid for rid in groups["A"]]
    panel = "A"+payload
    data["panels"] = {panel if p == "A" else p: ids for p, ids in data["panels"].items()}
    for policy in data["shortlists"]:
        data["shortlists"][policy] = {panel if p == "A" else p: ids for p, ids in data["shortlists"][policy].items()}
    data["predictions"][payload] = copy.deepcopy(data["predictions"]["adaptive"])
    data["shortlists"][payload] = copy.deepcopy(data["shortlists"]["adaptive"])
    data["predictions"]["constructor"] = copy.deepcopy(data["predictions"]["adaptive"])
    return data


class SimulationReplayTests(unittest.TestCase):
    def test_metrics_coverage_and_input_immutability(self):
        data = fixture()
        before = copy.deepcopy(data)
        result = prepare(data)
        self.assertEqual(data, before)
        self.assertEqual(result["defaults"], list(DEFAULTS))
        self.assertEqual(result["metrics"]["methods"]["qwen_short"]["coverage"]["forecast_runs"], 8)
        self.assertEqual(result["metrics"]["methods"]["adaptive"]["coverage"]["forecast_runs"], 24)
        self.assertEqual(result["metrics"]["policies"]["adaptive"]["macro"]["winner_recall"], 1.)
        self.assertAlmostEqual(result["metrics"]["policies"]["gain_ridge"]["macro"]["top1_regret"], .003)

    def test_qwen_subset_must_be_exact_screen_members(self):
        data = fixture()
        values = data["predictions"]["qwen_short"].pop("A1")
        data["predictions"]["qwen_short"]["A2"] = values
        with self.assertRaisesRegex(ValueError, "coverage"):
            prepare(data)

    def test_missing_full_forecast_and_invalid_loss_rejected(self):
        data = fixture()
        del data["predictions"]["adaptive"]["A1"]
        with self.assertRaisesRegex(ValueError, "coverage"):
            prepare(data)
        data = fixture()
        data["runs"]["A1"]["loss"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "21 finite"):
            prepare(data)
        data = fixture()
        data["predictions"]["gain_ridge"]["A1"] = [3.]
        with self.assertRaisesRegex(ValueError, "sixteen-query"):
            prepare(data)

    def test_bad_panels_and_shortlists_rejected(self):
        data = fixture()
        data["shortlists"]["screen"]["A"] = ["A1", "A1"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            prepare(data)
        data = fixture()
        data["panels"]["A"].pop()
        with self.assertRaisesRegex(ValueError, "four panels"):
            prepare(data)

    def test_html_is_offline_escaped_and_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = fixture()
            data["runs"]["A1"]["architecture"] = "</script><script>alert(1)</script>"
            (root/"replay-data.json").write_text(json.dumps(data))
            output = run(root)
            html = output.read_text()
            self.assertNotIn("</script><script>alert(1)</script>", html)
            self.assertIn("\\u003c/script>", html)
            self.assertIn("Common forecast support:", html)
            self.assertIn("Equal-weight panel mean", html)
            self.assertIn("All 15 pairs averaged", html)
            self.assertNotIn("https://", html)
            self.assertNotIn("__DATA__", html)
            self.assertNotIn("<script src=", html)
            self.assertIn("Qwen3-14B runs locally on the GPU pod", html)
            self.assertIn("qwen_raw:'Qwen3-14B raw'", html)
            self.assertNotIn("frontier_", html)
            self.assertNotIn("GPT", html)
            self.assertIn("option.textContent=label(v)", html)
            self.assertNotIn(b"\r", output.read_bytes())
            with self.assertRaisesRegex(ValueError, "already exists"):
                run(root)

    def test_hostile_labels_remain_data_in_all_input_positions(self):
        class Tags(HTMLParser):
            def __init__(self):
                super().__init__()
                self.tags = []
            def handle_starttag(self, tag, attrs):
                self.tags.append((tag, attrs))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"replay-data.json").write_text(json.dumps(hostile_fixture()))
            html = run(root).read_text()
            parser = Tags()
            parser.feed(html)
            self.assertEqual(sum(tag == "script" for tag, _ in parser.tags), 2)
            self.assertEqual(sum(tag == "svg" for tag, _ in parser.tags), 1)
            self.assertFalse(any(tag == "img" for tag, _ in parser.tags))
            self.assertFalse(any(key.startswith("on") for _, attrs in parser.tags for key, _ in attrs))
            self.assertNotIn('<img src=x onerror="window.__xss=1">', html)

    def test_only_report_input_and_source_hashes_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"replay-data.json").write_text(json.dumps(fixture()))
            original = Path.read_bytes
            allowed = {"replay-data.json", "simulation_replay.py", "simulation_metrics.py"}
            def guard(path):
                self.assertIn(path.name, allowed)
                return original(path)
            with patch.object(Path, "read_bytes", guard):
                run(root)


if __name__ == "__main__":
    unittest.main()


def test_optional_followups_are_bound_and_labeled(tmp_path):
    import json
    from pathlib import Path
    from scripts.simulation_replay import run
    import pytest

    report = Path("reports/sim-transfer-2026-12-27")
    for name in ("recalibration.json","replay-data.json"):
        (tmp_path/name).write_bytes((report/name).read_bytes())
    other = tmp_path/"bad"
    other.mkdir()
    (other/"replay-data.json").write_bytes((report/"replay-data.json").read_bytes()+b" ")
    (other/"recalibration.json").write_bytes((report/"recalibration.json").read_bytes())
    with pytest.raises(ValueError,match="Different replay inputs"):
        run(other,followups=True)
    html = run(tmp_path,followups=True).read_text()
    data = json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    assert '50/50 blend · post hoc' in html
    assert 'post_blend_half' not in data['defaults']
    assert data['metrics']['policies']['post_blend_half']['macro']['winner_recall']==.25
