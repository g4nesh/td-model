"""Exercise the offline explorer with a synthetic ledger, never a live report."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from scripts import matched_explorer as explorer
from scripts import matched_report as report
from tests.test_matched_report import ledger


def render(summary):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "matched.json").write_text(json.dumps(summary, sort_keys=True))
        return explorer.build(root)


def payload(page):
    return json.loads(page.split('id="data">')[1].split("</script>")[0])


def exercise(page, checks):
    stub = """
const assert = require('node:assert/strict');
const nodes = {data:{textContent:PAYLOAD}};
const document = {getElementById:id=>nodes[id]??={focus(){},querySelector(){return this}}};
""".replace("PAYLOAD", json.dumps(json.dumps(payload(page))))
    js = page.split("<script>")[1].split("</script>")[0]
    subprocess.run(["node", "-"], input=stub + js + checks, text=True, check=True)


class MatchedExplorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = report.summarize(*ledger())

    def test_coverage_calibration_and_provenance(self):
        page = render(dict(self.summary, failed_attempts=[], unused="</script><script>evil()"))
        data = payload(page)
        self.assertNotIn("evil()", page)
        self.assertNotIn("https://", page)
        self.assertNotIn("fetch(", page)
        self.assertTrue(data["strict"])
        self.assertFalse(data["hold"])
        self.assertEqual(list(data["arms"]), list(report.NAMES))
        self.assertEqual(list(data["models"]), list(report.MODELS))
        self.assertEqual(data["charged"], list(report.CALIBRATED))
        self.assertEqual(len(data["sha"]), 64)
        for model, methods in self.summary["by_model"].items():
            for name, method in methods["methods"].items():
                row = data["panels"][model][name]
                self.assertEqual(row["seconds"], method["seconds"])
                self.assertEqual(row["targets"], method["targets"])
                for ref, v in method["vs"].items():
                    contrast = row["vs"][ref]
                    self.assertEqual(contrast["upper"], v["test_upper"])
                    self.assertEqual(contrast["seconds"], v["seconds_saving"])
                    self.assertEqual(contrast["targets"], v["targets_saving"])
                    self.assertEqual(contrast["strict"], v["pass_zero"])

    def test_reject_inconsistent_design_means_or_verdict(self):
        for key, value in (("primary_pass_zero", False), ("primary", "early1"), ("works", 23)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                render(dict(self.summary, **{key: value}))
        for key, value in (("test_upper", .001), ("targets_saving", .8), ("seconds_half_upper", 1),
                           ("test_delta", float("nan")), ("pass_zero", False)):
            data = json.loads(json.dumps(self.summary))
            data["by_model"]["g768"]["methods"]["matched2"]["vs"]["fixed2"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                render(data)

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime")
    def test_interaction_uses_selected_model_and_reference_without_changing_joint_verdict(self):
        rows, fees = ledger()
        for r in rows:
            if r["name"] == "fixed2":
                r["seconds"] += 4 if r["model"] == "s640" else -1
        summary = report.summarize(rows, fees)
        self.assertTrue(summary["methods"]["matched2"]["vs"]["fixed2"]["pass_zero"])
        exercise(render(summary), r"""
assert.match(nodes.verdict.textContent,/failed/);
assert.match(nodes.comparison.textContent,/matched2 vs fixed2 · SwiGLU/);
assert.match(nodes.metrics.innerHTML,/8.00 vs 20.00 s/);
assert.equal((nodes.checks.innerHTML.match(/matched2 · Pass/g)||[]).length,3);
const choose=(model,ref)=>nodes.checks.onclick({target:{closest:()=>({dataset:{model,ref}})}});
choose('g768','fixed2');
assert.match(nodes.metrics.innerHTML,/9.00 vs 17.00 s/);
assert.ok(nodes.metrics.innerHTML.includes('Upper bound +0.500 s'));
assert.match(nodes.detail.textContent,/Miss/);
assert.ok(nodes.rows.innerHTML.includes('-5.9%'));
assert.equal(nodes.rows.innerHTML.match(/<tr /g).length,10);
nodes.rows.onclick({target:{dataset:{id:'prior1'}}});
assert.match(nodes.detail.textContent,/Exploratory · No calibration .*Pass/);
assert.match(nodes.verdict.textContent,/failed/);
nodes.pick.value='wide6';nodes.pick.onchange();
assert.match(nodes.comparison.textContent,/wide6 vs fixed2/);
choose('s640','wide6');
assert.match(nodes.comparison.textContent,/matched2 vs wide6/);
assert.ok(nodes.note.textContent.includes('43.3%'));
""")

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime")
    def test_strict_verdict_margin_and_cost_holds(self):
        rows, fees = ledger()
        for r in rows:
            if r["name"] == report.PRIMARY:
                r["test_loss"] += .002
        exercise(render(report.summarize(rows, fees)), """
assert.match(nodes.verdict.textContent,/failed/);
assert.match(nodes.margin.textContent,/Pass/);
assert.ok(nodes.metrics.innerHTML.includes('+0.00200'));
""")
        for reason in (dict(failed_attempts=["a.json"]), dict(requires_cost_reconciliation=True)):
            exercise(render(dict(self.summary, **reason)), """
assert.match(nodes.verdict.textContent,/pending/);
assert.doesNotMatch(nodes.checks.innerHTML+nodes.detail.textContent+nodes.margin.textContent,/Pass/);
""")
