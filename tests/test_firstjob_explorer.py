"""Check the local explorer on synthetic ledgers only."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from scripts import firstjob_explorer as explorer, firstjob_report as report
from tests.test_firstjob_report import ledger


def render(rows, summary=None):
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        with (folder/"firstjob-searches.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=report.FIELDS)
            writer.writeheader()
            writer.writerows(reversed(rows))
        if summary is not None:
            (folder/"firstjob.json").write_text(json.dumps(summary))
        html = explorer.build(folder)
        return html, json.loads(html.split('id="data">')[1].split("</script>")[0])


class FirstJobExplorerTests(unittest.TestCase):
    def test_csv_only_and_safe_text(self):
        rows = ledger()
        for r in rows[:4]:
            r["dataset"] = "</script><script>bad()</script>"
        html, data = render(rows)
        self.assertNotIn("</script><script>bad()", html)
        self.assertNotIn("https://", html)
        self.assertIsNone(data["price"])
        self.assertEqual(data["campaigns"]["stress"]["series"], [])
        series = data["campaigns"]["main"]["series"]
        self.assertEqual(series[0]["totals"]["pilot"]["fits"], 6)
        self.assertEqual(series[-1]["totals"]["pilot"]["seconds"], 174.)
        self.assertFalse(series[13]["vs"]["fixed2"]["pass_zero"])
        self.assertTrue(series[14]["vs"]["fixed2"]["pass_zero"])

    def test_incomplete_mismatched_and_pending(self):
        rows = ledger(12)
        summary = report.summarize(rows)
        with self.assertRaises(ValueError):
            render(rows[:-1])
        with self.assertRaises(ValueError):
            render(rows, dict(summary, primary_pass_zero=False))
        _, data = render(rows, dict(summary, failed_attempts=["retry.json"]))
        self.assertTrue(data["hold"])
        self.assertEqual(len(data["campaigns"]["stress"]["series"]), 12)

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime")
    def test_interact_without_browser(self):
        rows = ledger(4)
        html, data = render(rows, report.summarize(rows, pod_usd_per_hour=7.2))
        stub = """
const assert = require('node:assert/strict');
const nodes={campaign:{value:'main'},ref:{value:'fixed2'},data:{textContent:PAYLOAD}};
const document={getElementById:id=>nodes[id]??={}};
""".replace("PAYLOAD", json.dumps(json.dumps(data)))
        checks = """
assert.equal(nodes.jobs.max,24);
assert.match(nodes.decision.textContent,/goals met/);
assert.match(nodes.totals.innerHTML,/0.1740/);
nodes.jobs.value=1;nodes.jobs.oninput();
assert.equal(nodes.time.textContent,'-125.0%');
assert.equal(nodes.targets.textContent,'-125.0%');
assert.equal(nodes.loss.textContent,'-0.12500');
nodes.next.onclick();assert.equal(nodes.n.textContent,2);
nodes.end.onclick();assert.equal(nodes.n.textContent,24);
nodes.ref.value='wide6';nodes.ref.onchange();
assert.equal(nodes.loss.textContent,'0.00000');
nodes.ref.value='default';nodes.ref.onchange();
assert.match(nodes.decision.textContent,/missed/);
nodes.campaign.value='stress';nodes.campaign.onchange();
assert.equal(nodes.jobs.max,4);
assert.equal(nodes.loss.textContent,'-0.12500');
assert.match(nodes.route.textContent,/0.00175/);
assert.match(nodes.verdict.textContent,/Met all three/);
assert.doesNotMatch(nodes.lossChart.innerHTML,/NaN|Infinity/);
"""
        script = html.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "-"], input=stub+script+checks, text=True, check=True)
