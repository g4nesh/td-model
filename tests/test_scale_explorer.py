"""Check the offline views against the frozen design using synthetic inputs."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts import scale_explorer as explorer
from scripts import scale_report as report
from tests.test_scale_report import fixture


class ScaleExplorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        rows = fixture()
        for r in rows:
            if r["policy"] == "blend50" and r["train_bytes"] == 180000:
                r["test"] += 2
        ledger = cls.root / "decisions.csv"
        ledger.write_text(report.ledger(rows))
        summary = report.analyze(rows)
        summary["ledger_sha256"] = report.file_sha(ledger)
        (cls.root / "summary.json").write_text(json.dumps(summary))
        cls.page = explorer.build(cls.root)
        cls.payload = cls.page.split('id="data">')[1].split("</script>")[0]

    def test_coverage(self):
        self.assertNotIn("https://", self.page)
        self.assertNotIn("fetch(", self.page)
        data = json.loads(self.payload)
        self.assertEqual(data["sha"], report.file_sha(self.root / "decisions.csv"))
        self.assertEqual(data["targets"], 19660800)
        self.assertEqual(tuple(data["tiers"]), report.TIERS)
        for name, tier in data["tiers"].items():
            views = tier["views"]
            methods = (report.factor if name == "factor" else report.scale).policy.METHODS
            for size, m in views.items():
                self.assertEqual(set(m), set(methods))
                self.assertEqual(m["blend50"]["test"], {"60000": 2, "180000": 4}.get(size, 3))
            if name in ("large", "bridge", "stress"):
                self.assertEqual(views["matched"]["qwen"]["n"], 4)
                self.assertEqual(set(views["matched"]["qwen"]["books"]), {"Dracula", "Little Women"})
            else:
                self.assertNotIn("matched", views)

    def test_reject_changed_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "decisions.csv").write_text((self.root / "decisions.csv").read_text()+"\n")
            shutil.copy(self.root / "summary.json", path)
            with self.assertRaisesRegex(ValueError, "Summary and ledger differ"):
                explorer.build(path)

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript runtime")
    def test_controls(self):
        stub = """
const assert = require('node:assert/strict');
const nodes={data:{textContent:PAYLOAD},order:{value:'test'}};
const document={getElementById:id=>nodes[id]??={}};
""".replace("PAYLOAD", json.dumps(self.payload))
        checks = """
assert.equal(nodes.a.value, 'reuse_32');
assert.equal(nodes.b.value, 'qwen');
nodes.table.onclick({target:{dataset:{id:'blend50'}}});
assert.ok(nodes.score.textContent.includes('Ties 6'));
nodes.size.value='60000';nodes.size.onchange();
assert.ok(nodes.score.textContent.includes('Strategy wins 6'));
assert.ok(nodes.metrics.innerHTML.includes('−1.00000'));
nodes.size.value='180000';nodes.size.onchange();
assert.ok(nodes.books.innerHTML.includes('+1.00000'));
nodes.tier.value='large';nodes.tier.onchange();
nodes.size.value='matched';nodes.size.onchange();
assert.ok(nodes.scope.textContent.includes('2 books · 4 contexts'));
assert.ok(nodes.widths.innerHTML.includes('Joint · 95.94M'));
nodes.tier.value='factor';nodes.tier.onchange();
assert.equal(nodes.size.value,'all');
assert.equal(nodes.widths.innerHTML,'');
assert.ok(nodes.table.innerHTML.includes('Fixed bundles · hybrid'));
assert.equal(nodes.table.innerHTML.match(/<tr /g).length,21);
assert.ok(!nodes.table.innerHTML.includes('NaN'));
"""
        script = self.page.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "-"], text=True, input=stub+script+checks, check=True)
