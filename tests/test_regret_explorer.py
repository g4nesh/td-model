"""Generate an offline page only inside an ephemeral synthetic experiment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import regret_explorer as explorer
from tests.test_regret_analysis import fixture


class EliminationExplorer(unittest.TestCase):
    def test_directions_missing_gates_and_validation(self):
        stats = explorer.stats
        with TemporaryDirectory() as tmp, patch.object(stats, "DRAWS", 32):
            folder = Path(tmp)
            ds, gates = fixture()
            for name, rows in (("decisions.csv", ds), ("gates.csv", gates)):
                (folder/name).write_text(stats.report.ledger(rows))
            stats.run(folder, explorer.ITEMS, write=True)
            explorer.run(folder, write=True)
            target = folder/"explorer.html"
            text = target.read_text()
            self.assertNotIn("https://", text)
            self.assertIn("default-src 'none'", text)
            data = json.loads(text.split('id="data">')[1].split("</script>")[0])
            self.assertEqual(set(data["labels"]), set(explorer.policy.METHODS))
            self.assertEqual(set(data["views"]["rates"]), {"all", "60000", "105000", "180000"})
            self.assertNotIn("105000", data["views"]["shift"])
            for tier in data["views"].values():
                for panel in tier.values():
                    odds = panel["contrasts"]["blend50"]
                    for k, d in (("test", -.125), ("accuracy", 100), ("gate2_regret", -.25)):
                        self.assertEqual(odds[k]["delta"], d)
                        self.assertEqual(odds[k]["wins"], 6)
                        self.assertEqual(odds[k]["descriptive95"], [d, d])
                    self.assertIsNone(panel["rows"]["gp_ei"]["accuracy"])
                    self.assertIsNone(panel["rows"]["reuse_32"]["gate2_regret"])
                    self.assertNotIn("accuracy", panel["contrasts"]["gp_ei"])
            explorer.run(folder)
            target.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Explorer drift"):
                explorer.run(folder, write=True)
            self.assertEqual(target.read_text(), "changed")
            (folder/"methods.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Analysis drift"):
                explorer.build(folder)
