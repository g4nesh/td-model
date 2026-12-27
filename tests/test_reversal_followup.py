"""Recreate the two retrospective comparisons in the proposal from tracked inputs."""
from pathlib import Path
import unittest

from scripts.reversal_followup import RATES, evaluate, pair
from tdmodel.horizon_metrics import read


REPORTS = Path(__file__).resolve().parents[1] / "reports"


class ShortlistTests(unittest.TestCase):
    def test_fresh_grid_retrospective_checks(self):
        root = REPORTS / "reversal-2026-12-27"
        result = evaluate(*(read(root / (k + ".json")) for k in ("plan", "gate", "trajectories")))
        self.assertEqual(result, read(root / "followup.json"))
        self.assertEqual(len(result["fixed"]), 6)
        self.assertEqual(max(r["probe_winners"] for r in result["fixed"]), 21)
        controls = result["controls"]
        for name, expected in (("exposure", 27), ("reversal_split", 31), ("by_architecture", 32)):
            self.assertEqual(controls[name]["probe_winners"], expected)
        self.assertEqual(controls["reversal_split"]["dense_winner_included"], 32)
        self.assertEqual(controls["reversal_split"]["dense_winner_deployed"], 30)

    def test_mapping_to_earlier_grid_is_descriptive_only(self):
        root = REPORTS / "gap-reuse-2026-12-27"
        plan = read(root / "plan.json")
        val = read(root / "trajectories.json")["validation"]
        self.assertEqual(len(plan["panels"]), 16)
        hits = 0
        for ids in plan["panels"].values():
            rows = plan["rows"]
            self.assertEqual(sorted(rows[i]["lr"] for i in ids), list(RATES))
            settings = {(rows[i]["architecture"], rows[i]["steps"] * 512 / rows[i]["train_bytes"])
                        for i in ids}
            self.assertEqual(len(settings), 1)
            arch, passes = settings.pop()
            rates = pair(arch, {3.125: 5, 25: 20}[passes])
            chosen = [i for i in ids if rows[i]["lr"] in rates]
            self.assertEqual(len(chosen), 2)
            hits += min(val[i][-1] for i in chosen) == min(val[i][-1] for i in ids)
        self.assertEqual(hits, 13)
