import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import regret_analysis as a
from scripts.regret_queue import ITEMS


def fixture():
    """Synthetic ledger. Lower rates win and the hybrid discards each low rate."""
    decisions, gates = [], []
    for key, c in ITEMS.items():
        common = dict(key=key, **{k: c[k] for k in a.MATCH})
        for p in a.policy.METHODS:
            screened = p in a.SCREEN
            shift = int(p == "reuse_cost" and a.policy.FULL < 32*c["train_bytes"])
            choice = shift + int(p == "blend50")
            recipe = c["configs"][choice]
            calls = int(p.startswith("qwen"))
            targets = 6*a.policy.FULL
            total = 44. + calls
            decisions.append(dict(
                **common, parameters=c["parameters"], deploy_seed=c["deploy_seed"],
                policy=p, choice=choice, **recipe, targets=targets,
                updates=targets//(64*recipe["batch"]), calls=calls, input_tokens=10*calls,
                output_tokens=calls, tokens=11*calls, training_s=38., numeric_s=1.,
                model_s=float(calls), search_s=39.+calls, test_s=.25, deploy_s=5.,
                total_s=total, usd=total*a.report.COST, validation=1.+choice/4,
                test=2.+choice/8, regret=choice/4, hit=int(choice == 0),
                completed=3 if screened else 6, started=12 if screened else 6,
                over_search=0, over_deploy=0))
            if screened:
                for j in range(3):
                    lo = 4*j + shift
                    scored = p in a.PREDICTED
                    gates.append(dict(**common, group=j, policy=p, lo=lo, hi=lo+1,
                                      keep=4*j+choice, drop_low=.25 if scored else None,
                                      drop_high=0. if scored else None, loss_low=1.+lo/4,
                                      loss_high=1.25+lo/4, panel_best=1.+j))
    return decisions, gates


class RegretAnalysis(unittest.TestCase):
    def test_regret_decomposition_and_cost_direction(self):
        row = dict(lo=0, hi=1, keep=1, policy=a.policy.PRIMARY, loss_low=3., loss_high=2.,
                   panel_best=1., drop_low=0., drop_high=1.)
        good = a.gate_metrics(row)
        self.assertEqual((good["pair_hits"], good["pair_correct"], good["keep_hits"]), (0, 1, 0))
        self.assertEqual((good["gate1_regret"], good["gate2_regret"], good["drop_mae"]), (1., 0., 0.))
        bad = a.gate_metrics(dict(row, keep=0, drop_low=1., drop_high=0.))
        self.assertEqual((bad["gate2_regret"], bad["panel_regret"], bad["drop_mae"]), (1., 2., 1.))
        tie = a.gate_metrics(dict(row, keep=0, loss_low=2., panel_best=2., drop_high=0.))
        self.assertEqual((tie["pair_hits"], tie["keep_hits"], tie["pair_correct"]), (1, 1, 1))
        for k, v in (("panel_best", 2.1), ("drop_low", float("nan")), ("keep", 0),
                     ("loss_low", None), ("drop_high", -1.)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                a.gate_metrics(dict(row, **{k: v}))

    def test_broken_ledgers(self):
        ds, gs = fixture()
        a.validate(ds, gs, ITEMS)
        for d, g in ((ds[1:], gs), (ds, gs + gs[:1]), (ds, gs[1:])):
            with self.assertRaises(ValueError):
                a.validate(d, g, ITEMS)
        for k in ("targets", "test", "updates", "usd", "over_search", "training_s", "tokens"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                a.validate([dict(ds[0], **{k: ds[0][k]+1}), *ds[1:]], gs, ITEMS)
        i = next(i for i, g in enumerate(gs) if g["policy"] == a.policy.PRIMARY)
        with self.assertRaisesRegex(ValueError, "First gate"):
            a.validate(ds, [*gs[:i], dict(gs[i], hi=3), *gs[i+1:]], ITEMS)
        with self.assertRaisesRegex(ValueError, "Inconsistent finalist"):
            a.validate(ds, [*gs[:i], dict(gs[i], loss_high=10.), *gs[i+1:]], ITEMS)

    def test_work_is_the_bootstrap_unit(self):
        ds, gs = fixture()
        # Add a mean difference of 1 to just one work, on every repeated context.
        book = ds[0]["dataset"]
        for row in ds:
            if row["choice"] == 0 and row["dataset"] == book:
                row["test"] += 1
        with patch.object(a, "DRAWS", 128):
            rows, info = a.analyze(ds, gs, ITEMS)
        self.assertEqual(len(rows), 7*len(a.policy.METHODS))
        for tier, n in (("rates", 36), ("shift", 12)):
            summary = {r["policy"]: r for r in rows if r["tier"] == tier and r["train_bytes"] == "all"}
            self.assertEqual(summary["blend50"]["pair_hits"], n*3)
            self.assertEqual(summary["blend50"]["keep_hits"], 0)
            self.assertEqual(summary["blend50"]["gate2_regret"], .25)
            self.assertEqual(summary[a.policy.PRIMARY]["drop_mae"], 0.)
            self.assertIsNone(summary["gp_ei"]["gate2_regret"])
            contrast = info["tiers"][tier]["all"]["blend50"]
            self.assertEqual(contrast["test"]["wins"], 5)
            self.assertEqual(contrast["test"]["losses"], 1)
            self.assertAlmostEqual(contrast["test"]["delta"], 1/6-1/8)
            self.assertEqual(contrast["gate2_regret"]["descriptive95"], [-.25, -.25])

    def test_cli_round_trip_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(a, "DRAWS", 32):
            folder = Path(tmp)
            ds, gs = fixture()
            for name, rows in (("decisions.csv", ds), ("gates.csv", gs)):
                (folder/name).write_text(a.report.ledger(rows))
            a.run(folder, ITEMS, write=True)
            a.run(folder, ITEMS)
            self.assertEqual(set(json.loads((folder/"contrasts.json").read_text())["tiers"]),
                             {"rates", "shift"})
            (folder/"methods.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "drift"):
                a.run(folder, ITEMS, write=True)
            self.assertEqual((folder/"methods.csv").read_text(), "tampered")
