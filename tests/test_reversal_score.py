"""Synthetic outcomes only. Exercise the registered grid with simultaneous policy comparisons."""
import copy
import json
import unittest

import numpy as np

from scripts.reversal_collect import design
from scripts.reversal_score import CONTROLS, DRAWS, METHODS, SEED, score


def fixture():
    panels, rows = design()
    rankings = {name: {} for name in (*CONTROLS, *METHODS)}
    trajectories, predictions = {}, {}
    for p, ids in panels.items():
        for i, r in enumerate(ids):
            cutoff, loss = (1.2, 1.4, 1.6, 1.8)[i], (1.5, 1., 1.25, 2.)[i]
            v = [3., 2., 1.9, .95 if i == 2 else 1.9, cutoff] + [2.]*15 + [loss]
            if i == 3:
                v[14] = .7
            trajectories[r] = dict(train=[1.]*20+[1.2 if i == 3 else .9],
                                   validation=v, dense=(.8, 1.25, .9, 1.1)[i])
            predictions[r] = {m: dict(validation=loss, risk=float(i == 0)) for m in METHODS}
            predictions[r]["reversal_metadata"]["risk"] = .5
        for name in rankings:
            rankings[name][p] = [ids[1], ids[2], ids[0], ids[3]] if name in METHODS else list(ids)
    return dict(panels=panels, rows=rows), dict(predictions=predictions, rankings=rankings), trajectories


class ReversalScoreTests(unittest.TestCase):
    def test_known_losses_control_sign_uniform_and_sensitivity(self):
        args = fixture()
        before = copy.deepcopy(args)
        out = score(*args)
        self.assertEqual(args, before)
        self.assertEqual(out, json.loads(json.dumps(out, allow_nan=False)))
        self.assertEqual(out["design"]["cells"], 16)
        self.assertEqual(out["k1"]["reversal"]["retained"], 32)
        self.assertEqual(out["k1"]["early"]["retention"], 0.)
        self.assertEqual(out["k2"]["early"]["retention"], 1.)
        for key, wins, regret in (("k1", 8, .4375), ("k2", 16, 1/6)):
            self.assertAlmostEqual(out[key]["uniform"]["retained"], wins)
            self.assertAlmostEqual(out[key]["uniform"]["regret"], regret)
            self.assertEqual(out[key]["early"]["by"]["passes"]["5"]["panels"], 16)
        paired = out["paired"]["k1"]["llm"]
        self.assertEqual((paired["delta"], paired["wins"], paired["ci95"]), (-.5, 32, [-.5, -.5]))
        # k=2 deploys the primary validation winner even when dense ranks it worse.
        self.assertAlmostEqual(out["k2"]["early"]["dense_regret"], .45)
        self.assertAlmostEqual(paired["dense_delta"], .45)
        # All policies saw the discarded prefix at .95. Only a finalist can reach .7.
        self.assertAlmostEqual(out["k1"]["reversal"]["checkpoint_loss"], .95)
        self.assertAlmostEqual(out["k2"]["reversal"]["checkpoint_regret"], .25)
        self.assertAlmostEqual(out["k1"]["uniform"]["checkpoint_regret"], .25*.75)

    def test_event_and_leader_are_distinct_and_ap_groups_ties(self):
        args = fixture()
        out = score(*args)
        a, b = out["events"], out["leaders"]
        self.assertEqual((a["n"], a["positives"], a["validation_worse"]), (128, 32, 64))
        self.assertEqual((b["n"], b["positives"], b["displaced"], b["joint_events"]), (32, 32, 32, 32))
        self.assertEqual(a["methods"]["reversal"]["ap"], 1.)
        self.assertEqual(a["methods"]["reversal"]["brier"], 0.)
        self.assertEqual(a["methods"]["reversal"]["endpoint_mae"], 0.)
        self.assertEqual(a["methods"]["reversal_metadata"]["ap"], .25)
        self.assertEqual(a["methods"]["reversal_metadata"]["fp"], 96)
        self.assertEqual(b["methods"]["reversal"]["accuracy"], 1.)
        for ids in args[0]["panels"].values():
            args[2][ids[0]]["validation"][-1] = 1.01
        out = score(*args)
        self.assertEqual(out["leaders"]["positives"], 0)
        self.assertEqual(out["leaders"]["displaced"], 32)
        self.assertIsNone(out["events"]["methods"]["reversal"]["ap"])
        self.assertIsNone(out["leaders"]["methods"]["reversal"]["ap"])

    def test_resample_cells_and_average_seeds_first(self):
        plan, gate, t = fixture()
        for panel, ids in plan["panels"].items():
            t[ids[0]]["validation"][-1] = 0. if panel.endswith("0") else 2.
        paired = score(plan, gate, t)["paired"]["k1"]["early"]
        self.assertEqual((paired["wins"], paired["losses"], paired["ci95"]), (16, 16, [0., 0.]))
        differences = {}
        for ids in plan["panels"].values():
            r = plan["rows"][ids[0]]
            cell = (r["dataset"], r["architecture"], r["steps"], 512*r["steps"]//r["train_bytes"])
            shift = 1 + differences.setdefault(cell, len(differences))
            t[ids[0]]["validation"][-1] = 1.+shift
        deltas = np.array([-1-differences[c] for c in sorted(differences)])
        draws = np.random.default_rng(SEED).integers(0, 16, size=(DRAWS, 16))
        paired = score(plan, gate, t)["paired"]["k1"]["llm"]
        np.testing.assert_allclose(paired["ci95"], np.quantile(deltas[draws].mean(axis=1), [.025, .975]))

    def test_exact_terminal_ties_use_rank_order_even_for_dense(self):
        plan, gate, t = fixture()
        for ids in plan["panels"].values():
            for r in ids:
                t[r]["validation"][-1] = 1.
        out = score(plan, gate, t)
        self.assertEqual(out["k2"]["uniform"]["retention"], 1.)
        self.assertAlmostEqual(out["k2"]["uniform"]["dense_loss"], (.8+1.25+.9+1.1)/4)
        self.assertEqual(out["k2"]["early"]["dense_loss"], .8)
        self.assertEqual(out["k2"]["reversal"]["dense_loss"], 1.25)

    def test_reject_incomplete_inconsistent_or_corrupt_evidence(self):
        for case in ("absent", "short", "dense", "seed", "bytes", "duplicate", "early", "order", "risk", "prediction"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                plan, gate, t = fixture()
                p = next(iter(plan["panels"]))
                r = plan["panels"][p][0]
                if case == "absent":
                    t.pop(r)
                elif case == "short":
                    t[r]["validation"].pop()
                elif case == "dense":
                    t[r]["dense"] = float("nan")
                elif case == "seed":
                    plan["rows"][r]["seed"] += 1
                elif case == "bytes":
                    plan["rows"][r]["train_bytes"] -= 1
                elif case == "duplicate":
                    gate["rankings"]["llm"][p] = [r]*4
                elif case == "early":
                    gate["rankings"]["early"][p].reverse()
                elif case == "order":
                    gate["rankings"]["reversal"][p].reverse()
                elif case == "risk":
                    gate["predictions"][r]["reversal"]["risk"] = 1.1
                else:
                    gate["predictions"][r].pop("reversal")
                score(plan, gate, t)


if __name__ == "__main__":
    unittest.main()
