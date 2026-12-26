import unittest

from tdmodel.transition_collect import plan, visible
from tdmodel.transition_fit import CUTOFFS, validate


class TransitionPlanTests(unittest.TestCase):
    def test_disjoint_plan(self):
        a, b = plan("development"), plan("targets")
        self.assertEqual((len(a), len(b)), (40, 48))
        for key in ("run_id", "lr", "seed"):
            self.assertFalse({r[key] for r in a} & {r[key] for r in b})
        for rows in a, b:
            self.assertEqual(len({r["run_id"] for r in rows}), len(rows))
            self.assertEqual(len({r["seed"] for r in rows}), len(rows)//2)
            self.assertEqual({r["seed"] for r in rows if r["schedule"] == "flat"},
                             {r["seed"] for r in rows if r["schedule"] == "cosine"})

    def test_visible_record(self):
        row = dict(plan("targets")[0], future=[1.])
        for step in CUTOFFS:
            loss = [2.] * (step//40 + 1)
            state = [{"grad_norm": 1., "adam_v": 1.}] * (step//40)
            x = visible(row, loss, state)
            loss.append(1.)
            state.append({})
            validate(x)
            self.assertEqual(len(x["loss"]), step//40 + 1)
            self.assertEqual(set(x), {"cell", "lr", "schedule", "state", "loss"})
