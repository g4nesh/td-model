"""Synthetic inference receipts for the constrained shortlisting protocol."""
import copy
import json
import unittest

from scripts import regret_policy, shortlist_lm as q


class Tape:
    """Always choose A. Replay uses only previously recorded queries."""
    def __init__(self):
        self.saved = {}

    def infer(self, query):
        probabilities = [1.] + [0.] * (len(query["menu"])-1)
        result = dict(query=query, answer="A", choices=[query["menu"][0]], input_tokens=100,
                      output_tokens=1, elapsed_s=.125, steps=[dict(probabilities=probabilities,
                                                                   allowed_mass=.5, position=0)])
        self.saved[q.lm.digest(query)] = copy.deepcopy(result)
        return result

    def replay(self, query):
        return self.saved[q.lm.digest(query)]


class ShortlistLM(unittest.TestCase):
    def setUp(self):
        self.row = dict(dataset="fixture", seed=700, train_bytes=105_000, width=320,
                        configs=regret_policy.configs(False, 0))
        self.tape = Tape()
        self.bank = [dict(validation=[1.10000 + i/1000], seconds=[4.],
                          test="DO NOT READ", train="DO NOT READ") for i in range(12)]

    def test_propose_uses_only_plan_and_keeps_group_bundles(self):
        for shift in (False, True):
            row = dict(self.row, configs=regret_policy.configs(shift, 2), test="HIDDEN")
            prop = q.propose(row, self.tape.infer)
            self.assertEqual(len(set(prop["calls"])), 3)
            self.assertEqual(prop["input_tokens"], 300)
            self.assertEqual(prop["output_tokens"], 3)
            self.assertEqual(prop["model_s"], .375)
            self.assertEqual(len({c["lr"] for c in prop["configs"]}), 12)
            for group, sha in enumerate(prop["calls"]):
                query = self.tape.saved[sha]["query"]
                self.assertNotIn("HIDDEN", query["prompt"])
                self.assertEqual(sorted(query["menu"]), list(range(len(q.QUARTETS))))
                rates = q.QUARTETS[query["menu"][0]]
                for j, lr in enumerate(rates):
                    i = 4*group+j
                    self.assertEqual(prop["configs"][i],
                                     dict(row["configs"][i], lr=(lr+3*group)/1_000_000))
            # The saved result must survive a JSON round trip and strict replay.
            saved = json.loads(json.dumps(prop))
            self.assertEqual(q.propose(row, self.tape.replay, saved), prop)
            with self.assertRaisesRegex(ValueError, "charge drift"):
                q.propose(row, self.tape.replay, dict(saved, output_tokens=4))

    def test_equal_budget_and_full_proposal_charge(self):
        proposal = q.propose(self.row, self.tape.infer)
        for prop in (None, proposal):
            cfg = self.row["configs"] if prop is None else prop["configs"]
            for budget in (3, 6):
                for costs in (None, lambda: [.01*i for i in range(12)]):
                    with self.subTest(proposal=bool(prop), budget=budget, assist=bool(costs)):
                        args = self.row, cfg, self.bank
                        action = q.decide(*args, self.tape.infer, budget, costs, prop)
                        self.assertEqual(q.decide(*args, self.tape.replay, budget,
                                                  costs, prop, action), action)
                        expected = budget + (3 if prop else 0)
                        self.assertEqual(action["model_s"], expected*.125)
                        self.assertEqual(action["output_tokens"], expected)
                        self.assertEqual(action["input_tokens"], expected*100)
                        self.assertEqual(action["training_s"], budget*4)
                        self.assertEqual(action["targets"], q.base.FULL*budget)
                        self.assertEqual(action["updates"], 6400*budget)
                        self.assertEqual(action["seen"].count(100), budget)
                        self.assertEqual(len(action["calls"]), expected)
                        self.assertEqual(action["choice"], action["seen"].index(100))
                        self.assertEqual(action["seconds"], action["training_s"] +
                                         action["numeric_s"] + action["model_s"])
                        if prop:
                            self.assertEqual(action["calls"][:3], prop["calls"])
                        for rnd, sha in enumerate(action["calls"][-budget:]):
                            query = self.tape.saved[sha]["query"]
                            self.assertEqual(query["prompt"].count("loss="), rnd)
                            self.assertEqual(query["prompt"].count("drop_cost="), 12 if costs else 0)
                            self.assertNotIn("DO NOT READ", query["prompt"])
                            self.assertEqual(len(query["menu"]), 12-rnd)
                            for i, _, _ in action["observations"][:rnd]:
                                self.assertNotIn(i, query["menu"])
                                self.assertIn(f"loss={self.bank[i]['validation'][-1]:.5f}",
                                              query["prompt"])

    def test_unpaid_measurements_are_inaccessible(self):
        cfg = self.row["configs"]
        a = q.decide(self.row, cfg, self.bank, self.tape.infer, 3)
        redacted = [d if p else None for d, p in zip(self.bank, a["seen"])]
        self.assertEqual(q.decide(self.row, cfg, redacted, self.tape.replay, 3, replay=a), a)
        with self.assertRaisesRegex(ValueError, "charge drift"):
            q.decide(self.row, cfg, redacted, self.tape.replay, 3, replay=dict(a, input_tokens=1))
        self.tape.saved[a["calls"][0]]["answer"] = "B"
        with self.assertRaisesRegex(ValueError, "Unverified"):
            q.decide(self.row, cfg, redacted, self.tape.replay, 3, replay=a)

    def test_rejects_bad_menus_costs_and_budgets_before_inference(self):
        cfg = self.row["configs"]
        for invalid in (cfg[:-1], cfg[:11]+[cfg[0]], [cfg[1], cfg[0], *cfg[2:]]):
            with self.assertRaises(ValueError):
                q.propose(dict(self.row, configs=invalid), self.tape.infer)
        for kwargs in (dict(budget=5), dict(budget=3, costs=[1.]*11),
                       dict(budget=6, costs=[float("nan")]*12), dict(budget=3, costs=[-1.]*12)):
            with self.assertRaises(ValueError):
                q.decide(self.row, cfg, self.bank, self.tape.infer, **kwargs)
        self.assertEqual(self.tape.saved, {})
        proposal = q.propose(self.row, self.tape.infer)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            q.decide(self.row, cfg, self.bank, self.tape.infer, 3, proposal=proposal)
