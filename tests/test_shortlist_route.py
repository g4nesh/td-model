import unittest
from scripts import shortlist_route as route


class RoutingTest(unittest.TestCase):
    def test_routes(self):
        choices = route.schedule()
        self.assertEqual(len(choices), 48)
        self.assertEqual(sum(c["spend"] for c in choices.values()), 18)
        for k, c in choices.items():
            self.assertEqual(c, choices[k[:-1]+"0"])
            self.assertEqual(c["spend"], int(c["gap"] < .02))
        with self.assertRaises(ValueError):
            route.route({"tier": "agent"})

    def test_same_budget_expectation(self):
        choices, rows = route.schedule(), []
        for k in choices:
            for s in range(3):
                for m, cost in (("plan2", 3), ("plan3", 4), ("gp6", 7), ("reuse6", 7)):
                    loss = 1. if m != "plan3" or choices[k]["spend"] else 2.
                    rows.append(dict(key=k, deploy_seed=s, policy=m, test=loss, tier=k.split("-")[0],
                                     dataset=k.split("-")[1], total_s=cost))
        result = route.evaluate(rows, choices)["methods"]
        self.assertEqual(result["routed"]["test"], 1.)
        self.assertEqual(result["uniform"]["test"], 1.+.375*.625)
        self.assertEqual(result["uniform"]["total_s"], result["routed"]["total_s"])
        self.assertAlmostEqual(result["gp6"]["routed_savings"], 1-3.375/7)
