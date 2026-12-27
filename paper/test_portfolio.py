"""Cross-check the transfer paper's locked comparisons on CPU."""
import unittest

from paper import portfolio as p


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = [p.audited(p.ROOT / name) for name in ("A", "B")]

    def test_decision_criteria_and_reporting(self):
        self.assertEqual([s.scores["primary_pass"] for s in (self.a, self.b)], [False, True])
        self.assertEqual((self.a.kept(p.RULE), self.b.kept(p.RULE)), (31, 18))
        self.assertEqual((self.a.kept(p.SPLIT), self.b.kept(p.SPLIT)), (24, 24))
        for policy, k, regret in ((p.VOTE, 2, .00087), (p.LOCAL, 1, .00342)):
            value = sum(s.measure(policy, k) for s in (self.a, self.b))/2
            self.assertEqual(round(value, 5), regret)

    def test_signed_cost_of_the_static_comparator(self):
        def additional(m):
            return round(self.b.measure(m, 2, "test_difference") -
                         self.b.measure(p.SPLIT, 2, "test_difference"), 5)
        self.assertEqual(additional(p.RULE), .01030)
        self.assertEqual(additional(p.STATIC), -.00248)
        for corpus, expected in (("python", [.03012, .00084, .00062]), ("darwin", [.00351, .00381, .00403])):
            metrics = self.b.scores["subsets"]["dataset="+corpus]["2"]
            self.assertEqual([round(metrics[m]["regret"], 5) for m in (p.RULE, p.STATIC, p.LOCAL)], expected)
        for k in (1, 2):
            self.assertEqual(self.a.measure(p.STATIC, k, "fraction"), k/4)
            self.assertEqual(self.a.measure(p.LOCAL, k, "fraction"), (k+1)/5)

    def test_substitution_diagnostic(self):
        self.assertEqual(self.a.swaps[p.LOCAL]["corpus"]["same_pair"], 1)
        for source, expected in (("own", .00232), ("corpus", .02137)):
            stats = self.b.swaps[p.LOCAL][source]
            self.assertEqual(round(stats["regret"], 5), expected)
            self.assertEqual(stats["retained"], 22/32)

    def test_hindsight_race_selected_on_validation(self):
        self.assertEqual(self.a.best_race(2), "race_10_30")
        self.assertEqual(self.b.best_race(2), "race_15_25")
        for study in (self.a, self.b):
            for k in (1, 2):
                expected = study.scores["metrics"][str(k)][study.best_race(k)]
                self.assertEqual(study.measure("race", k, "test_difference"), expected["test_difference"])
                self.assertEqual(expected["fraction"], (k+1)/5)

    def test_no_replay_reported_as_prospective(self):
        self.assertEqual((self.a.endpoint_kept, self.b.endpoint_kept), (28, 26))
        for study, expected in ((self.a, 52), (self.b, 10)):
            self.assertEqual(study.paths["metrics"][p.BLEND]["path_within_5pct_ppl"], expected)
            self.assertEqual(study.paths["regime"], "retrospective")
        macros = "\n".join(p.meta([self.a, self.b]))
        self.assertIn("Interim analysis", macros)
        self.assertIn("Prospective trajectory evaluation is pending.", macros)
        self.assertNotIn("prospective runs", macros)

    def test_no_cherry_picked_subsets(self):
        with self.assertRaises(ValueError):
            p.build(["A", "D"])

    def test_first_prospective_panel(self):
        c = p.audited(p.ROOT / "C")
        self.assertTrue(c.scores["primary_pass"])
        self.assertLess(c.measure(p.STATIC), c.measure(p.SPLIT))
        self.assertEqual(c.endpoint_kept, 27)
        self.assertEqual(c.paths["regime"], "prospective")
        self.assertEqual(c.paths["metrics"][p.BLEND]["path_within_5pct_ppl"], 22)
