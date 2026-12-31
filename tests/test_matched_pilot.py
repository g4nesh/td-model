import unittest
from scripts import matched_pilot as pilot


class PilotReplayTests(unittest.TestCase):
    def test_selection_reads_only_pilot_validation_and_pays_full_price(self):
        books = list(range(24))
        rates = pilot.study.WIDE
        panels = {0: dict.fromkeys(rates, 1.)}
        rows = {}
        for b in books:
            item = dict(lr=min(rates), seed=b, gpu=0, seconds=1., targets=100,
                        eval_targets=10, fits=1, weights=str(b), test_loss=1.)
            rows[b,"wide6"] = dict(item, fits=6, targets=600, seconds=6., eval_targets=60)
            if b:
                rows[b,"matched1"] = item
        choices = pilot.replay(books, panels, rows, [0])
        result = pilot.comparison(choices, [rows[b,"wide6"] for b in books])
        self.assertEqual(result["identical_weights"], 24)
        for k in ("seconds", "targets", "all_targets"):
            self.assertAlmostEqual(result[k], 1-29/144)
        rows[1,"matched1"]["lr"] = max(rates)
        with self.assertRaises(ValueError):
            pilot.replay(books, panels, rows, [0])

    def test_two_pilots_choose_mean_validation_winner(self):
        rates = pilot.study.WIDE
        panels = {i:dict.fromkeys(rates,2.) for i in (0,1)}
        panels[0][rates[1]] = 1.
        panels[1][rates[2]] = .5
        self.assertEqual(pilot.route(panels, [0,1]), rates[2])
        with self.assertRaises(ValueError):
            pilot.route(panels, [1,1])
