"""Synthetic paired panels only. No model or test files needed."""
from copy import deepcopy
from itertools import product
import json
import unittest

import numpy as np

from scripts import exposure_stats as stats


POLICIES = (*stats.CONTROLS, stats.PRIMARY, "split_low")
EFFECTS = (-.25, -.25, -.125, 0., .125, .5)


def fixture():
    for b, level, seed in product(range(6), stats.LEVELS, stats.SEEDS):
        for i, p in enumerate(POLICIES):
            # Opposing seed effects cancel within each book.
            test = 2.
            if p == stats.PRIMARY:
                test += (seed - .5) + {60_000: EFFECTS[b], 540_000: .125}.get(level, 0.)
            calls = {"grid": 0, "qwen": 25, "all": 3, "extremes": 6, "high_recipe": 6}.get(p, 5)
            rounds = 5 if p == "qwen" else calls or 3
            completed = 10 if rounds == 5 else 12
            search = 480 + calls
            yield dict(dataset=f"b{b}-{level}-{seed}", book=f"b{b}", train_bytes=level,
                       seed_index=seed, search_seed=10*b+seed, deploy_seed=100+10*b+seed,
                       policy=p, cap=600, index=i, lr=(i+1)*.0001, test=test,
                       validation=2., regret=0., first_regret=0., deploy_validation=2.,
                       found_best=1, first_kept=1, test_targets=64_000, eval_targets=1000,
                       deploy_eval_targets=65000, calls=calls, input_tokens=250*calls,
                       output_tokens=7*calls, rounds=rounds, completed=completed,
                       proposed=4*rounds, started=20 if rounds == 5 else 12,
                       worker_s=479., extra_io_s=.75, lm_s=float(calls), numeric_s=.25,
                       search_s=search, deploy_s=40., total_s=search+40,
                       search_usd=search*4.39/7200, usd=(search+40)*4.39/7200,
                       targets=12*6400*512, all_train_targets=13*6400*512)


class ExposureStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(fixture())
        cls.result = stats.summarize(cls.rows, expected_policies=POLICIES)

    def test_paired_book_statistics(self):
        paired = self.result["panels"]["60000"][stats.PRIMARY]["paired"]["grid"]
        self.assertEqual(paired["delta"], 0.)
        self.assertEqual((paired["wins"], paired["ties"], paired["losses"]), (3, 1, 2))
        self.assertEqual(paired["worst_book"], "b5")
        self.assertEqual(paired["worst"], .5)
        self.assertEqual(paired["loo_range"], [-.1, .05])
        self.assertEqual(list(paired["by_book"].values()), list(EFFECTS))
        draws = np.random.default_rng(stats.DRAW_SEED).choice(EFFECTS, (stats.DRAWS, 6))
        self.assertEqual(paired["bootstrap95"], np.percentile(draws.mean(1), [2.5, 97.5]).tolist())
        interaction = self.result["interaction"]["all"]
        self.assertEqual(interaction["delta"], -.125)
        self.assertEqual(interaction["by_book"]["b5"], .375)
        self.assertAlmostEqual(self.result["panels"]["pooled"][stats.PRIMARY]["paired"]["qwen"]["delta"],
                               .125/3)

    def test_costs_and_csv_round_trip(self):
        panel = self.result["panels"]["pooled"]
        self.assertEqual(panel["grid"]["totals"]["calls"], 0)
        qwen = panel["qwen"]
        self.assertEqual(qwen["contexts"], 36)
        self.assertEqual(qwen["full_budget_count"], 36)
        self.assertEqual(qwen["average"]["all_train_targets"], 13*6400*512)
        self.assertEqual(qwen["totals"]["targets"], 36*12*6400*512)
        self.assertEqual(qwen["totals"]["input_tokens"], 36*25*250)
        self.assertEqual(qwen["totals"]["output_tokens"], 36*25*7)
        self.assertAlmostEqual(qwen["paired"]["grid"]["delta_usd"], 25*4.39/7200)
        self.assertEqual(qwen["average"]["total_s"], 545.)
        strings = ({key: str(v) for key, v in r.items()} for r in reversed(self.rows))
        self.assertEqual(stats.summarize(strings), json.loads(json.dumps(self.result, allow_nan=False)))

    def test_clock_can_bind_before_training_target_limit(self):
        # Under the common cap, one finish-all search can afford only two rounds.
        shorter = dict(self.rows[0], proposed=8, started=8, completed=8, rounds=2,
                       targets=8*stats.FULL, all_train_targets=9*stats.FULL,
                       calls=2, input_tokens=500, output_tokens=14, lm_s=2, worker_s=480.)
        result = stats.summarize([shorter] + self.rows[1:])
        record = result["panels"]["60000"]["all"]
        self.assertEqual(record["full_budget_count"], 11)
        self.assertEqual(record["totals"]["targets"], (11*12 + 8)*stats.FULL)

    def test_missing_duplicate_or_unmatched(self):
        missing = [r for r in self.rows if r["policy"] != "split_low"]
        for rows in ([], self.rows[1:], self.rows + self.rows[:1], missing,
                     [r for r in self.rows if r["book"] != "b5"],
                     [r for r in self.rows if r["seed_index"] != 1]):
            with self.assertRaises(ValueError):
                stats.summarize(rows, expected_policies=POLICIES)
        with self.assertRaises(ValueError):
            stats.summarize([r for r in self.rows if r["policy"] != "all"])

    def test_reject_bad_receipts(self):
        for patch in (dict(cap=450), dict(search_s=601), dict(deploy_s=76),
                      dict(targets=13*6400*512, all_train_targets=14*6400*512),
                      dict(all_train_targets=1), dict(usd=0.), dict(search_usd=0.),
                      dict(worker_s=0), dict(total_s=1.), dict(test=float("nan")),
                      dict(test_targets=5), dict(index=1, test=1.), dict(calls=0),
                      dict(output_tokens=-1), dict(input_tokens=1.5), dict(dataset="other"),
                      dict(search_seed=100), dict(deploy_seed=300)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                stats.summarize([dict(self.rows[0], **patch)] + self.rows[1:])
        for change in ("dataset", "seeds", "unpaired"):
            rows = deepcopy(self.rows)
            for r in rows:
                if change == "dataset":
                    r["dataset"] = "shared"
                elif change == "seeds":
                    r["search_seed"] = 1
                elif r["train_bytes"] == 60_000:
                    r["search_seed"] += 1000
            with self.assertRaises(ValueError):
                stats.summarize(rows)
