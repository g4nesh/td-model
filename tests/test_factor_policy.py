"""Probe the factorial search boundary on synthetic validation curves."""
from collections import Counter
import copy
import itertools
import json
from pathlib import Path
import unittest

from scripts import factor_policy as f, scale_policy as p, scale_plan


def draw(q, index=0):
    return dict(query=q, input_tokens=123, output_tokens=1, elapsed_s=.125,
                answer=f.lm.LETTERS[index], choices=[q["menu"][index]],
                steps=[dict(position=index, allowed_mass=.8,
                            probabilities=[float(j == index) for j in range(len(q["menu"]))])])


def selector(prefixes):
    assert len(prefixes) == 4
    assert all(len(x["train"]) == len(x["validation"]) == 5 for x in prefixes)
    return dict(rp_local=[3, 1, 0, 2], reversal_split=[2, 0, 1, 3])


class FactorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = f.configs()
        self.row = dict(seed=11, train_bytes=60000, parameters=1825280, dataset="fixture")
        self.bank = [dict(train=[6 - j / 4 for j in range(21)],
                          validation=[6 - j / 5 + i / 1000 for j in range(21)],
                          seconds=[1 + j + i / 4 for j in range(21)]) for i in range(32)]

    def decide(self, name, infer=draw, replay=None):
        return f.decide(name, self.row, self.cfg, self.bank, selector, infer, replay)

    def test_factorial_coverage_and_balanced_grid(self):
        factors = ((.00001, .0005), (8, 16), ("adam", "adamw"), (.00024, .00062, .00115, .00225))
        keys = ("wd", "batch", "optimizer", "lr")
        self.assertEqual([tuple(c[k] for k in keys) for c in self.cfg],
                         list(itertools.product(*factors)))
        for k in keys[:3]:
            self.assertEqual(sorted(Counter(self.cfg[i][k] for i in f.BALANCED).values()), [3, 3])
            self.assertEqual(len({self.cfg[4*i][k] for i in f.FIXED}), 2)
        self.assertEqual([sum(self.cfg[i]["lr"] == r for i in f.BALANCED) for r in f.RATES],
                         [1, 2, 2, 1])

    def test_exact_charges_and_replay_every_arm(self):
        schemas = set(p.decide("grid", self.row, p.configs(False, 0), self.bank[:12], None, None))
        for name in f.METHODS:
            with self.subTest(name=name):
                receipt = self.decide(name)
                self.assertEqual(set(receipt), schemas)
                paid = [0] * 32
                for i, pct, digest in receipt["observations"]:
                    self.assertGreater(pct, paid[i])
                    self.assertEqual(len(digest), 64)
                    paid[i] = pct
                self.assertEqual(receipt["seen"], paid)
                self.assertEqual(sum(paid), 600)
                self.assertEqual(receipt["choice"], paid.index(100))
                self.assertEqual(receipt["targets"], 19660800)
                self.assertEqual(receipt["updates"], sum(pct * (64 if self.cfg[i]["batch"] == 8 else 32)
                                                         for i, pct in enumerate(paid)))
                self.assertEqual(receipt["training_s"], sum(self.bank[i]["seconds"][pct//5]
                                                             for i, pct in enumerate(paid) if pct))
                calls = len(receipt["calls"])
                self.assertEqual(receipt["input_tokens"], 123 * calls)
                self.assertEqual(receipt["output_tokens"], calls)
                self.assertEqual(receipt["model_s"], .125 * calls)
                self.assertEqual(self.decide(name, replay=receipt), receipt)
                with self.assertRaisesRegex(ValueError, "replay mismatch"):
                    self.decide(name, replay=dict(receipt, choice=1000))

    def test_same_first_offer_and_paid_validation_feedback_only(self):
        first = set()
        for name in ("reuse_32", "qwen_direct", *p.SCREEN):
            calls = []
            receipt = self.decide(name, lambda q: calls.append(q) or draw(q))
            proposals = [q for q in calls if "Untried bundles" in q["prompt"]]
            self.assertEqual([len(q["menu"]) for q in proposals], [8, 7, 6])
            first.add(f.lm.digest(proposals[0]))
            chosen = [q["menu"][0] for q in proposals]
            self.assertEqual(len(set(chosen)), 3)
            for rnd, q in enumerate(proposals):
                self.assertNotIn("train=", q["prompt"])
                self.assertLessEqual(len(q["menu"]), 26)
                for i, pct in enumerate(receipt["seen"]):
                    if pct:
                        line = f"{p.label(self.cfg[i])} {pct}% valid={self.bank[i]['validation'][pct//5]:.5f}"
                        self.assertEqual(line in q["prompt"], i//4 in chosen[:rnd])
            for j in chosen:
                paid = sorted(receipt["seen"][4*j:4*j+4])
                self.assertEqual(paid, [20, 20, 60, 100] if name in p.SCREEN else [0, 0, 100, 100])
        self.assertEqual(len(first), 1)

    def test_direct_choices_are_locked_before_measuring(self):
        events = []
        def record(q):
            events.append(("pick", len(q["menu"])))
            return draw(q)
        def observe(i, pct):
            events.append(("fit", pct))
            return {"validation": [2.]}
        f._action("qwen_direct", self.row, self.cfg, observe, None, record)
        self.assertEqual(events, [(kind, n) for k in (8, 7, 6) for kind, n in
                                  [("pick", k), ("pick", 4), ("pick", 3), ("fit", 100), ("fit", 100)]])

    def test_invisible_suffixes_and_future_times_cannot_change_decisions(self):
        for name in f.METHODS:
            original = copy.deepcopy(self.bank)
            before = self.decide(name)
            for i, pct in enumerate(before["seen"]):
                stop = pct//5 + 1 if pct else 0
                for key in ("train", "validation", "seconds"):
                    self.bank[i][key][stop:] = [float("nan")] * (21 - stop)
                self.bank[i]["test"] = float("nan")
            self.assertEqual(self.decide(name, replay=before), before)
            self.bank = original

    def test_screen_and_threshold_match_frozen_scale_policy(self):
        indices = [4*j+k for j in f.FIXED for k in range(4)]
        local_cfg, local_bank = ([seq[i] for i in indices] for seq in (self.cfg, self.bank))
        for size in (60000, 102400, 102401, 180000):
            self.row["train_bytes"] = size
            for name in ("qwen", "blend50", "reuse_32"):
                expected = p.decide(name, self.row, local_cfg, local_bank, selector, draw)
                result = self.decide("fixed_" + name)
                self.assertEqual(result["choice"], indices[expected["choice"]])
                self.assertEqual([result["seen"][i] for i in indices], expected["seen"])
                self.assertEqual(result["calls"], expected["calls"])
                self.assertEqual(result["updates"], expected["updates"])

    def test_bad_inputs_and_corrupted_draws(self):
        with self.assertRaises(ValueError):
            self.decide("unused")
        with self.assertRaises(ValueError):
            self.decide("qwen", lambda q: dict(draw(q), choices=[999]))
        self.cfg.reverse()
        with self.assertRaises(ValueError):
            self.decide("balanced_grid")

    @unittest.skipUnless(Path(scale_plan.HISTORY).is_file(), "Frozen library absent")
    def test_real_frozen_history_works_on_new_parameters(self):
        frozen = p.frozen.build(json.loads(Path(scale_plan.HISTORY).read_text()))
        for width in (320, 1152, 2432):
            row = dict(self.row, parameters=scale_plan.kernel.parameters(width))
            actual = f.decide("blend50", row, self.cfg, self.bank, frozen, draw)
            self.assertEqual(actual["output_tokens"], 3)
