"""Selection invariants on synthetic prefixes. No study outcomes are used."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from scripts import agent_select, exposure_select as rules
from tdmodel import reversal


def prefixes(size=60000):
    return [
        dict(row=dict(steps=6400, train_bytes=size, parameters=1825280, lr=lr,
                      schedule="cosine", seed=42, dataset="synthetic",
                      architecture="causal_mixer", width=320, wd=.075),
             train=[5., 3., 2., 1.75, 1.5], validation=[5., 3., 2., 1.75, val])
        for lr, val in zip((.0003, .0007, .0015, .003), (1.375, 1.25, 1.75, 1.375))
    ]


class ExposureSelectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = agent_select.build(json.loads(json.dumps(agent_select.fit())))

    def test_rules_are_pure_and_deterministic(self):
        panel = prefixes()
        before = deepcopy(panel)
        history = deepcopy(self.selector.history)
        self.assertEqual(len(rules.EXTRA), len(set(rules.EXTRA)))
        self.assertTrue(set(rules.NEED_QWEN) < set(rules.EXTRA))
        with patch.object(Path, "read_text", side_effect=AssertionError("Inference I/O")), \
             patch.object(Path, "read_bytes", side_effect=AssertionError("Inference I/O")):
            for name in rules.EXTRA:
                qwen = ([1, 2, 3, 0], [.1, .4, .3, .2]) if name in rules.NEED_QWEN else ()
                result = rules.order(name, self.selector, panel, *qwen)
                self.assertEqual(sorted(result), [0, 1, 2, 3], name)
                self.assertEqual(result, rules.order(name, self.selector, panel, *qwen), name)
        self.assertEqual(panel, before)
        self.assertEqual(self.selector.history, history)

    def test_gap_weights_and_unit_weight_parity(self):
        panel = prefixes()
        model = self.selector.history["previous"]["model"]
        fits = model["fitted"]
        values = {}
        for i, x in agent_select._prefix_panel(panel).items():
            baseline = reversal.predict(model, x)["reversal_split"]["validation"]
            self.assertEqual(rules._weighted_loss(fits, x, 1.), baseline)
            f = reversal._features(x)
            values[i] = [reversal._apply(fits[k], f)[0] for k in ("train", "gap")]
        for name, weight in (("split_train_only", 0.), ("split_gap_half", .5),
                             ("split_gap_three_halves", 1.5), ("split_gap_double", 2.)):
            expected = sorted(values, key=lambda i: max(0., values[i][0] + weight*values[i][1]))
            self.assertEqual(rules.order(name, self.selector, panel), expected)

    def test_reuse_threshold_and_low_protection(self):
        split = [1, 2, 3, 0]
        protected = [1, 0, 2, 3]
        selector = Mock(return_value=dict(reversal_split=split))
        for size in (60000, 102400, 102401, 180000, 540000):
            panel = prefixes(size)
            panel[0]["validation"][-1] = 2.
            panel[3]["validation"][-1] = 1.875
            expected = protected if size <= 102400 else split
            self.assertEqual(rules.order("split_low", selector, panel), protected)
            self.assertEqual(rules.order("split_low_reuse", selector, panel), expected)
            self.assertEqual(rules.order("early_low_reuse", None, panel), expected)
        for base in ([0, 2, 3, 1], [3, 0, 2, 1]):
            selector.return_value = dict(reversal_split=base)
            self.assertEqual(rules.order("split_low", selector, prefixes()), base)

    def test_guard_preserves_winner_breaks_ties_by_split_and_requires_growth(self):
        panel = prefixes()
        split = [1, 2, 3, 0]
        selector = Mock(return_value=dict(reversal_split=split))
        self.assertEqual(rules.order("split_gap_guard", selector, panel), [1, 3, 2, 0])
        panel[2]["validation"][2] += .25
        self.assertEqual(rules.order("split_gap_guard", selector, panel), split)

    def test_rank_weights_and_partner_ties(self):
        selector = Mock(return_value=dict(reversal_split=[0, 1, 2, 3], high_rp_local=[3, 2, 1, 0]))
        panel, ranking = prefixes(), [1, 2, 3, 0]
        self.assertEqual(rules.order("split_rank_primary", selector, panel), [3, 2, 1, 0])
        self.assertEqual(rules.order("split_rank_qwen", selector, panel, ranking), [1, 2, 0, 3])
        self.assertEqual(rules.order("split_rank_qwen75", selector, panel, ranking), [1, 0, 2, 3])

    def test_reject_invalid_or_unpurchased_votes(self):
        for name, ranking, scores in (("unknown", None, None), ("split_rank_qwen", None, None),
                                      ("split_rank_qwen75", [0, 1, 2, 2], None),
                                      ("split_rank_qwen", [0, 1, 2, 3], [.25, .5, .25, 0.]),
                                      ("split_low", [0, 1, 2, 3], None),
                                      ("early_low_reuse", None, [.25]*4)):
            with self.assertRaises(ValueError):
                rules.order(name, self.selector, prefixes(), ranking, scores)

    def test_reject_mismatched_panels_and_late_data_even_without_selector(self):
        for change in (dict(steps=3200), dict(parameters=7), dict(train_bytes=180000),
                       dict(schedule="flat"), dict(seed=43), dict(lr=.004)):
            panel = prefixes()
            panel[1]["row"].update(change)
            with self.assertRaises(ValueError):
                rules.order("early_low_reuse", None, panel)
        for change in (dict(test=1.), dict(validation=[1.]*6), dict(train=[1.]*4)):
            panel = prefixes()
            panel[0].update(change)
            with self.assertRaises(ValueError):
                rules.order("split_train_only", self.selector, panel)
