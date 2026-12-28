"""Parity against decisions sealed before the new search and input boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import agent_select as select, shortlist


def workers():
    out = []
    for x in sorted(shortlist.example().values(), key=lambda x: x["lr"]):
        row = {k: x[k] for k in shortlist.RECIPE_KEYS}
        row.update(seed=42, dataset="synthetic", architecture="causal_mixer", width=128, wd=.075)
        steps = row["steps"]
        out.append(dict(row=row, stage="prefix", status="completed", updates=steps//5,
                        train=x["train"], validation=x["validation"], targets=512*(steps//5),
                        grid=[steps*j//20 for j in range(5)]))
    return out


class AgentSelectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = select.build(json.loads(json.dumps(select.fit(), sort_keys=True)))

    def test_all_previous_heldout_series_and_qwen_fusions(self):
        reports = Path(__file__).resolve().parents[1] / "reports"
        count = 0
        for path in [reports/"reversal-2026-12-27",
                     *(reports/"portfolio-2026-12-27"/s for s in "CDEF")]:
            inputs = json.loads((path/"issued.json").read_text())["inputs"]
            gate = json.loads((path/"gate.json").read_text())
            ranks = gate["rankings"]
            for key, group in ranks["early"].items():
                ids = sorted(group, key=lambda i: inputs[i]["lr"])
                kwargs = {}
                if "scores" in gate:
                    kwargs = dict(llm_ranking=[ids.index(i) for i in ranks["llm"][key]],
                                  llm_scores=[gate["scores"][i] for i in ids])
                decisions = self.selector([inputs[i] for i in ids], **kwargs)
                for name in set(decisions) & set(ranks):
                    self.assertEqual([ids[i] for i in decisions[name]], ranks[name][key], (key, name))
                if "rp_local" in ranks:
                    for policy, base in (("high_rp_local", "rp_local"), ("high_recipe", "rp_local_recipe")):
                        order = [ids[-1], *(i for i in ranks[base][key] if i != ids[-1])]
                        self.assertEqual([ids[i] for i in decisions[policy]], order, (key, policy))
                else:
                    self.assertIn("fusion75_gap_ratio", decisions)
                count += 1
        self.assertEqual(count, 128)

    def test_no_outcomes_io_mutation_or_implicit_votes(self):
        panel = workers()
        before = deepcopy(panel)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Inference I/O")), \
             patch.object(Path, "read_text", side_effect=AssertionError("Inference I/O")):
            base = self.selector(panel)
            with_llm = self.selector(panel, [2, 0, 1, 3])
        self.assertEqual(panel, before)
        self.assertNotIn("llm", base)
        self.assertNotIn("fusion75_gap_ratio", with_llm)
        self.assertIn("rank75_gap_ratio", with_llm)
        self.assertTrue(all(base[k] == with_llm[k] for k in base))
        for order in with_llm.values():
            self.assertEqual(sorted(order), list(range(4)))
        for i, p in enumerate(panel):
            p.update(telemetry={"irrelevant": i}, elapsed_s=400-i)
            p["row"]["run_id"] = f"run-{i}"
        self.assertEqual(self.selector(panel), base)

    def test_recipe_only_without_curves(self):
        panel = workers()
        expected = self.selector(panel)["high_recipe"]
        with patch.object(select.rate_portfolio, "predict", side_effect=AssertionError("Dynamic model")):
            self.assertEqual(self.selector.recipe([p["row"] for p in panel]), expected)
            with self.assertRaises(ValueError):
                self.selector.recipe([dict(p["row"], train=p["train"]) for p in panel])

    def test_reject_unmatched_or_late_receipts(self):
        for changed in (dict(stage="suffix"), dict(status="failed"), dict(test=1),
                        dict(grid=[0, 128, 256, 384, 513]), dict(updates=511),
                        dict(train=[1.]*6), dict(validation=[1.]*7), dict(targets=0)):
            panel = workers()
            panel[2].update(changed)
            with self.assertRaises(ValueError):
                self.selector(panel)
        for changed in (dict(seed=41), dict(lr=.00167), dict(wd=0), dict(steps=3200)):
            panel = workers()
            panel[1]["row"].update(changed)
            with self.assertRaises(ValueError):
                self.selector(panel)
        with self.assertRaises(ValueError):
            self.selector(workers()[::-1])

    def test_invalid_language_model_output(self):
        for order, scores in (([0, 0, 1, 2], None), (None, [.25]*4),
                              ([0, 1, 2, 3], [.3, .4, .2, .1]),
                              ([0, 1, 2, 3], [float("nan"), .3, .2, .1])):
            with self.assertRaises(ValueError):
                self.selector(workers(), order, scores)
        with patch.object(Path, "read_bytes", return_value=b"{}"), self.assertRaises(ValueError):
            select.fit()
