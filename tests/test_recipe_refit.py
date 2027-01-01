"""Synthetic decisions and validation curves. No model, corpus or GPU needed."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import recipe_refit as study
from scripts import recipe_plan as plan


def decision(task, exp):
    arms = {}
    for name in study.ARMS[exp]:
        calls = []
        if name not in study.CONTROLS:
            if exp == "gen":
                calls = [dict(input_tokens=800, output_tokens=45 if name == "qwen" else 42,
                              max_new_tokens=96, elapsed_s=.55, gpu_s=.5, fallback=name == "static")]
            else:
                calls = [dict(input_tokens=1000+i, output_tokens=4, elapsed_s=.55, gpu_s=.5)
                         for i in range(3)]
        if exp == "menu":
            choice = list(reversed(plan.GRID)) if name == "trace" else list(plan.GRID)
        elif name in ("early", "best_trace"):
            choice = dict(optimizer="Adam", lr=.00032, schedule="cosine", wd=.0001)
        else:
            choice = dict(optimizer="AdamW", lr=.00055, schedule="cosine", wd=.075)
        arms[name] = dict(choice=choice, calls=calls, prediction_s=.02,
                          uses_probes=name not in ("grid", "default"))
    return dict(task=task, experiment=exp, arms=arms, extra_metadata="covered by seal")


class RefitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(plan, "BOOKS", (161,)))
        rows = [r for i in range(2) for r in plan.plan(161, i)]
        plan.save(self.root/"bank.json", rows)
        for task in ("b161r0", "b161r1"):
            for exp in study.ARMS:
                plan.save(self.root/"decisions"/f"{task}-{exp}.json", decision(task, exp))
        for row in rows:
            # Any read of a probe or an unselected candidate would fail.
            if row["option"] in plan.GRID:
                losses = [5.-i*.1 for i in range(21)]
                losses[-1] = 2. if row["option"] == "M02" else 1.3
                plan.save(self.root/"bank"/(row["id"]+".json"), dict(
                    status="completed", row=row, test=None, test_targets=0,
                    grid=[i*80 for i in study.STEPS], validation=[losses[i] for i in study.STEPS],
                    probes=dict(validation=losses)))

    def test_common_seed_tie_break_charges_and_shared_refits(self):
        picks, rows = study.build(self.root)
        self.assertEqual(study.build(self.root), (picks, rows))
        self.assertEqual(len(rows), 6)
        self.assertEqual(len({r["id"] for r in rows}), 6)
        self.assertTrue(all(r["test"] and r["seed"] == 710000 for r in rows))
        self.assertEqual(len(json.loads((self.root/"seal.json").read_text())["decisions_sha256"]), 4)
        for task, experiments in picks.items():
            gen, menu = experiments["gen"], experiments["menu"]
            self.assertEqual(menu["qwen"]["fit"], gen["qwen"]["fit"])
            self.assertEqual(menu["qwen"]["option"], "M06")
            self.assertEqual(menu["trace"]["option"], "M10")
            self.assertEqual(menu["qwen"]["finished"], [task+"-"+opt for opt in plan.GRID])
            self.assertEqual(menu["qwen"]["input_tokens"], 3003)
            self.assertEqual(menu["qwen"]["output_tokens"], 12)
            self.assertEqual(menu["qwen"]["gpu_s"], 1.5)
            self.assertEqual(menu["grid"]["probes"], [])
            self.assertEqual(gen["default"]["probes"], [])
            self.assertEqual(gen["early"]["finished"], [])
            self.assertEqual(gen["early"]["probes"], [task+"-"+opt for opt in plan.PROBES])
            self.assertTrue(gen["static"]["fallback"])
            self.assertEqual(gen["trace"]["output_tokens"], 42)
            self.assertEqual(gen["qwen"]["output_tokens"], 45)
            self.assertEqual(gen["best_trace"]["input_tokens"], 0)

    def test_all_tasks_and_arms_required_before_any_validation(self):
        last = self.root/"decisions"/"b161r1-menu.json"
        doc = json.loads(last.read_text())
        del doc["arms"]["grid"]
        last.write_text(json.dumps(doc))
        with patch.object(study, "_endpoint") as opened:
            with self.assertRaises(ValueError):
                study.build(self.root)
            last.unlink()
            with self.assertRaises(FileNotFoundError):
                study.build(self.root)
            opened.assert_not_called()
        self.assertFalse((self.root/"seal.json").exists())

    def test_seal_covers_nonchoice_data_and_precedes_first_validation(self):
        with patch.object(study, "_endpoint", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            study.build(self.root)
        self.assertTrue((self.root/"seal.json").exists())
        last = self.root/"decisions"/"b161r1-gen.json"
        last.write_text(last.read_text().replace("covered by seal", "unreported edit"))
        with patch.object(study, "_endpoint") as opened, self.assertRaises(ValueError):
            study.build(self.root)
        opened.assert_not_called()
        self.assertFalse((self.root/"refit.json").exists())

    def test_bad_costs_and_choices_abort_before_selection(self):
        for exp, change in (
            ("gen", lambda a: a.update(choice=dict(a["choice"], wd=.25))),
            ("gen", lambda a: a["calls"][0].update(output_tokens=97)),
            ("gen", lambda a: a["calls"][0].update(max_new_tokens=128)),
            ("menu", lambda a: a["calls"][1].update(input_tokens=900)),
            ("menu", lambda a: a["calls"][1].update(output_tokens=3)),
            ("menu", lambda a: a["calls"][1].update(identity={"model": "changed"})),
            ("menu", lambda a: a["calls"][1].update(choice="M00")),
            ("menu", lambda a: a.update(choice=["M02", "M02", "M04"])),
            ("menu", lambda a: a.update(choice=["P0", "M02", "M04"])),
            ("menu", lambda a: a.update(uses_probes=False)),
            ("menu", lambda a: a.update(prediction_s=-.2)),
        ):
            path = self.root/"decisions"/f"b161r0-{exp}.json"
            original = path.read_bytes()
            doc = json.loads(original)
            change(doc["arms"]["trace"])
            path.write_text(json.dumps(doc))
            with self.subTest(exp=exp), patch.object(study, "_endpoint") as opened:
                with self.assertRaises(ValueError):
                    study.build(self.root)
                opened.assert_not_called()
            path.write_bytes(original)

    def test_contaminated_validation_receipt_is_rejected(self):
        path = self.root/"bank"/"b161r0-M02.json"
        doc = json.loads(path.read_text())
        doc.update(test=1.1, test_targets=1024)
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "unblinded"):
            study.build(self.root)
        self.assertFalse((self.root/"refit.json").exists())
