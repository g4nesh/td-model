"""End-to-end reporting tests using fabricated decisions and training receipts."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import recipe_plan as plan, recipe_refit as seal, recipe_results as report


def decisions(task, exp, novel):
    arms = {}
    for arm in seal.ARMS[exp]:
        calls = []
        if arm not in seal.CONTROLS:
            calls = [dict(input_tokens=800, output_tokens=35 if exp == "gen" else 4,
                          elapsed_s=1., gpu_s=.75, fallback=exp == "gen" and arm == "static")
                     for _ in range(1 if exp == "gen" else 3)]
        if exp == "menu":
            choice = ["M10", "M14", "M02"] if arm == "trace" else list(plan.GRID)
        elif arm in ("early", "best_trace"):
            choice = report.settings(plan.recipes()[0])
        elif arm == "trace" and novel:
            choice = dict(optimizer="AdamW", lr=.001195, schedule="cosine", wd=.061)
        else:
            choice = dict(optimizer="AdamW", lr=.00055, schedule="cosine", wd=.075)
        arms[arm] = dict(choice=choice, calls=calls, prediction_s=.125 if arm == "trace" else 0.,
                         uses_probes=arm not in ("grid", "default"))
    return dict(task=task, experiment=exp, arms=arms)


def receipt(row, test=None):
    data = dict(train=row["train_bytes"], validation="validation")
    if test is not None:
        data["test"] = "test"
    v = {"M06": 1., "M10": 1.25}.get(row["option"], 1.5)
    return dict(status="completed", row=row, data_sha256=data, test=test, start_ns=42,
                test_seconds=.5 if row["test"] else 0., test_targets=65472 if row["test"] else 0,
                parameters=row["parameters"], targets=row["steps"] * row["batch"] * 64,
                train_seconds=10., prefix_seconds=2.5, validation=[v]*9, grid=[i*80 for i in seal.STEPS],
                probes=dict(validation=[v]*21))


def synthetic(root):
    rows = []
    for i, book in enumerate(plan.BOOKS):
        for j in range(2):
            group = plan.plan(book, j)
            rows.extend(group)
            task = group[0]["task"]
            for exp in seal.ARMS:
                plan.save(root/"decisions"/f"{task}-{exp}.json", decisions(task, exp, i < 8))
    plan.save(root/"bank.json", rows)
    for r in rows:
        plan.save(root/"bank"/(r["id"]+".json"), receipt(r))
    picks, fits = seal.build(root)
    for r in fits:
        test = 2.
        if r["lr"] == .001195:
            test += -.5 if r["train_bytes"] == 65536 else .5
        elif r["lr"] == .0011:
            test += [-.25, 0., .5][(r["seed"]-710000) % 3]
        plan.save(root/"refit"/(r["id"]+".json"), receipt(r, test))
    return picks


class RecipeReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.picks = synthetic(cls.root)
        for name in ("b161r0-P0.42.started", "b161r0-P0.2.started", "b161r0-P0.2.failed",
                     "b161r0-P1.3.started"):
            plan.save(cls.root/"bank"/".audit"/(name+".json"), {})
        cls.summary, cls.rows, cls.books = report.report(cls.root)

    def test_paired_bootstrap_averages_before_resampling(self):
        panels = self.summary["panels"]
        self.assertEqual((len(self.rows), len(self.books)), (384, 192))
        gen = panels["pooled"]["gen"]["trace"]
        self.assertEqual((gen["n_tasks"], gen["n_books"], gen["changed"]), (24, 12, 16))
        self.assertEqual((gen["wins"], gen["ties"], gen["losses"]), (0, 12, 0))
        # Opposing within-book effects cancel exactly in every paired draw.
        self.assertEqual(gen["ci95"], [0., 0.])
        self.assertAlmostEqual(panels["high_reuse"]["gen"]["trace"]["delta_vs_qwen"], -1/3)
        self.assertAlmostEqual(panels["low_reuse"]["gen"]["trace"]["delta_vs_qwen"], 1/3)
        self.assertEqual(panels["gelu"]["gen"]["trace"]["n_books"], 8)
        self.assertEqual(panels["swiglu"]["gen"]["trace"]["changed"], 0)
        self.assertEqual(panels["pooled"]["gen"]["static"]["fallbacks"], 24)
        menu = panels["pooled"]["menu"]["trace"]
        self.assertEqual((menu["wins"], menu["ties"], menu["losses"], menu["changed"]), (4, 4, 4, 24))
        self.assertAlmostEqual(menu["delta_vs_qwen"], 1/12)
        self.assertLess(menu["ci95"][0], 0)
        self.assertGreater(menu["ci95"][1], 0)

    def test_replay_charges_prefix_once_and_inference_once(self):
        pooled = self.summary["panels"]["pooled"]
        gen = pooled["gen"]["trace"]["mean_cost"]
        self.assertEqual((gen["full_fits"], gen["targets"], gen["tokens"]), (1.8, 2949120, 835))
        self.assertEqual(gen["seconds"], 4*2.5 + 10 + .5 + 1 + .125)
        self.assertEqual(pooled["gen"]["default"]["mean_cost"]["full_fits"], 1)
        menu = pooled["menu"]["trace"]["mean_cost"]
        self.assertEqual((menu["full_fits"], menu["targets"], menu["gpu_s"]), (4.8, 7864320, 2.25))
        self.assertEqual(menu["seconds"], 4*2.5 + 3*10 + 10 + .5 + 3 + .125)
        self.assertAlmostEqual(menu["usd"], menu["seconds"] * 4.39 / 7200)
        self.assertEqual(pooled["menu"]["trace"]["totals"]["tokens"], 2412*24)
        self.assertEqual(pooled["menu"]["grid"]["mean_cost"]["full_fits"], 4)
        bank = self.summary["audit"]["bank"]
        self.assertEqual((bank["completed"], bank["seconds"]), (480, 4800))
        self.assertEqual(bank["failed"], ["b161r0-P0.2"])
        self.assertEqual(bank["incomplete"], ["b161r0-P1.3"])
        self.assertEqual(self.summary["audit"]["refit"]["completed"], 88)

    def test_exports_idempotent_and_existing_files_safe(self):
        out = self.root/"report"
        report.write(self.root, out)
        report.write(self.root, out)
        with (out/"paired.csv").open() as csv_file:
            self.assertEqual(len(list(csv.DictReader(csv_file))), 384)
        with (out/"books.csv").open() as csv_file:
            self.assertEqual(len(list(csv.DictReader(csv_file))), 192)
        self.assertEqual(json.loads((out/"summary.json").read_text()), self.summary)
        blocked = self.root/"protected"
        plan.save(blocked/"summary.json", {"important": True})
        with self.assertRaisesRegex(ValueError, "Refusing"):
            report.write(self.root, blocked)
        self.assertEqual(json.loads((blocked/"summary.json").read_text()), {"important": True})
        self.assertFalse((blocked/"paired.csv").exists())

    def test_invalid_inputs_cannot_produce_a_report(self):
        path = self.root/"picks.json"
        original = path.read_bytes()
        for change in (lambda a: a.pop("grid"),
                       lambda a: a["trace"].update(fit=self.picks["b161r1"]["menu"]["trace"]["fit"]),
                       lambda a: a["trace"].update(fit=a["qwen"]["fit"]),
                       lambda a: a["trace"].update(probes=[]),
                       lambda a: a["trace"].update(input_tokens=1),
                       lambda a: a["trace"].update(finished=["b161r0-M02"]*3),
                       lambda a: a["trace"].update(prediction_s=-.1)):
            data = json.loads(original)
            change(data["b161r0"]["menu"])
            try:
                path.write_text(json.dumps(data))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    report.report(self.root)
            finally:
                path.write_bytes(original)

    def test_bad_or_contaminated_receipts_fail_closed(self):
        for job, change in (("bank/b161r0-P0", {"targets": 0}), ("bank/b161r0-P0", {"test": 1.}),
                            ("bank/b161r0-M06", {"train_seconds": 11.}),
                            ("refit/b161r0-F00", {"test": True}), ("refit/b161r0-F00", {"test": None}),
                            ("refit/b161r0-F00", {"status": "failed"})):
            path = self.root/(job+".json")
            original = path.read_bytes()
            try:
                path.write_text(json.dumps({**json.loads(original), **change}))
                with self.subTest(job=job, change=change), self.assertRaises(ValueError):
                    report.report(self.root)
            finally:
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
