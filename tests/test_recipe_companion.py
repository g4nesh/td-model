"""Synthetic companion study. All decisions precede even fabricated outcomes."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import recipe_companion as study, recipe_generate as gen, recipe_plan as design
from scripts import recipe_refit as refit, recipe_results as results, recipe_unwrap as unwrap
from tdmodel.horizon_metrics import read


CUSTOM = dict(gen.FALLBACK, lr=.00135)
NEW = dict(gen.FALLBACK, lr=.0008)


def generation(task, draft, probe):
    arms = {}
    for name in refit.GEN_ARMS:
        choice = probe if name in ("early", "best_trace") else gen.FALLBACK
        calls = []
        if name not in refit.CONTROLS:
            response = json.dumps(choice)
            if name == "qwen":
                response = "```json\n"+json.dumps(draft)+"\n```"
            elif name == "static":
                response = "invalid"
            calls = [dict(choice=choice, response=response, input_tokens=750, output_tokens=30,
                          elapsed_s=1., gpu_s=.75, fallback=name in ("qwen", "static"))]
        arms[name] = dict(choice=choice, uses_probes=name != "default", calls=calls, prediction_s=0.)
    return dict(task=task, experiment="gen", arms=arms)


def revision(task, draft):
    arms = {}
    for name in study.REVISION:
        choice = gen.FALLBACK
        if name in ("keep", "trace"):
            choice = results.settings(draft)
        if name in ("projected", "numerical"):
            choice = NEW
        calls = [] if name in ("keep", "numerical") else [
            dict(choice=choice, input_tokens=1100, output_tokens=48, max_new_tokens=96,
                 elapsed_s=2., gpu_s=1.75, fallback=name == "trace")]
        arms[name] = dict(choice=choice, calls=calls, prediction_s=.25 if choice == NEW else 0.)
    return dict(task=task, draft=draft["id"], arms=arms)


def prepare(root):
    bank, drafts, fits = [], [], []
    for i, book in enumerate(design.BOOKS):
        for size in (0, 1):
            rows = design.plan(book, size)
            bank.extend(rows)
            base = rows[0]
            task = base["task"]
            # Shared probe, already trained menu recipe, and wholly new draft.
            if i % 3 == 2:
                draft = dict(base, **CUSTOM, id=task+"-D0", option="D0")
                drafts.append(draft)
            else:
                draft = rows[0 if i % 3 == 0 else 10]
            probe = results.settings(base)
            for option, settings in (("F00", gen.FALLBACK), ("F01", probe)):
                fits.append(dict(base, **settings, id=f"{task}-{option}", option=option,
                                 seed=base["seed"]+100000, test=True))
            gen_doc = generation(task, results.settings(draft), probe)
            design.save(root/"decisions"/f"{task}-gen.json", gen_doc)
            design.save(root/"revisions"/f"{task}.json", revision(task, draft))
    for name, rows in (("bank", bank), ("drafts", drafts), ("refit", fits)):
        design.save(root/f"{name}.json", rows)
    unwrap.build(root)


def outcomes(root):
    for name in ("bank", "drafts", "refit", "extra"):
        for row in read(root/f"{name}.json"):
            data = dict(train="train", validation="validation")
            score = None
            if row["test"]:
                data["test"] = "test"
                score = 2.
                if row["lr"] == NEW["lr"]:
                    score += -.25 if row["train_bytes"] == 65536 else .25
            obj = dict(row=row, status="completed", test=score, test_targets=65472 if row["test"] else 0,
                       test_seconds=.5 if row["test"] else 0., targets=1638400, train_seconds=10.,
                       prefix_seconds=2.5, parameters=row["parameters"], grid=[i*80 for i in refit.STEPS],
                       validation=[2.]*9, data_sha256=data)
            design.save(root/name/f"{row['id']}.json", obj)


class CompanionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        prepare(self.root)

    def test_blind_plan_shared_refits_and_drafts(self):
        root = self.root
        picks, jobs = study.plan(root)
        self.assertEqual(study.plan(root), (picks, jobs))
        self.assertFalse(any((root/k).exists() for k in ("bank", "refit", "extra", "drafts")))
        self.assertEqual((len(picks), len(jobs)), (24, 32))
        self.assertTrue(all(r["test"] and r["seed"] == 710000+design.BOOKS.index(int(r["task"][1:-2]))
                            for r in jobs))
        seal = read(root/"extra_seal.json")["inputs_sha256"]
        self.assertTrue({"unwrapped.json", "unwrap_audit.json", "refit.json"} <= seal.keys())
        self.assertEqual(sum(k.startswith("revisions/") for k in seal), 24)
        for task, group in picks.items():
            initial, rev = group["unwrapped"], group["revise"]
            self.assertEqual(rev["keep"]["fit"], initial["qwen"]["fit"])
            self.assertEqual(rev["projected"]["fit"], rev["numerical"]["fit"])
            self.assertEqual(rev["qwen"]["fit"], task+"-F00")
            self.assertFalse(initial["qwen"]["fallback"])
            self.assertTrue(rev["trace"]["fallback"])
            self.assertTrue(initial["static"]["fallback"])
            self.assertEqual(len(rev["keep"]["probes"]), 4)
            self.assertEqual(rev["numerical"]["input_tokens"], 750)
        for task, option, count in (("b161r0", "P0", 4), ("b821r0", "M06", 5), ("b3177r0", "D0", 5)):
            arm = picks[task]["revise"]["projected"]
            self.assertIn(task+"-"+option, arm["probes"])
            self.assertEqual(len(arm["probes"]), count)

    def test_reporting_and_pricing(self):
        root = self.root
        out = root/"out"
        study.plan(root)
        outcomes(root)
        result = study.report(root, out)
        self.assertEqual(study.report(root, out), result)
        self.assertEqual(read(out/"extra_summary.json"), result)
        self.assertEqual(result["audit"]["extra"]["completed"], 32)
        self.assertEqual(result["unwrap_counts"]["recovered"], 24)
        panel = result["panels"]["pooled"]
        rev = panel["revise"]
        self.assertEqual(rev["keep"]["mean_cost"], panel["unwrapped"]["qwen"]["mean_cost"])
        self.assertEqual(rev["numerical"]["mean_cost"]["tokens"], 780)
        self.assertEqual(rev["trace"]["fallbacks"], 24)
        self.assertEqual(rev["qwen"]["changed_vs_keep"], 16)
        self.assertEqual(rev["projected"]["changed"], 24)
        self.assertEqual(rev["projected"]["ci95"], [0., 0.])
        self.assertEqual(rev["projected"]["ci95_vs_keep"], [0., 0.])
        self.assertEqual(rev["projected"]["ties"], 12)
        self.assertEqual(result["panels"]["high_reuse"]["revise"]["projected"]["wins"], 12)
        self.assertEqual(result["panels"]["low_reuse"]["revise"]["projected"]["losses"], 12)
        with (out/"extra_paired.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 24*15)
        for task, n in (("b161r0", 4), ("b821r0", 5), ("b3177r0", 5)):
            r, = [row for row in rows if row["task"] == task and row["arm"] == "projected"]
            self.assertEqual(int(r["tokens"]), 1928)
            self.assertEqual(float(r["gpu_s"]), 2.5)
            self.assertEqual(float(r["seconds"]), 2.5*n+10+.5+1+2+.25)
            self.assertEqual(float(r["full_fits"]), 1+n/5)
            self.assertEqual(int(r["targets"]), 1638400 + 327680*n)
            self.assertAlmostEqual(float(r["usd"]), float(r["seconds"])*4.39/7200)
        (out/"extra_paired.csv").write_text("preserve")
        with self.assertRaises(ValueError):
            study.report(root, out)
        self.assertEqual((out/"extra_paired.csv").read_text(), "preserve")

    def test_invalid_revision_aborts_without_publishing_plan(self):
        path = self.root/"revisions"/"b161r0.json"
        raw = path.read_bytes()
        for mutate in (lambda doc: doc["arms"].pop("numerical"),
                       lambda doc: doc.update(draft="b821r0-P0"),
                       lambda doc: doc["arms"]["keep"].update(choice=CUSTOM),
                       lambda doc: doc["arms"]["trace"]["calls"][0].update(input_tokens=1),
                       lambda doc: doc["arms"]["trace"]["calls"][0].update(output_tokens=97)):
            doc = json.loads(raw)
            mutate(doc)
            path.write_text(json.dumps(doc))
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                study.plan(self.root)
            self.assertFalse((self.root/"extra.json").exists())

    def test_prior_fit_seed_and_sealed_revisions_required(self):
        old = self.root/"refit.json"
        raw = old.read_bytes()
        rows = json.loads(raw)
        rows[0]["seed"] += 1
        old.write_text(json.dumps(rows))
        with self.assertRaises(ValueError):
            study.plan(self.root)
        old.write_bytes(raw)
        study.plan(self.root)
        changed = self.root/"revisions"/"b161r0.json"
        changed.write_bytes(changed.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            study.report(self.root, self.root/"out")


if __name__ == "__main__":
    unittest.main()
