"""Only an isolated, exactly delimited JSON block can bypass the format fallback."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import recipe_generate as gen, recipe_plan as plan, recipe_unwrap as unwrap


RECIPE = dict(optimizer="Adam", lr=.0012, wd=.00008, schedule="cosine")
TEXT = json.dumps(RECIPE, indent=2)


def call(response):
    try:
        choice, failed = gen.parse(response), False
    except ValueError:
        choice, failed = gen.FALLBACK.copy(), True
    return dict(choice=choice, fallback=failed, response=response,
                input_tokens=700, output_tokens=65, elapsed_s=1., gpu_s=.9)


def decisions(task):
    arms = {}
    for k in unwrap.refit.GEN_ARMS:
        if k in ("early", "best_trace", "default"):
            chosen = gen.FALLBACK if k == "default" else dict(RECIPE, lr=.00032, wd=.0001)
            calls = []
        else:
            text = TEXT if k == "qwen" else f"```json\n{TEXT}\n```"
            calls = [call(text)]
            chosen = calls[0]["choice"]
        arms[k] = dict(choice=chosen, calls=calls, uses_probes=k != "default", prediction_s=.01)
    return dict(task=task, experiment="gen", arms=arms)


class UnwrapTest(unittest.TestCase):
    def test_exact_fences_and_valid_unfenced(self):
        for opening in ("```", "```json"):
            for newline in ("\n", "\r\n"):
                text = newline.join((opening, TEXT, "```"))
                choice, audit = unwrap.recover(call(text))
                self.assertEqual(choice, RECIPE)
                self.assertEqual(audit["response_sha256"], plan.sha(text.encode()))
                self.assertTrue(audit["original_fallback"] and audit["recovered"] and audit["changed"])
                self.assertFalse(audit["fallback"])
        choice, audit = unwrap.recover(call(TEXT))
        self.assertEqual(choice, RECIPE)
        self.assertFalse(audit["original_fallback"] or audit["recovered"] or audit["changed"])
        choice, audit = unwrap.recover(call(f"```\n{json.dumps(gen.FALLBACK)}\n```"))
        self.assertTrue(audit["recovered"])
        self.assertFalse(audit["changed"])

    def test_no_prefix_suffix_or_content_repair(self):
        fenced = f"```json\n{TEXT}\n```"
        for response in ("leading "+fenced, fenced+"more", fenced+"\n", " "+fenced, fenced+fenced,
                         f"```\n{fenced}\n```", f"```json{TEXT}```", f"```JSON\n{TEXT}\n```",
                         fenced.replace("0.0012", "0.012"), fenced.replace("8e-05", "0.1"),
                         fenced.replace("{", '{"lr":0.0012,'), fenced.replace("Adam", "SGD")):
            with self.subTest(response=response):
                choice, audit = unwrap.recover(call(response))
                self.assertEqual(choice, gen.FALLBACK)
                self.assertTrue(audit["original_fallback"] and audit["fallback"])
                self.assertFalse(audit["recovered"] or audit["changed"])

    def test_inconsistent_original_rejected(self):
        with self.assertRaisesRegex(ValueError, "Strict decision mismatch"):
            unwrap.recover(dict(call(TEXT), fallback=True))

    def test_complete_audit_without_receipts_or_menu(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plan, "BOOKS", (161,)):
            root = Path(tmp)
            first = root/"decisions"/"b161r0-gen.json"
            plan.save(first, decisions("b161r0"))
            before = first.read_bytes()
            with self.assertRaises(FileNotFoundError):
                unwrap.build(root)
            self.assertFalse((root/"unwrapped.json").exists())
            plan.save(first.with_name("b161r1-gen.json"), decisions("b161r1"))
            choices, audit = unwrap.build(root)
            self.assertEqual(unwrap.build(root), (choices, audit))
            self.assertEqual(first.read_bytes(), before)
            self.assertEqual(audit["decisions_sha256"][first.name], plan.sha(before))
            self.assertEqual(audit["counts"], dict(generated=10, original_fallback=8,
                                                   recovered=8, changed=8, fallback=0))
            self.assertEqual(choices["b161r0"].keys(), unwrap.refit.GEN_ARMS)
            self.assertEqual(choices["b161r0"]["trace"], RECIPE)
            self.assertEqual(choices["b161r1"]["early"], decisions("b161r1")["arms"]["early"]["choice"])
            first.write_bytes(before + b"\n")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                unwrap.build(root)
