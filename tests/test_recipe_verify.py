"""Replay synthetic sealed decisions, without accessing any experiment outcomes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import recipe_forecast as fc, recipe_generate as gen, recipe_plan as plan
from scripts import recipe_propose as propose, recipe_refit as refit, recipe_search as search
from scripts import recipe_train as train, recipe_verify as verify
from tdmodel.horizon_metrics import read, sha


class FakeQwen:
    def __init__(self, folder, batch_size):
        spec = verify.ROOT/"reports/agent-2026-12-28/weights.json"
        model = read(spec)
        self.identity = dict(model=model["model"], revision=model["revision"], rotations=4,
                             weights_sha256=sha(spec), thinking=False,
                             source_sha256=sha(Path(propose.__file__)))
        self.startup = dict(identity=self.identity, warmup=dict(identity=self.identity))

    def _encode(self, text):
        return [1, 2]

    def choose(self, options, history, context, seed):
        draws = propose.queries(options, history, context, seed)
        for draw in draws:
            draw.update(probabilities=[1.]+[0.]*(len(options)-1), allowed_mass=.9, answer="A",
                        input_tokens=2, output_tokens=1, token_sha256=plan.sha(b"[1, 2]"))
        choice, scores = propose.aggregate(draws)
        return dict(identity=self.identity, choice=choice, scores=scores, draws=draws,
                    seed=seed, input_tokens=8, output_tokens=4, gpu_s=.02, elapsed_s=.03)


class ReplayTests(unittest.TestCase):
    @classmethod
    def _receipt(cls, r, i):
        splits = dict(train=cls.book["train"][str(r["train_bytes"])], validation=cls.book["validation"])
        if r["test"]:
            splits["test"] = cls.book["test"]
        losses = [5.-k*.12+i*.005 for k in range(21)]
        curves = dict(grid=[r["steps"]*j//20 for j in range(21)], train=losses,
                      validation=[x+.01 for x in losses], seconds=list(range(1, 22)))
        return dict(row=r, status="completed", targets=r["steps"]*r["batch"]*64, parameters=r["parameters"],
                    data_sha256=splits, source_sha256=cls.train_source, eval_targets=344064,
                    test=1.8 if r["test"] else None, test_targets=65472 if r["test"] else 0,
                    probes=curves, **{k: [v[j] for j in train.GRID] for k, v in curves.items()},
                    state_sha256="a"*64, start_ns=10**19 if r["test"] else 10,
                    end_ns=10**19+1 if r["test"] else 20, train_seconds=23, prefix_seconds=5)

    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.book = verify.read(verify.CATALOG)[0]
        cls.train_source = {k: sha(verify.ROOT/k) for k in train.SOURCES}
        root = cls.root
        cls.enterClassContext(patch.object(plan, "BOOKS", (161,)))
        cls.enterClassContext(patch.object(verify, "_books", return_value={cls.book["corpus"]: cls.book}))
        plan.save(root/"books.json", [cls.book])
        rows = [r for level in (0, 1) for r in plan.plan(161, level)]
        plan.save(root/"bank.json", rows)
        for i, row in enumerate(rows):
            plan.save(root/"bank"/(row["id"]+".json"), cls._receipt(row, i))
        records = [(search.read_prefix(root, row), 1.75+i*.01) for i, row in enumerate(rows)]
        plan.save(root/"frozen.json", dict(version=fc.VERSION, trace=fc._fit(records, True),
                                          plan=fc._fit(records, False)))
        digest = sha(root/"frozen.json")
        cls.enterClassContext(patch.object(verify, "FROZEN", digest))
        with patch.object(search, "BOOKS", (161,)), patch.object(search, "FROZEN", digest), \
             patch.object(search, "Proposer", FakeQwen), patch("builtins.print"), \
             patch.object(gen, "_completion", return_value=(json.dumps(gen.FALLBACK), [1, 2, 3], .1)):
            search.run(root, None, ["gen", "menu"], 4)
        _, fresh = refit.build(root)
        for i, row in enumerate(fresh):
            plan.save(root/"refit"/(row["id"]+".json"), cls._receipt(row, i))

    def _change(self, name, edit):
        path = self.root/name
        before = path.read_bytes()
        self.addCleanup(path.write_bytes, before)
        obj = read(path)
        edit(obj)
        path.write_text(json.dumps(obj))

    def test_search_and_refit_replay(self):
        report = verify.audit(self.root)
        self.assertEqual(report["totals"]["generated_responses"], 10)
        self.assertEqual(report["totals"]["menu_prompts"], 144)
        self.assertEqual(report["totals"]["policies"], 32)
        self.assertFalse(report["tokenization_replayed"])

    def test_cannot_replace_unassisted_prompt_with_assisted_one(self):
        def swap(obj):
            calls = obj["arms"]
            calls["qwen"]["calls"][0]["prompt"] = calls["trace"]["calls"][0]["prompt"]
        self._change("decisions/b161r0-gen.json", swap)
        with self.assertRaisesRegex(ValueError, "Prompt drift"):
            verify.audit(self.root)

    def test_changed_history_even_if_choice_unchanged(self):
        def edit(obj):
            draw = obj["arms"]["observed"]["calls"][2]["draws"][1]
            draw["prompt"] += " extra validation"
        self._change("decisions/b161r0-menu.json", edit)
        with self.assertRaisesRegex(ValueError, "Prompt drift"):
            verify.audit(self.root)

    def test_generation_is_reparsed(self):
        def edit(obj):
            obj["arms"]["trace"]["calls"][0]["response"] = "invalid response"
        self._change("decisions/b161r0-gen.json", edit)
        with self.assertRaisesRegex(ValueError, "fallback"):
            verify.audit(self.root)

    def test_saved_text_is_checked_against_ids_with_tokenizer(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        tokenizer.decode.return_value = json.dumps(gen.FALLBACK)
        with patch.object(verify, "_tokenizer", return_value=(tokenizer, [3])):
            self.assertTrue(verify.audit(self.root)["tokenization_replayed"])
            tokenizer.encode.return_value = [1, 1]
            with self.assertRaisesRegex(ValueError, "Input tokens changed"):
                verify.audit(self.root)
            tokenizer.encode.return_value = [1, 2]
            tokenizer.decode.return_value = "different text"
            with self.assertRaisesRegex(ValueError, "Generated text differs"):
                verify.audit(self.root)

    def test_no_future_probes(self):
        self._change("bank/b161r0-P0.json", lambda r: r.update(end_ns=10**19))
        with self.assertRaisesRegex(ValueError, "Probe unavailable"):
            verify.audit(self.root)

    def test_wrong_test_fold(self):
        rid = read(self.root/"refit.json")[0]["id"]
        self._change(f"refit/{rid}.json", lambda r: r["data_sha256"].update(test=self.book["validation"]))
        with self.assertRaisesRegex(ValueError, "Stale receipt"):
            verify.audit(self.root)

    def test_permutation_probabilities_are_reaggregated(self):
        def edit(obj):
            call = obj["arms"]["rank"]["calls"][0]
            call["scores"][call["choice"]] += .01
        self._change("decisions/b161r0-menu.json", edit)
        with self.assertRaisesRegex(ValueError, "aggregation"):
            verify.audit(self.root)


class TextTests(unittest.TestCase):
    @unittest.skipUnless((verify.ROOT/plan.DATA/"source161.txt").exists(), "source texts not restored")
    def test_catalog_and_all_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan.save(root/"books.json", read(verify.CATALOG))
            self.assertEqual(len(verify._books(root)), 13)


if __name__ == "__main__":
    unittest.main()
