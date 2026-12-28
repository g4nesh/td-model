"""Synthetic coverage, Qwen prompt boundaries and replay for the reuse study."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import agent_bank, agent_qwen as qwen, agent_search as search, agent_results
from scripts import agent_select, exposure_bank as bank, exposure_search as study
from scripts import exposure_select as rules, exposure_text as books
from tdmodel.trajectory_collect import file_sha, write_json
from tests.test_agent_search import records, response, IO


class ExposureSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = agent_select.build()

    def test_binding_restores_original_study_even_after_error(self):
        def state():
            return (search.POLICIES, search.CAPS, search.PRIMARY, search.FUSIONS, search.select,
                    search.seal, search.search, search.source_hashes, agent_bank.CORPORA, agent_bank.row,
                    qwen.context, qwen.CORPORA, qwen.row, qwen.proposal, qwen.rank_query,
                    agent_results.expected_manifest)
        before = state()
        with self.assertRaisesRegex(RuntimeError, "exit"), study.binding():
            self.assertEqual(search.POLICIES, (*before[0], *rules.EXTRA))
            self.assertEqual(len(search.POLICIES), 32)
            self.assertEqual(search.CAPS, (600,))
            self.assertEqual(search.PRIMARY, "reversal_split")
            self.assertEqual(study.datasets(0)+study.datasets(1), bank.CORPORA)
            self.assertEqual(len(bank.CORPORA), 36)
            self.assertIn("scripts/exposure_select.py", search.source_hashes())
            raise RuntimeError("exit")
        self.assertEqual(before, state())

    def test_menus_are_paired_and_prompt_hides_replica(self):
        with study.binding():
            menus, prompts, digests = {}, {}, set()
            for d in bank.CORPORA:
                meta = bank.metadata(d)
                book, size = meta["book"], meta["train_bytes"]
                q = qwen.proposal(d, [], 0., 0.)
                self.assertEqual(menus.setdefault(book, q["menu"]), q["menu"])
                self.assertEqual(prompts.setdefault((book, size), q["prompt"]), q["prompt"])
                self.assertNotIn(d, q["prompt"])
                self.assertIn(f"on {book}, {books.SOURCES[book]['language']} text, {size} unique", q["prompt"])
                self.assertEqual(agent_results.expected_manifest(d), books.expected_manifest(book))
                inputs = [search.prefix(r) for r in records(d)[:4]]
                self.assertTrue(qwen.rank_query(d, inputs, 0)["prompt"].startswith(qwen.context(d)))
                digests.add(qwen.digest(q))
            self.assertEqual((len(menus), len(prompts), len(digests)), (6, 18, 36))

    def test_every_policy_uses_the_same_budget_and_charges_all_calls(self):
        with study.binding():
            d = bank.CORPORA[0]
            recs = records(d)
            first = response(qwen.proposal(d, [], 0., 0.))["choices"]
            for p in search.POLICIES:
                with self.subTest(policy=p):
                    result = search.run_policy(d, p, recs, self.selector, response, IO)
                    m = agent_results.measure(p, result, 600, recs, dict(deploy_s=40.))
                    self.assertEqual(m["targets"], 12*search.FULL)
                    self.assertLessEqual(m["search_s"], 600)
                    self.assertEqual(m["all_train_targets"], 13*search.FULL)
                    rank = p == "qwen" or p in search.FUSIONS
                    self.assertEqual(m["calls"], 0 if p == "grid" else m["rounds"]*(5 if rank else 1))
                    self.assertEqual(m["lm_s"], .25*m["calls"])
                    self.assertEqual(m["input_tokens"], 320*m["calls"])
                    self.assertEqual(m["output_tokens"], 0 if p == "grid" else m["rounds"]*(11 if rank else 7))
                    if p != "grid":
                        self.assertEqual(result["rounds"][0]["proposed"], first)
                    if p in rules.EXTRA:
                        self.assertEqual((m["proposed"], m["completed"]), (20, 10))
            with self.assertRaises(ValueError):
                search.cut(result, 450)

    def test_exploratory_choices_are_invariant_to_hidden_outcomes(self):
        with study.binding():
            d = bank.CORPORA[-1]
            recs = records(d)
            alternate = deepcopy(recs)
            for r in alternate:
                for k in ("train", "validation"):
                    r[k][5:] = [999., 888.]
            for p in rules.EXTRA:
                def decide(rows):
                    return search.select(d, p, [9, 1, 2, 17], [], rows, self.selector, response)
                self.assertEqual(decide(recs), decide(alternate), p)

    def test_both_shards_resume_and_replay_across_all_contexts(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(study.binding())
        self.enterContext(patch.object(search, "POLICIES", ("early_low_reuse", "grid")))
        write_json(root/"history.json", self.selector.history)
        write_json(root/"weights.json", dict(model=qwen.MODEL, revision=qwen.REV))
        write_json(root/"freeze.json", dict(history=file_sha(root/"history.json"),
                   rates=list(bank.RATES), revision=qwen.REV, sha256=search.source_hashes(),
                   rows=[bank.row(d, 0) for d in bank.CORPORA]))
        binding = file_sha(root/"freeze.json")
        (root/"search"/"final").mkdir(parents=True)
        for gpu in (0, 1):
            profile = root/f"profile{gpu}"
            for stage in ("prefix", "final"):
                folder = profile/"profile"/stage
                folder.mkdir(parents=True)
                write_json(folder/"fixture.json", dict(setup_s=IO["resume"], checkpoint_s=IO["save"]))
            for stage in ("profile", "verify"):
                write_json(profile/(stage+".json"), dict(status="passed"))
            index = {}
            for d in study.datasets(gpu):
                for rec in records(d):
                    rid = rec["row"]["run_id"]
                    path = root/"search"/"final"/(rid+".json")
                    write_json(path, dict(rec, binding=binding))
                    index[rid] = dict(final=file_sha(path))
            write_json(root/"search"/f"complete{gpu}.json", dict(binding=binding, records=index,
                       gpu=gpu, status="completed", phase="search", interrupted=[]))
        write_json(root/"inference-lock.json", dict(inputs=search.lock_inputs(root)))

        def init(agent, root, folder, gpu):
            agent.directory = root/"agent"/str(gpu)
            agent.directory.mkdir(parents=True, exist_ok=True)
            agent.identity = dict(gpu=gpu, source=file_sha(qwen.__file__), model=qwen.MODEL,
                                  revision=qwen.REV, weights=file_sha(root/"weights.json"))
            agent._infer = lambda q: dict(response(q), **agent.identity)

        with patch.object(qwen.Qwen, "__init__", init):
            for gpu in (0, 1):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)):
                    search.search(root, gpu, None)
                    with self.assertRaisesRegex(ValueError, "resume"):
                        search.search(root, gpu, None)
                    search.search(root, gpu, None, resume=True)
        plan = search.seal(root)
        self.assertEqual(search.seal(root, audit=True), plan)
        self.assertEqual(len(plan["selected"]), 36)
        self.assertEqual(len(plan["traces"]), 72)
        self.assertEqual(len(plan["queries"]), 36*5)
        path = root/"agent"/"0"/(bank.CORPORA[0]+"-grid.json")
        altered = json.loads(path.read_text())
        altered["rounds"][0]["best"] = -1
        path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "Decision drift"):
            search.seal(root, audit=True)
