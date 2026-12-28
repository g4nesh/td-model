"""Closed-loop, information boundary and budget checks using only CPU fixtures."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import agent_bank as bank, agent_qwen as qwen, agent_search as search, agent_select
from tdmodel.trajectory_collect import file_sha, write_json


DATASET = bank.CORPORA[0]
IO = dict(save=.3, resume=.2)


def records(dataset=DATASET):
    """A synthetic reversal with a 40 second full cost and a timed segment at each probe."""
    grid = [bank.STEPS * p // 100 for p in (0, 5, 10, 15, 20, 30, 100)]
    result = []
    for i in range(len(bank.RATES)):
        train = [5., 3., 2.8+i*.005, 2.7+i*.005, 2.5+i*.005, 2.3+i*.005, 1.+i*.005]
        validation = [5., 3., 2.8+i*.005, 2.7+i*.005, 2.5+i*.005, 2.45-i*.004, 2.2-i*.01]
        result.append(dict(row=bank.row(dataset, i), stage="full", status="completed",
                           train=train, validation=validation, grid=grid, targets=bank.STEPS*512,
                           setup_s=.4, checkpoint_s=.4, elapsed_s=40., eval_targets=len(grid)*16384,
                           updates=bank.STEPS, segments=[
                               dict(start=a, stop=b, elapsed_s=39*(b-a)/bank.STEPS if b else .2)
                               for a, b in zip([0]+grid[:-1], grid, strict=True)]))
    return result


def response(query):
    """Propose in a prompt-dependent order. Rank by LR position after undoing rotations."""
    menu = query["menu"]
    n = len(menu)
    offset = int(qwen.digest(query)[:8], 16) % n
    positions = ([(offset+j) % n for j in range(4)] if query["kind"] == "propose"
                 else [menu.index(3)])
    steps = []
    for pos in positions:
        probs = ([float(i == pos) for i in range(n)] if query["kind"] == "propose"
                 else [(i+1)/10 for i in menu])
        steps.append(dict(position=pos, probabilities=probs, allowed_mass=.8))
    return dict(query=query, choices=[menu[i] for i in positions], steps=steps,
                answer=",".join(qwen.LETTERS[i] for i in positions), elapsed_s=.25,
                input_tokens=320, output_tokens=2*len(positions)-1,
                prompt_sha256=qwen.digest(query["prompt"]))


class PromptTests(unittest.TestCase):
    def test_show_only_paid_feedback_and_exclude_used_rates(self):
        recs = records()
        first = qwen.proposal(DATASET, [], 0, 0)
        self.assertEqual(sorted(first["menu"]), list(range(24)))
        self.assertEqual(first, qwen.proposal(DATASET, [], 0, 0))
        history = [[search.visible(recs[i], i, stop) for i, stop in enumerate([0, 20, 100, 100])]]
        history[0][0].update(train=98765., validation=98765., test=98765.)
        history[0][1]["validation"] = 6.12345
        history[0][2]["validation"] = 2.12345
        prompt = qwen.proposal(DATASET, history, 2.2, 99.)
        self.assertEqual(sorted(prompt["menu"]), list(range(4, 24)))
        self.assertNotIn("98765", prompt["prompt"])
        self.assertIn("6.12345", prompt["prompt"])
        self.assertIn("2.12345", prompt["prompt"])
        self.assertIn("9.8 full runs", prompt["prompt"])
        self.assertIn("500 single-A100 seconds", prompt["prompt"])
        prefixes = [search.prefix(r) for r in recs[4:8]]
        ranking = qwen.rank_query(DATASET, prefixes, 0, history)
        self.assertNotIn("98765", ranking["prompt"])
        self.assertNotIn("6.12345", ranking["prompt"])
        self.assertIn("2.12345", ranking["prompt"])
        with self.assertRaises(ValueError):
            qwen.rank_query(DATASET, recs[4:8], 0)
        with self.assertRaises(ValueError):
            qwen.proposal(DATASET, history*2, 4.4, 198.)

    def test_matched_prefix_precision_and_no_worker_metadata(self):
        recs = records()[:4]
        recs[0]["train"][4] = 1.23456789
        recs[0]["validation"][4] = 2.76543219
        recs[0]["telemetry"] = [998877.]
        prefixes = [search.prefix(r) for r in recs]
        self.assertEqual(set(prefixes[0]), {"row", "train", "validation"})
        self.assertEqual(prefixes[0]["train"][-1], 1.23457)
        self.assertEqual(prefixes[0]["validation"][-1], 2.76543)
        self.assertEqual(len(prefixes[0]["validation"]), 5)
        query = qwen.rank_query(DATASET, prefixes, 0)
        self.assertIn("1.23457", query["prompt"])
        self.assertIn("2.76543", query["prompt"])
        self.assertNotIn("998877", query["prompt"])

    def test_balanced_rotation_and_invalid_probability_receipts(self):
        prefixes = [search.prefix(r) for r in records()[:4]]
        draws = [response(qwen.rank_query(DATASET, prefixes, j)) for j in range(4)]
        for pos in zip(*(d["query"]["menu"] for d in draws), strict=True):
            self.assertEqual(sorted(pos), list(range(4)))
        self.assertEqual(qwen.aggregate(draws), ([3, 2, 1, 0], [.1, .2, .3, .4]))
        for corrupt in (draws[:3], draws[::-1]):
            with self.assertRaises(ValueError):
                qwen.aggregate(corrupt)
        for bad in ([.1, -.1, .5, .5], [.2]*4, [float("nan")]*4):
            invalid = deepcopy(draws)
            invalid[0]["steps"][0]["probabilities"] = bad
            with self.assertRaises(ValueError):
                qwen.aggregate(invalid)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch CPU tensors required")
    def test_constrained_logits_mask_repeats_and_count_forced_commas(self):
        import torch
        agent = object.__new__(qwen.Qwen)
        agent.identity = {}
        agent.alphabet = list(range(26))
        agent.comma = 26
        agent.tok = Mock()
        agent.tok.apply_chat_template.return_value = "synthetic request"
        agent.tok.return_value.input_ids.to.return_value = torch.arange(9)[None]
        agent.tok.decode.side_effect = lambda ids: "".join((qwen.LETTERS+",")[i] for i in ids)
        # Every forward prefers A over B over C over D, and the out-of-menu comma over all.
        logits = torch.zeros((1, 1, 27))
        logits[0, 0, :4] = torch.tensor([4., 3., 2., 1.])
        logits[0, 0, agent.comma] = 9.
        agent.model = Mock(return_value=SimpleNamespace(logits=logits, past_key_values="cached"))
        query = dict(kind="propose", menu=[8, 3, 6, 9], count=4, prompt="synthetic")
        tensor = torch.tensor
        with patch.object(torch.cuda, "synchronize"), patch.object(
                torch, "tensor", side_effect=lambda x, device: tensor(x, device="cpu")):
            draw = agent._infer(query)
        self.assertEqual(draw["choices"], [8, 3, 6, 9])
        self.assertEqual(draw["answer"], "A,B,C,D")
        self.assertEqual((draw["input_tokens"], draw["output_tokens"]), (9, 7))
        for j, step in enumerate(draw["steps"]):
            self.assertEqual(step["probabilities"][:j], [0.]*j)
            self.assertLess(step["allowed_mass"], .1)
            call = agent.model.call_args_list[j].kwargs
            if j:
                self.assertEqual(call["input_ids"].tolist(), [[j-1, 26]])
                self.assertEqual(call["past_key_values"], "cached")


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = agent_select.fit()
        cls.selector = agent_select.build(cls.history)

    def setUp(self):
        self.recs = records()
        self.enterContext(patch.object(search, "time", SimpleNamespace(monotonic=lambda: 10.)))

    def run_search(self, policy, recs=None, llm=response):
        return search.run_policy(DATASET, policy, self.recs if recs is None else recs,
                                 self.selector, llm, IO)

    def test_all_policies_equal_targets_independent_rounds_and_exact_costs(self):
        initial, later = set(), set()
        for policy in search.POLICIES:
            with self.subTest(policy=policy):
                result = self.run_search(policy)
                rounds = result["rounds"]
                full = policy in ("grid", "all")
                direct = policy in search.DIRECT
                self.assertEqual(len(rounds), 3 if full else 6 if direct else 5)
                if policy != "grid":
                    initial.add((tuple(rounds[0]["proposed"]), rounds[0]["calls"][0]))
                    later.add(tuple(rounds[1]["proposed"]))
                used, finished = set(), set()
                seconds, targets = 0., 0
                for r in rounds:
                    self.assertEqual(sorted(r["ranked"]), sorted(r["proposed"]))
                    self.assertTrue(used.isdisjoint(r["proposed"]))
                    used.update(r["proposed"])
                    stops = [p["seen"] for p in r["observed"]]
                    expected = ([100]*4 if full else [0, 0, 100, 100] if direct
                                else [10, 30, 100, 100] if policy == "halving" else [20, 20, 100, 100])
                    self.assertEqual(sorted(stops), expected)
                    self.assertEqual([p["index"] for p in r["observed"]], sorted(r["proposed"]))
                    for p in r["observed"]:
                        i, stop = p["index"], p["seen"]
                        self.assertNotIn("test", p)
                        if stop == 0:
                            self.assertEqual(p, {"index": i, "seen": 0})
                        else:
                            self.assertEqual(p["validation"], self.recs[i]["validation"][search.GRID.index(stop)])
                        if stop == 100:
                            finished.add(i)
                    self.assertEqual(r["best"], max(finished))
                    model_rank = policy == "qwen" or policy in search.FUSIONS
                    calls = 0 if policy == "grid" else 5 if model_rank else 1
                    self.assertEqual(len(r["calls"]), calls)
                    self.assertEqual(r["input_tokens"], 320*calls)
                    self.assertEqual(r["output_tokens"], 0 if not calls else 7+calls-1)
                    self.assertEqual(r["lm_s"], calls*.25)
                    worker = sum(40 if s == 100 else (.6+.39*s) if s else 0 for s in stops)
                    extra = 0 if direct or full else 7*.3+5*.2 if policy == "halving" else 4*.3+2*.2
                    self.assertAlmostEqual(r["worker_s"], worker)
                    self.assertAlmostEqual(r["extra_io_s"], extra)
                    self.assertEqual(r["targets"], bank.STEPS*512*sum(stops)//100)
                    probes = sum(search.GRID.index(s)+1 for s in stops if s)
                    self.assertEqual(r["eval_targets"], probes*2*8192)
                    seconds += worker + extra + calls*.25
                    targets += r["targets"]
                    self.assertAlmostEqual(r["cumulative_s"], seconds)
                    self.assertEqual(r["cumulative_targets"], targets)
                self.assertEqual(targets, 12*bank.STEPS*512)
                self.assertLessEqual(seconds, 600)
                for cap in search.CAPS:
                    paid = search.cut(result, cap)
                    self.assertEqual(paid, rounds[:len(paid)])
                    self.assertLessEqual(paid[-1]["cumulative_s"], cap)
                    if len(paid) < len(rounds):
                        self.assertGreater(rounds[len(paid)]["cumulative_s"], cap)
        self.assertEqual(len(initial), 1)
        self.assertGreater(len(later), 1)

    def test_unpaid_losses_and_unpaid_segment_costs_cannot_affect_any_policy(self):
        for policy in search.POLICIES:
            with self.subTest(policy=policy):
                expected = self.run_search(policy)
                observed = {p["index"]: p["seen"] for r in expected["rounds"] for p in r["observed"]}
                altered = deepcopy(self.recs)
                for i, rec in enumerate(altered):
                    stop = observed.get(i, 0)
                    if stop == 100:
                        continue
                    rec["elapsed_s"] = 9000.
                    for j, pct in enumerate(search.GRID):
                        if not stop or pct > stop:
                            rec["train"][j] = 111.
                            rec["validation"][j] = 0.
                            rec["segments"][j]["elapsed_s"] = 9000.
                self.assertEqual(self.run_search(policy, altered), expected)

    def test_current_terminal_values_never_rank_current_offers(self):
        offers = [3, 1, 0, 2]
        alternate = deepcopy(self.recs)
        for i, rec in enumerate(alternate):
            rec["validation"][-1] = 1000.+i
            rec["train"][-1] = 999.+i
        for policy in search.POLICIES:
            with self.subTest(policy=policy):
                def decide(rows):
                    return search.select(DATASET, policy, offers, [], rows, self.selector, response)
                self.assertEqual(decide(self.recs), decide(alternate))
        half = search.select(DATASET, "halving", offers, [], self.recs, self.selector, response)
        self.assertEqual(half[:2], ([2, 1, 0, 3], [30, 100, 100, 10]))

    def test_different_feedback_changes_only_its_own_history(self):
        seen_queries = []

        def call(query):
            seen_queries.append(query)
            return response(query)

        expected = self.run_search("qwen", llm=call)
        first = expected["rounds"][0]
        altered = deepcopy(self.recs)
        altered[first["best"]]["validation"][-1] = 8.76543
        updated = self.run_search("qwen", altered, call)
        self.assertEqual(first["calls"], updated["rounds"][0]["calls"])
        self.assertNotEqual(expected["rounds"][1]["calls"], updated["rounds"][1]["calls"])
        self.assertFalse(any("8.76543" in q["prompt"] for q in seen_queries[:30]))
        self.assertIn("8.76543", seen_queries[30]["prompt"])
        self.assertEqual(self.run_search("qwen"), expected)

    def test_budget_exhaustion_and_corrupted_responses_block_search(self):
        with self.assertRaises(ValueError):
            self.run_search("unsupported")
        llm = Mock(side_effect=lambda q: dict(response(q), elapsed_s=61.))
        partial = self.run_search("high_recipe", llm=llm)
        self.assertEqual(llm.call_count, 5)
        self.assertEqual(len(partial["rounds"]), 5)
        self.assertGreater(partial["rounds"][-1]["cumulative_s"], 600.)
        self.assertEqual(search.cut(partial, 600), partial["rounds"][:4])
        self.assertEqual(search.cut(partial, 450), partial["rounds"][:3])
        self.assertEqual(search.cut(partial, 300), partial["rounds"][:2])
        with self.assertRaisesRegex(ValueError, "Unknown cap"):
            search.cut(partial, 601)
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.run_search("qwen", llm=lambda q: dict(response(q), choices=[0]*4))
        with self.assertRaisesRegex(ValueError, "complete round"):
            search.cut(dict(rounds=[dict(cumulative_s=301)]), 300)

    def test_complete_search_with_cached_queries_replays_and_detects_drift(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(search, "POLICIES", ("qwen", "high_recipe", "grid")))
        write_json(root/"history.json", self.history)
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
            for dataset in bank.CORPORA[4*gpu:4*gpu+4]:
                for rec in records(dataset):
                    rid = rec["row"]["run_id"]
                    path = root/"search"/"final"/(rid+".json")
                    write_json(path, dict(rec, binding=binding))
                    index[rid] = dict(final=file_sha(path))
            write_json(root/"search"/f"complete{gpu}.json", dict(binding=binding, records=index,
                       gpu=gpu, status="completed", phase="search", interrupted=[]))
        write_json(root/"inference-lock.json", dict(inputs=search.lock_inputs(root)))

        def init(agent, root, folder, gpu):
            agent.directory = root/"agent"/str(gpu)
            agent.directory.mkdir(parents=True)
            agent.identity = dict(gpu=gpu, source=file_sha(qwen.__file__), model=qwen.MODEL,
                                  revision=qwen.REV, weights=file_sha(root/"weights.json"))
            agent._infer = lambda q: dict(response(q), **agent.identity)

        with patch.object(qwen.Qwen, "__init__", init):
            for gpu in (0, 1):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)):
                    search.search(root, gpu, None)
        plan = search.seal(root)
        self.assertEqual(search.seal(root, audit=True), plan)
        self.assertEqual(len(plan["traces"]), 8*3)
        # Five rounds of five calls plus six direct calls share the first proposal.
        self.assertEqual(len(plan["queries"]), 8*(5*5+6-1))
        self.assertEqual(len(plan["selected"][DATASET]), 3*len(search.CAPS))
        path = root/"agent"/"0"/(DATASET+"-qwen.json")
        saved = path.read_text()
        altered = json.loads(saved)
        altered["rounds"][0]["best"] = -1
        path.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "Decision drift"):
            search.seal(root, audit=True)
        path.write_text(saved)
        # Even a matching receipt digest cannot legitimize exposure of an audit label.
        receipt = search.validate(root, 0)
        rid = bank.row(DATASET, 0)["run_id"]
        path = root/"search"/"final"/(rid+".json")
        path.write_text(json.dumps(dict(json.loads(path.read_text()), test=.01)))
        receipt["records"][rid]["final"] = file_sha(path)
        with self.assertRaisesRegex(ValueError, "Invalid search record"):
            search.load_bank(root, receipt, DATASET)
        (root/"weights.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "bindings changed"):
            search.verify_lock(root)
