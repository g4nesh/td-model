"""Budget and information boundaries on synthetic records only."""
from copy import deepcopy
from itertools import permutations, product
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import agent_qwen as qwen, agent_results, agent_search as search, agent_select
from scripts import retrieval_policies as rules
from tests.test_agent_search import DATASET, IO, records, response
from tests.test_exposure_select import prefixes


class RetrievalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = agent_select.build()

    def setUp(self):
        self.enterContext(patch.multiple(search, POLICIES=rules.POLICIES, select=rules.select,
                                         run_policy=rules.run_policy, CAPS=(600,)))
        self.recs = records()

    def execute(self, policy, rows=None, model=response, replay=None):
        return search.run_policy(DATASET, policy, self.recs if rows is None else rows,
                                 self.selector, model, IO, replay)

    def test_frozen_history_includes_retrieval_and_split(self):
        # Re-fitting pinned source reports can vary in low bits with BLAS.
        # Exercise the digest check with the local fit as a fixture.
        original = self.selector.history
        with patch.object(rules, "HISTORY_DIGEST", qwen.digest(original)):
            self.assertEqual(rules.build(original)(prefixes()), self.selector(prefixes()))
            for key in ("rates", "previous"):
                with self.assertRaisesRegex(ValueError, "predictor drift"):
                    rules.build(dict(original, **{key: {}}))

    def test_fusions_differ_and_ties_have_explicit_preferences(self):
        local, split = [0, 1, 2, 3], [3, 2, 1, 0]
        self.assertEqual(rules._blend(local, split, 2), [1, 2, 0, 3])
        # Both 3:1 variants can overturn the preferred pair in an exact tie.
        rival = [2, 0, 3, 1]
        self.assertEqual(rules._blend(local, rival, 3)[:2], [0, 2])
        self.assertEqual(rules._blend(rival, local, 1)[:2], [0, 2])
        for a, b in product(permutations(range(4)), repeat=2):
            for w in (1, 2, 3):
                ranking = rules._blend(a, b, w)
                self.assertEqual(ranking, rules._blend(b, a, 4-w))
                self.assertEqual(sorted(ranking), [0, 1, 2, 3])
                if a[0] == b[0]:
                    self.assertEqual(ranking[0], a[0])

    def test_gates_hedge_and_minimax(self):
        local, split = [3, 2, 1, 0], [1, 2, 0, 3]
        selector = Mock(return_value=dict(rp_local=local, reversal_split=split))
        heavy, light = prefixes(102400), prefixes(102401)  # exactly 32 passes vs slightly less
        self.assertEqual(rules.order("reuse_gate", selector, heavy), split)
        self.assertEqual(rules.order("reuse_gate", selector, light), local)
        self.assertEqual(rules.order("winner_hedge", selector, heavy)[:2], [3, 1])
        self.assertEqual(rules.order("minimax", selector, heavy)[0], 2)
        self.assertEqual(rules.order("reuse_low", selector, heavy)[:2], [2, 0])
        self.assertEqual(rules.order("reuse_low", selector, light),
                         rules.order(rules.PRIMARY, selector, light))
        selector.return_value["reversal_split"] = [3, 0, 2, 1]
        self.assertEqual(rules.order("winner_hedge", selector, light),
                         rules.order(rules.PRIMARY, selector, light))

    def test_fail_closed_on_bad_inputs_and_votes(self):
        for update in (dict(width=512), dict(steps=3200), dict(train_bytes=20000),
                       dict(seed=66), dict(schedule="flat"), dict(parameters=20)):
            x = prefixes()
            x[1]["row"].update(update)
            with self.assertRaises(ValueError):
                rules.order(rules.PRIMARY, self.selector, x)
        for update in (dict(test=1), dict(train=[1.]*6), dict(validation=[float("nan")]*5)):
            x = prefixes()
            x[0].update(update)
            with self.assertRaises(ValueError):
                rules.order(rules.PRIMARY, self.selector, x)
        for name in rules.HYBRIDS:
            with self.assertRaises(ValueError):
                rules.order(name, self.selector, prefixes(), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            self.execute("slate_typo")
        with self.assertRaisesRegex(ValueError, "Invalid component"):
            invalid = Mock(return_value=dict(rp_local=[0]*4, reversal_split=[0, 1, 2, 3]))
            rules.order(rules.PRIMARY, invalid, prefixes())

    def test_original_decisions_and_current_offer_censoring(self):
        later = deepcopy(self.recs)
        for rec in later:
            rec.update(test=99., elapsed_s=999., telemetry=[9999.])
            rec["train"][5:] = rec["validation"][5:] = [900., 800.]
        for name in rules.POLICIES:
            offered = [0] if name == "grid_full" else [8, 2, 17, 23]

            def decide(method, rows):
                return method(DATASET, name, offered, [], rows, self.selector, response)

            baseline = decide(rules.select, self.recs)
            self.assertEqual(baseline, decide(rules.select, later), name)
            if name in ("qwen", "grid", "reversal_split", "rp_local"):
                self.assertEqual(baseline, decide(rules._select, self.recs), name)

    def test_shared_slates_and_closed_loop_costs_and_replay(self):
        self.assertEqual(len(set(rules.POLICIES)), len(rules.POLICIES))
        self.assertEqual(len(set(rules.TAPE)), 20)
        common = set()
        for name in rules.POLICIES:
            with self.subTest(name=name):
                model = Mock(side_effect=response)
                result = self.execute(name, model=model)
                self.assertEqual(self.execute(name, replay=result), result)
                m = agent_results.measure(name, result, 600, self.recs, dict(deploy_s=40.))
                self.assertEqual(m["targets"], 12*search.FULL)
                self.assertEqual(m["all_train_targets"], 13*search.FULL)
                calls = (5 if rules.uses_proposal(name) else 0)
                ranks = (20 if name in ("qwen", "slate_qwen") else 0)
                self.assertEqual(m["calls"], calls+ranks)
                self.assertEqual(m["lm_s"], .25*model.call_count)
                self.assertEqual(m["input_tokens"], 320*(calls+ranks))
                self.assertEqual(m["output_tokens"], 7*calls+ranks)
                rounds = result["rounds"]
                tape = tuple(i for t in rounds for i in t["proposed"])
                if rules.uses_proposal(name):
                    common.add(rounds[0]["calls"][0])
                elif name in rules.SLATES:
                    self.assertEqual(tape, rules.TAPE)
                    for call in model.call_args_list:
                        self.assertEqual(call.args[0]["kind"], "rank")
                        self.assertIn("from this search []", call.args[0]["prompt"])
                else:
                    self.assertEqual(tape, search.NO_AGENT)
                if name not in ("grid", "grid_full"):
                    self.assertEqual((m["started"], m["completed"]), (20, 10))
                    for t in rounds:
                        self.assertEqual(sorted(p["seen"] for p in t["observed"]), [20, 20, 100, 100])
        self.assertEqual(len(common), 1)

    def test_sequential_grid_uses_stranded_budget_and_excludes_unfunded_winner(self):
        for rec in self.recs:
            rec["elapsed_s"] = 65.
        grouped = search.cut(self.execute("grid"), 600)
        sequential = search.cut(self.execute("grid_full"), 600)
        self.assertEqual(grouped[-1]["cumulative_targets"], 8*search.FULL)
        self.assertEqual(sequential[-1]["cumulative_targets"], 9*search.FULL)
        changed = deepcopy(self.recs)
        changed[search.NO_AGENT[9]]["validation"][-1] = 0.
        rerun = search.cut(self.execute("grid_full", changed), 600)
        self.assertEqual(rerun[-1]["best"], sequential[-1]["best"])

    def test_fixed_slate_blocks_broken_receipts_and_negative_timings(self):
        for change in (dict(input_tokens=0), dict(choices=[99]), dict(output_tokens=2),
                       dict(elapsed_s=float("inf")), dict(steps=[])):
            with self.assertRaisesRegex(ValueError, "Invalid rank receipt"):
                self.execute("slate_qwen", model=lambda query: dict(response(query), **change))
        prior = self.execute("slate_early")
        prior["rounds"][0]["numeric_s"] = -1.
        with self.assertRaisesRegex(ValueError, "Invalid search charge"):
            self.execute("slate_early", replay=prior)
