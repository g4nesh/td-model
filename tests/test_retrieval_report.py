"""Synthetic search traces. No downloaded training bytes or model needed."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import agent_search as search, agent_train
from scripts import retrieval_policies as rules, retrieval_report as report, retrieval_text as text
from tdmodel.trajectory_collect import file_sha, write_json
from tests.test_agent_search import DATASET, IO, records, response


def traces(slow=False):
    recs = records()
    if slow:
        for r in recs:
            r["elapsed_s"] = 65.

    def selector(*args):
        return dict(rp_local=[1, 2, 3, 0], reversal_split=[0, 1, 2, 3])

    with patch.multiple(search, select=rules.select, POLICIES=rules.POLICIES, CAPS=(600,)):
        return {p: rules.run_policy(DATASET, p, recs, selector, response, IO) for p in rules.POLICIES}, recs


def rows(start=0, deployment=42., slow=False):
    results, recs = traces(slow)
    output = []
    for i, level, s in product(range(start, start+2), text.TRAIN_BYTES, (0, 1)):
        book = text.CORPORA[i]
        test = text.expected_manifest(book)["files"]["test.txt"]
        targets = (test["bytes"]-1)//64*64
        for p, trace in results.items():
            selected = search.cut(trace, 600)[-1]["best"]
            chosen = dict(deploy_s=deployment, deploy_validation=2., test=1.+i+selected/100.,
                          test_targets=targets, deploy_eval_targets=targets+8192+7*16384,
                          deploy_seed=100+2*i+s)
            decision = report._decision(trace, recs, chosen)
            output.append(dict(decision, dataset=f"{book}-{level}-{s}", policy=p, book=book,
                               train_bytes=level, search_seed=10+2*i+s, seed_index=s, test_sha256=test["sha256"]))
    return output


class ReportTests(TestCase):
    def test_policy_trajectory_and_unfunded_audit(self):
        data = rows(slow=True)
        for r in data:
            report._budget(r)
            self.assertEqual(len(r["trajectory"]), r["rounds"])
            self.assertLessEqual(r["search_s"], 600.)
            self.assertEqual(r["trajectory"][-1]["incumbent"], r["index"])
            self.assertAlmostEqual(r["usd"], r["total_s"]*4.39/7200)
        example = {r["policy"]: r for r in data}
        self.assertEqual(example["grid"]["completed"], 8)
        self.assertEqual(example["grid_full"]["completed"], 9)
        self.assertEqual(example["grid_full"]["unfunded_rounds"], 1)
        self.assertEqual(example["grid_full"]["calls"], 0)
        self.assertEqual(example["slate_qwen"]["calls"], example["slate_qwen"]["rounds"]*4)
        self.assertEqual(example["qwen"]["calls"], example["qwen"]["rounds"]*5)
        self.assertEqual(example["qwen"]["first_kept"], 1)
        self.assertEqual(example["blend50"]["first_kept"], 0)

    def test_book_pairs_and_overruns_preserve_measurements(self):
        data = rows(deployment=112.)
        with patch.object(report.stats, "DRAWS", 100):
            summary = report._aggregate(data, 2)
        self.assertEqual(summary["decisions"], 136)
        self.assertEqual(summary["over_reserve_count"], 136)
        ref = summary["primary"]["qwen"]
        self.assertFalse(ref["within_budget"])
        self.assertEqual(ref["wins"]+ref["ties"]+ref["losses"], 2)
        self.assertEqual(ref["equal_target_pairs"], 8)
        self.assertEqual(ref["delta_output_tokens"], -20)
        self.assertEqual(summary["panels"]["pooled"]["grid"]["average"]["overrun_s"], 2.)
        self.assertAlmostEqual(ref["delta"], sum(r["test"]*(1 if r["policy"] == "blend50" else -1)
            for r in data if r["policy"] in ("blend50", "qwen")) / 8.)

    def test_budget_and_pairing_reject_drift(self):
        data = rows()
        for key in ("deploy_eval_targets", "search_s", "calls", "output_tokens", "usd", "first_regret"):
            row = data[0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                report._budget(dict(row, **{key: row[key]+1}))
        for bad in (data[:-1], data + [data[0]], [dict(data[0], search_seed=999), *data[1:]],
                    [dict(data[0], test_sha256="different"), *data[1:]]):
            with self.assertRaises(ValueError):
                report._index(bad, 2)
        altered = deepcopy(data)
        altered[0]["trajectory"][0]["offers"].reverse()
        with self.assertRaisesRegex(ValueError, "Initial proposals"):
            report._index(altered, 2)

    def test_fit_hash_and_cost_audit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root/"search"/"final"
            directory.mkdir(parents=True)
            row, data = agent_train._fixture(16, 6400)
            cfg, _ = agent_train._prepare(row, data, "cuda")
            fake = directory/"fixture.pt"
            fake.write_bytes(b"test")
            item = dict(records()[0], row=row, config=cfg, gpu="0", binding="frozen", sources={},
                        created="2026-12-28T07:00:00+00:00", checkpoint_bytes=4,
                        checkpoint_sha256=file_sha(fake), train_eval_s=39.2, elapsed_s=41.)
            path = directory/"fixture.json"
            write_json(path, item)
            write_json(directory/"fixture.attempt.json", dict(item, status="started"))
            log = dict(elapsed_s=41., train_eval_s=39.2, targets=report.FULL, manifest="pinned",
                       checkpoint=file_sha(fake), final=file_sha(path))
            receipt = dict(records={"fixture": log}, sources={}, binding="frozen")
            args = (root, "search", 0, receipt, row, (data, dict(manifest_sha256="pinned")))
            report._verify_fit(*args)
            fake.write_bytes(b"lost")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                report._verify_fit(*args)

    def test_three_disjoint_roots_merge_and_tamper_check(self):
        with TemporaryDirectory() as path, patch.object(report.stats, "DRAWS", 100):
            roots = [Path(path)/str(n) for n in range(3)]
            for i, root in enumerate(roots):
                data = rows(2*i)
                physical = dict(search_count=192, search_targets=192*report.FULL, search_s=100.,
                    deployment_count=20, deployment_s=20., deployment_targets=20*report.FULL,
                    qwen_load_s=30., qwen_warmup_s=1., qwen_verification_s=1.,
                    first_search="2026-12-28T07:00:00+00:00", last_deployment="2026-12-28T08:00:00+00:00",
                    proposals={"count": 5}, rankings={"count": 10}, unique={"count": 15})
                result = dict(report._aggregate(data, 2), physical=physical, inputs={}, sources={},
                              deployment=dict(max_s=42., over_reserve={}), analysis_sha256=file_sha(report.__file__))
                result["design"].update(study=f"pair{i}", width=320, parameters=agent_train.parameters(320),
                                        steps=6400, backend="graph")
                report._publish(root, result, data)
            out = Path(path)/"merged"
            result = report.merge(roots, out)
            self.assertEqual(result["decisions"], 408)
            self.assertEqual(result["design"]["independent_sources"], 6)
            self.assertEqual(result["physical"]["search_count"], 576)
            self.assertAlmostEqual(result["physical"]["through_deployment_usd"], 4.39)
            with self.assertRaisesRegex(ValueError, "distinct"):
                report.merge([roots[0]]*3, out)
            with (roots[0]/"decisions.json").open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "Changed"):
                report.merge(roots, out)
