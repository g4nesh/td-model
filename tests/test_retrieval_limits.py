import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts import retrieval_limits as limits, retrieval_shortcut as shortcut


class TestLimits(unittest.TestCase):
    def setUp(self):
        self.records = [dict(row=dict(seed=900000, lr=rate, train_bytes=60000),
                             elapsed_s=8., validation=[2.-.01*i])
                        for i,rate in enumerate(limits.bank.RATES)]

    def test_charge_for_rates_tried_only(self):
        for b in (60000,180000):
            self.assertEqual(limits.static_rates(b),shortcut.rates(b))
        for k in limits.CAPS:
            row=limits.decision(None,self.records,k)
            self.assertEqual(row["index"],max(shortcut.rates(60000)[:k]))
            self.assertEqual(row["search_s"],min(k,10)*8)
            self.assertEqual(row["targets"],min(k,10)*limits.report.FULL)
            self.assertEqual(row["input_tokens"]+row["output_tokens"],0)

    def test_whole_turns(self):
        full=limits.report.FULL
        rounds=[]
        for i in range(5):
            turns=[dict(index=i*4+j,seen=100 if j<2 else 20) for j in range(4)]
            rounds.append(dict(cumulative_targets=(i+1)*full*12//5,cumulative_s=(i+1)*22.,
                              targets=full*12//5,worker_s=19.,extra_io_s=.5,lm_s=2.,numeric_s=.5,
                              observed=turns,input_tokens=800,output_tokens=11,best=4*i+1))
        trace=dict(policy="qwen",rounds=rounds)
        for k,n in zip(limits.CAPS,(1,2,3,5)):
            row=limits.decision(trace,self.records,k)
            self.assertEqual(row["index"],4*n-3)
            self.assertEqual(row["search_s"],n*22.)
            self.assertEqual(row["input_tokens"],n*800)
            self.assertEqual(row["output_tokens"],n*11)
        rounds[0]["best"]=3
        with self.assertRaisesRegex(ValueError,"incumbent"):
            limits.decision(trace,self.records,3)
        rounds[0]["best"]=1
        rounds[0]["cumulative_s"]=601.
        with self.assertRaisesRegex(ValueError,"funded"):
            limits.decision(trace,self.records,3)

    def test_assignments_are_paired(self):
        used=set()
        for name in limits.NAMES:
            with limits.study.binding(name):
                parents={d:limits.bank.row(d,0,True)["seed"] for d in limits.bank.CORPORA}
                selected={d:{"a":0,"b":0,"c":2} for d in parents}
                with limits.independent():
                    for g in (0,1):
                        jobs=limits.bank._assignment(g,selected)
                        self.assertEqual(len(jobs),8)
                        for job in jobs:
                            d=job["dataset"]
                            self.assertTrue(d.endswith(f"s{g}"))
                            self.assertEqual(job["seed"],parents[d]+1000)
                            self.assertEqual(job["seed"],limits.bank.row(d,0)["seed"]+2000)
                            used.add(job["seed"])
                self.assertEqual(parents,{d:limits.bank.row(d,0,True)["seed"] for d in parents})
        self.assertEqual(used,set(range(902000,902012)))

    def test_lock_against_drift(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"limits"
            out.mkdir()
            for name in ("freeze.json","choices.json","search/complete0.json","search/complete1.json"):
                path=root/name
                path.parent.mkdir(exist_ok=True)
                path.write_text("{}")
                if name!="choices.json":
                    limits.link(path,out/name)
            limits.write_json(out/"choices.json",dict(
                source=limits.file_sha(limits.SOURCE),parent=limits.file_sha(root/"choices.json"),
                freeze=limits.file_sha(root/"freeze.json")))
            limits.check_plan(root)
            (root/"choices.json").write_text("[]")
            with self.assertRaisesRegex(ValueError,"Unbound"):
                limits.check_plan(root)
