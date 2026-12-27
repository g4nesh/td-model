from pathlib import Path
import unittest

from scripts.gap_gate import (combine,standardized,rank_all,prompt,read,gf,local_variants,PLAN,file_sha)
from scripts.gap_qwen import ORDERS


def example():
    ids=list("abcd")
    x=dict(steps=4800,lr=.000733,schedule="flat",parameters=346880,train_bytes=2671836,
           train=[5.9,2.5,2.,1.8,1.6],validation=[5.8,2.6,2.1,1.9,1.8])
    context={"p":dict(architecture="net",dataset="book",parameters=346880,train_bytes=2671836,steps=4800)}
    forecasts={name:{i:dict(validation=1.+.1*j) for j,i in enumerate(ids)} for name in ("gap_ensemble","gap_masked")}
    return dict(panels={"p":ids},inputs={i:x.copy() for i in ids},forecasts=forecasts,context=context)


class LockedDecision(unittest.TestCase):
    def test_fixed_historical_model(self):
        base=Path("reports/gap-match-2026-12-27")
        self.assertEqual(PLAN,file_sha(base/"plan.json"))
        model=read(base/"fitted.json")["model"]
        self.assertEqual(model["training"]["source_sha256"],gf.fit()["training"]["source_sha256"])
        x=example()["inputs"]["a"]
        self.assertIn("gap_ensemble",gf.predict(model,x))
        self.assertEqual(len(local_variants(x)),5)

    def test_counterbalance_and_prompt_availability(self):
        d=example()
        self.assertEqual(set(sum((list(zip(o,o[1:])) for o in ORDERS),[])),
                         {(i,j) for i in range(4) for j in range(4) if i!=j})
        for pos in zip(*ORDERS):
            self.assertEqual(set(pos),set(range(4)))
        raw=prompt(d,"p","raw",0)
        informed=prompt(d,"p","advice",0)
        self.assertEqual(raw["ids"],informed["ids"])
        self.assertEqual(raw["prompt"].count("0.00000"),4)
        self.assertNotIn('"validation":',prompt(d,"p","design",0)["prompt"])
        self.assertNotIn("external_estimate",prompt(d,"p","design",0)["prompt"])
        d["forecasts"]["gap_ensemble"]["a"]["validation"]=2.71
        self.assertEqual(raw,prompt(d,"p","raw",0))
        self.assertNotEqual(informed,prompt(d,"p","advice",0))
        cold=prompt(d,"p","design",1)
        d["inputs"]["a"]["train"]=[.5]*5
        self.assertEqual(cold,prompt(d,"p","design",1))

    def test_fusion_direction_and_ordering(self):
        d=example()
        p=dict(a=.1,b=.1,c=.1,d=.7)
        self.assertEqual(standardized(dict(a=1,b=1)),dict(a=0.,b=0.))
        low=dict(a=.9,b=1.,c=2.,d=3.)
        self.assertEqual(max(combine(p,low,1),key=combine(p,low,1).get),"a")
        scores=dict(raw=p,advice=p,design=p,estimate=low)
        r=rank_all(d,scores)
        self.assertEqual(r["llm"]["p"][0],"d")
        self.assertEqual(r["llm_endpoint"]["p"][0],"a")
        self.assertEqual(r["primary"],r["fusion50_gap_masked"])
        self.assertTrue(all(set(v["p"])==set("abcd") for v in r.values()))
        self.assertEqual(len(r),15)
        with self.assertRaises(ValueError):
            combine(p,{"a":.5},.5)
