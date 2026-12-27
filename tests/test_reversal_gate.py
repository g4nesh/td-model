"""Blinded ranking and leakage regression tests on artificial prefix curves."""
from copy import deepcopy
import unittest

from scripts import reversal_gate as rg
from scripts.gap_gate import rank_all


class TestGate(unittest.TestCase):
    def setUp(self):
        self.p = "R000"
        ids = list("abcd")
        self.inputs = {r:dict(lr=lr, train=[5.,3.,2.3,2.1,1.99], validation=[5.,3.,2.4,2.25,2.1],
                              parameters=429312, steps=2560, train_bytes=262144, schedule="cosine")
                       for r,lr in zip(ids,rg.rc.RATES)}
        self.issued = dict(panels={self.p:ids}, context={self.p:dict(dataset="X",architecture="Y",
                           parameters=429312, steps=2560, train_bytes=262144)}, inputs=self.inputs)
        self.records = [dict(query=rg.q.prompt(self.issued, self.p,"raw",j), code=rg.file_sha(rg.q.__file__),
                             revision=rg.q.REV, model=rg.q.MODEL, input_tokens=2, output_tokens=1,
                             gpu_s=.01, response="A", option_p=[.7,.2,.1,0.]) for j in range(4)]

    def test_permutation_and_duplicate_order(self):
        self.assertTrue(all(abs(x-.25)<1e-9 for x in rg.decode(self.issued,self.p,self.records).values()))
        with self.assertRaises(ValueError):
            rg.decode(self.issued,self.p,self.records[:3]+[self.records[0]])

    def test_raw_prompt_does_not_reveal_external_predictions(self):
        shifted = deepcopy(self.issued)
        shifted["predictions"] = shifted["forecasts"] = {"secret":123}
        self.assertEqual(rg.q.prompt(shifted,self.p,"raw",0),self.records[0]["query"])
        shifted["inputs"]["a"]["validation"].append(1.5)
        with self.assertRaises(ValueError):
            rg.gf.predict(rg.fit()["gap"],shifted["inputs"]["a"])

    def test_legacy_and_fixed_rule(self):
        f = rg.fit()
        forecasts = {i:rg.gf.predict(f["gap"],x)["gap_ratio"] for i,x in self.inputs.items()}
        self.issued.update(forecasts={"gap_ratio":forecasts},
                           gaps={i:dict(gap_ratio=g["validation"],gap_ridge_no_speed=2.) for i,g in forecasts.items()},
                           predictions={i:rg.reversal.predict(f["model"],x) for i,x in self.inputs.items()})
        votes = dict(a=.25,b=.35,c=.15,d=.25)
        policies = rg.rank(self.issued,votes)
        prior = rank_all(self.issued,{k:votes for k in ("raw","estimate","design","advice")})
        for method in ("llm","gap_ratio","fusion75_gap_ratio"):
            self.assertEqual(prior[method],policies[method])
        self.assertEqual(policies["exposure"][self.p],list("cdba"))
        for x in self.inputs.values():
            x["train_bytes"] = 65536
        self.assertEqual(rg.rank(self.issued,votes)["exposure"][self.p],list("abcd"))
        self.assertEqual(len(policies),19)
