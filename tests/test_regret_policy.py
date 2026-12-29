import copy
import unittest
from scripts import regret_queue as q, regret_policy as p
from tests.test_scale_policy import response


def selector(inputs):
    assert all(len(t["train"]) == len(t["validation"]) == 5 for t in inputs)
    return dict(rp_local=[0,1,2,3],reversal_split=[0,1,2,3])


class RegretPolicyTest(unittest.TestCase):
    def test_gates(self):
        for tier in ("rates","shift"):
            row = next(v for v in q.ITEMS.values() if v["tier"]==tier)
            bank = [dict(train=[5.5-.2*k for k in range(21)],
                         validation=[5.5-.16*k+i*.005 for k in range(21)],
                         seconds=[k+.01 for k in range(21)]) for i in range(12)]
            choices = {}
            for name in p.METHODS:
                args = name,row,row["configs"],bank,selector,response
                act = p.decide(*args)
                choices[name] = act
                self.assertEqual(p.decide(*args,act),act)
                self.assertEqual(act["choice"], act["seen"].index(100))
                with self.assertRaises(ValueError):
                    p.decide(*args,dict(act,targets=0))
            p.check_pairs(choices,row)
            self.assertEqual(choices["qwen_cost"]["calls"],choices["qwen"]["calls"])
            self.assertEqual(choices["qwen"]["input_tokens"],60)
            self.assertEqual(choices[p.PRIMARY]["input_tokens"],0)

    def test_visibility_and_direction(self):
        row = next(iter(q.ITEMS.values()))
        def peek(i,pct):
            return dict(train=[3.]*(pct//5+1),validation=[3.]*(pct//5+1))
        def costs(model,pair):
            self.assertTrue(all(len(x["validation"])==len(x["train"])==13 for x in pair))
            return {p.PRIMARY:[0.,.04]}
        picked,gates = p.action(p.PRIMARY,row,row["configs"],peek,selector,None,costs)
        self.assertEqual([v["keep"] for v in gates],[1,5,9])
        self.assertEqual(picked,1)

    def test_later_metrics_do_not_change_gate(self):
        row = next(iter(q.ITEMS.values()))
        bank = [dict(train=[3.]*21,validation=[3.]*21,seconds=list(range(1,22))) for _ in range(12)]
        poisoned = copy.deepcopy(bank)
        for i,rec in enumerate(poisoned):
            rec["validation"][13:] = [float(i+1)]*8
            rec["train"][13:] = [float(12-i)]*8
        def gates(data):
            return p.decide(p.PRIMARY,row,row["configs"],data,selector,None)["gates"]
        self.assertEqual(gates(bank),gates(poisoned))

    def test_matched_contexts(self):
        self.assertEqual(len(q.ITEMS),48)
        for c in q.ITEMS.values():
            self.assertNotEqual(c["seed"],c["deploy_seed"])
            self.assertEqual(len({x["batch"] for x in c["configs"]}),1)
            self.assertEqual(len({x["lr"] for x in c["configs"]}),12)
            for j in p.base.GROUPS:
                panel=c["configs"][j:j+4]
                self.assertEqual(sorted(panel,key=lambda x:x["lr"]),panel)
