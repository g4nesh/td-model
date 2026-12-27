import unittest

from tdmodel.gap_cost import analyze, channel


def fixture():
    ids=list("abcd")
    rows={i: dict(schedule="cosine" if j%2 else "flat",lr=1+j//2) for j,i in enumerate(ids)}
    usage={arm:dict(input_tokens=t,output_tokens=4,gpu_s=2.) for arm,t in (
        ("raw",40),("advice",40),("design",20),("estimate",50))}
    gate=dict(usage={"P":usage},rankings={m:{"P":order} for m,order in (
        ("llm",ids),("primary",ids[::-1]),("llm_design",ids),("gap",ids),("average_gap",ids))})
    pre={i:dict(updates=10,targets=5120,gpu_s=1) for i in ids}
    post={i:dict(updates=40,targets=20480,gpu_s=j+1) for j,i in enumerate(ids)}
    return [{"P":ids},rows,gate,pre,post,dict(zip(ids,[4.,3.,2.,1.]))]


class Accounting(unittest.TestCase):
    def test_match(self):
        costs=analyze(*fixture(),1)["methods"]
        self.assertEqual(costs["llm"]["updates"],80)
        self.assertEqual(costs["primary"]["eval_targets"],36*2*8192)
        self.assertEqual(costs["llm"]["allocated_gpu_s"],7)
        self.assertEqual(costs["primary"]["allocated_gpu_s"],10)
        self.assertEqual(costs["primary"]["matched_gpu_s"],8.5)
        self.assertAlmostEqual(costs["primary"]["score"],.3*8.5/14+.1)
        self.assertEqual(costs["primary"]["score"]+1.2,costs["llm"]["score"])
        self.assertEqual(costs["uniform"]["normalized"],1)
        self.assertEqual(costs["direct_design"]["updates"],50)
        self.assertEqual(costs["direct_fast_cosine"]["regret"],0)
        self.assertEqual(costs["gap"]["input_tokens"],0)
        self.assertEqual(costs["average_gap"]["input_tokens"],50)
        self.assertEqual(channel("fusion75_gap_masked"),"raw")
        self.assertEqual(channel("llm_advice"),"advice")

    def test_pairs(self):
        costs=analyze(*fixture(),2)["methods"]
        self.assertEqual(costs["llm"]["updates"],120)
        self.assertEqual(costs["primary"]["eval_targets"],52*2*8192)
        self.assertAlmostEqual(costs["uniform"]["regret"],4/6)
        self.assertEqual(costs["direct_uniform"]["retained"],.5)
        self.assertEqual(costs["direct_design"]["updates"],100)
        self.assertAlmostEqual(costs["exhaustive"]["score"],.3)

    def test_tie_and_failure(self):
        args=fixture()
        args[-1]=dict.fromkeys("abcd",3.)
        self.assertEqual(analyze(*args,1)["methods"]["uniform"]["normalized"],0.)
        args[4]["b"]["targets"]=0
        with self.assertRaises(ValueError):
            analyze(*args,1)
