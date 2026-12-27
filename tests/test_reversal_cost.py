import unittest
from scripts.reversal_cost import evaluate


class MatchedCost(unittest.TestCase):
    def test_direct_and_shared_inference(self):
        ids = list("abcd")
        plan = dict(rows={i:dict(steps=100) for i in ids}, panels={"p":ids})
        methods = ["exposure","reversal_metadata","reversal","llm","fusion75_gap_ratio"]
        gate = dict(rankings={m:{"p":ids} for m in methods},
                    usage={"p":dict(input_tokens=310,output_tokens=4,gpu_s=7.)})
        waves = dict(prefix=dict(seconds=10.),finish=dict(seconds=40.))
        truth = {i:dict(validation=[j]) for j,i in enumerate(ids)}
        for k in [1,2]:
            out = evaluate(plan,gate,truth,waves,k)
            self.assertEqual(out["exhaustive"]["training_targets"],400*512)
            self.assertEqual(out["direct_exposure"]["training_targets"],k*100*512)
            self.assertEqual(out["direct_exposure"],out["direct_metadata"])
            self.assertEqual(out["direct_uniform"]["regret"],out["uniform"]["regret"])
            self.assertEqual(out["llm"]["training_targets"],(k+1)*80*512)
            self.assertEqual(out["llm"]["gpu_s"],out["reversal"]["gpu_s"]+7)
            self.assertEqual(out["llm"],out["fusion75_gap_ratio"])
            self.assertEqual(out["reversal"]["input_tokens"],0)
            self.assertEqual(out["direct_exposure"]["regret"],0.)
            self.assertEqual(out["uniform"]["retained"],k/4)
            self.assertAlmostEqual(out["uniform"]["regret"],1.5 if k==1 else 2/3)
