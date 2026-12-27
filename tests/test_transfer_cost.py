import unittest
from tdmodel.transfer_cost import allocation, cost_for, dense_deploy, staged_choices
from scripts.transfer_results import compute
from scripts.transfer_gate import ARMS
from pathlib import Path
from tdmodel.horizon_metrics import read

PLAN=Path("reports/transfer-cost-2026-12-27/plan.json")


class Cost(unittest.TestCase):
    def test_wall_conservation(self):
        wave=dict(work=[["a"],["b"]],devices=2,seconds=10.)
        rows=allocation(wave,{"a":dict(elapsed_s=9),"b":dict(elapsed_s=6)})
        self.assertEqual(rows["a"]["gpu_s"],12)
        self.assertEqual(rows["b"]["gpu_s"],8)
        with self.assertRaises(ValueError):
            allocation(dict(wave,work=[["a"],["a","b"]]),rows)

    def test_halfway_control(self):
        ids=list("abcdef")
        x={i:dict(updates=20,gpu_s=20.) for i in ids}
        y={i:dict(updates=80,gpu_s=80.) for i in ids}
        c=cost_for(x,y,["a"],[],["a","b","c"])
        self.assertEqual(c["updates"],120+80+2*30)
        self.assertEqual(c["gpu_s"],260.)
        self.assertEqual(c["training_tokens"],260*512)
        with self.assertRaises(ValueError):
            cost_for(x,y,["d"],[],["a","b","c"])
        choices={"current_3":{"p":ids[:3]},"blend_half_3":{"p":ids[-3:]}}
        truth={i:[0]*10+[10-j] for j,i in enumerate(ids)}
        result=staged_choices({"p":ids},choices,truth)
        self.assertEqual(result["staged_current"]["p"],["c"])
        self.assertEqual(result["staged_hybrid"]["p"],["f"])

    def test_dense_chooses_by_primary(self):
        result=dense_deploy({"p":["a","b"]},{"both":{"p":["a","b"]}},
                            dict(a=1,b=2),dict(a=2,b=1))["both"]["macro"]
        self.assertEqual(result["regret_nats"],1)
        self.assertEqual(result["retained_winner"],1)
        self.assertEqual(result["selected_winner"],0)

    def test_complete_mock_grid(self):
        # Use only the sealed decisions with synthetic continuations. No target measurements.
        gate=read(PLAN.parent/"gate.json")
        issued=read(PLAN.parent/"issued.json")
        rows=read(PLAN)["rows"]
        for d in gate["proposals"].values():
            for v in d.values():
                rows[v["row"]["run_id"]]=v["row"]
        x={i:dict(updates=20,gpu_s=20.) for i in rows}
        y={i:dict(updates=80,gpu_s=80.,row=row,loss=issued["visible"].get(i,{}).get("loss",[2]*5)+
                  [1+int(i[1:])/100]*16) for i,row in rows.items()}
        d={i:dict(loss=1.) for i in rows}
        call=dict(input_tokens=3,output_tokens=4,gpu_s=1.)
        props={p:call for p in issued["panels"]}
        rank={a:{p:[call,call] for p in props} for a in ARMS}
        out=compute(issued,gate,x,y,d,props,rank)
        scores=out["comparison"]["primary"]
        self.assertNotIn("design_qwen",scores)
        self.assertEqual(scores["full"]["gpu_s"],2404)
        self.assertEqual(scores["uncertain2"]["gpu_s"],1124)
        self.assertEqual(scores["qwen_all"]["llm_tokens"],84)
        self.assertEqual(scores["qwen_short"]["gpu_s"],804+8)
        self.assertEqual(scores["default"]["gpu_s"],400)
        self.assertEqual(out["comparison"]["given_pool"]["qwen_short"]["llm_tokens"],56)
        self.assertEqual(out["comparison"]["proposal_only"]["uniform"]["llm_tokens"],0)
        self.assertEqual(out["comparison"]["proposal_only"]["bayes"]["gpu_s"],800)
