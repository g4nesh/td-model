import unittest
from pathlib import Path
from scripts.transfer_shortcuts import direct, shortcut_cost, read


class CostAblation(unittest.TestCase):
    def test_do_not_pay_for_dropped_prefixes(self):
        root=Path("reports/transfer-cost-2026-12-27")
        issued=read(root/"issued.json")
        choices=direct(issued,read(root/"gate.json"))
        ids=issued["visible"]
        panels=issued["panels"]
        prefix={i:dict(updates=20,gpu_s=20.) for i in ids}
        suffix={i:dict(updates=80,gpu_s=80.) for i in ids}
        call=dict(input_tokens=5,output_tokens=2,gpu_s=1.)
        costs=shortcut_cost(choices,panels,prefix,suffix,{p:call for p in panels},{p:[call,call] for p in panels})
        for p in panels:
            self.assertEqual(set(choices["all_cosine"][p]),set(choices["adaptive_schedule_3"][p]))
            self.assertEqual(costs["all_cosine"][p]["gpu_s"],301.)
            self.assertEqual(costs["adaptive_schedule_3"][p]["gpu_s"],361.)
            self.assertEqual(costs["design_qwen"][p]["updates"],200)
            self.assertEqual(costs["qwen_all"][p]["gpu_s"],203.)
            self.assertEqual(costs["default"][p]["input_tokens"],0)
