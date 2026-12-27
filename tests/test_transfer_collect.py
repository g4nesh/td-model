import unittest
from scripts.transfer_collect import STAGES, groups
from scripts.transfer_qwen import PANELS, propose, recipe, SCHEDULES, DEFAULT


class Collection(unittest.TestCase):
    def test_partition_and_bad_screen(self):
        ids=[p+str(i) for p in PANELS for i in range(1,7)]
        screen={p:[p+"5",p+"1"] for p in PANELS}
        by_stage={s:groups(ids,s,screen) for s in STAGES}
        self.assertEqual(sorted(sum(by_stage["prefix"],[])),ids)
        self.assertEqual(sorted(x for s in STAGES[1:] for batch in by_stage[s] for x in batch),ids)
        self.assertEqual(sum(by_stage["live"],[]),sum(screen.values(),[]))
        for s in STAGES:
            self.assertEqual(len(by_stage[s]),8)
            for i,batch in enumerate(by_stage[s]):
                self.assertTrue(all(x[0]=="ABCD"[i//2] for x in batch))
        for invalid in (["A1","A1"],["A1","B1"],["A4"]):
            with self.assertRaises(ValueError):
                groups(ids,"live",dict(screen,A=invalid))

    def test_proposal_control(self):
        for p in PANELS:
            menu=propose(p)["menu"]
            self.assertEqual(len(menu),16)
            for key,value in menu.items():
                a,b=recipe(p,key)
                self.assertEqual(a,value)
                self.assertIn(b,list(menu.values()))
                self.assertEqual(len({a["lr"],b["lr"],DEFAULT}),3)
                self.assertIn(b["schedule"],SCHEDULES)
