import unittest
from pathlib import Path
from scripts.transfer_gate import decide, shortlist, prospective, ranking, ARMS, ORDERS, read

PLAN=Path("reports/transfer-cost-2026-12-27/plan.json")


def synthetic():
    plan=read(PLAN)
    panels={p:[rid for rid in plan["rows"] if rid[0]==p] for p in "ABCD"}
    visible={rid:dict(lr=r["lr"],schedule=r["schedule"],steps=r["steps"],loss=[2.]*5)
             for rid,r in plan["rows"].items()}
    predictions={m:{rid:[1.+int(rid[1:])*.01]*16 for rid in visible} for m in ("blend_half","current")}
    radii={rid:(.1 if rid.endswith("4") else .02) for rid in visible}
    return plan,dict(panels=panels,visible=visible,predictions=predictions,radii=radii,
                     screen={p:[p+"1",p+"4"] for p in panels})


class Gate(unittest.TestCase):
    def test_crossed_controls(self):
        plan,issued=synthetic()
        llm={arm:{i:[1.6,1.2] for i in issued["visible"]} for arm in ARMS}
        c=decide(plan,issued,llm)
        self.assertEqual(c["uncertain2"],issued["screen"])
        self.assertEqual(c["blend_half_2"]["A"],["A1","A2"])
        self.assertEqual(c["current_cosine_2"]["A"],["A2","A4"])
        for p in issued["panels"]:
            for name,source in (("design_qwen","chosen"),("design_draw","control")):
                self.assertEqual(c[name][p][1],p+"2")
                row=issued["visible"][c[name][p][0]]
                self.assertEqual({k:row[k] for k in ("lr","schedule")},plan["proposals"][p][source])
            for order in ORDERS:
                for arm in ARMS:
                    q=ranking(issued,p,arm,order)
                    self.assertEqual(set(q["ids"]),set(issued["screen" if "short" in arm else "panels"][p]))
                    self.assertEqual("estimate" in q["prompt"],"aided" in arm)
                    self.assertNotIn("A1",q["prompt"])
                    self.assertNotIn("seed=",q["prompt"])

    def test_radius_and_ties(self):
        self.assertEqual(shortlist(["b","c","a"],dict(a=2,b=2,c=3),dict(a=.1,b=.2,c=.1)),
                         (["a","b"],["a","b"]))
        self.assertEqual(shortlist(["a","b","c"],dict(a=1,b=2,c=3),dict(a=.1,b=.2,c=2.4)),
                         (["a","c"],["a","c"]))

    def test_added_proposal_roles(self):
        d=prospective(read(PLAN))
        ids=[v["row"]["run_id"] for p in d.values() for v in p.values() if not v["reuse"]]
        self.assertEqual(len(ids),7)
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(d["A"]["uniform"]["row"]["run_id"],"A4")
        for v in d.values():
            g=v["bayes"]["proposal"]
            self.assertEqual(g["choice"],max(g["menu"],key=lambda r:r["ei"])["option"])
