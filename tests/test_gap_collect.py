import unittest
from scripts.gap_collect import CORPORA,STAGES,allocation,design


class Matching(unittest.TestCase):
    def test_complete_balanced_and_paired(self):
        panels,rows=design(dict.fromkeys(CORPORA,3000000))
        self.assertEqual(len(panels),32)
        self.assertEqual(len(rows),128)
        self.assertEqual(len(set(r["seed"] for r in rows.values())),32)
        for ids in panels.values():
            self.assertEqual(len({rows[i]["seed"] for i in ids}),1)
            self.assertEqual(len({(rows[i]["lr"],rows[i]["schedule"]) for i in ids}),4)
        plan=dict(panels=panels,rows=rows)
        for flip in (False,True):
            choices=dict(primary=panels,llm={p:list(reversed(v)) if flip else v for p,v in panels.items()})
            union=[]
            for stage in STAGES:
                jobs=allocation(plan,stage,choices)
                self.assertEqual(len(set(sum(rows[i]["steps"] for i in batch) for batch in jobs)),1)
                for n,batch in enumerate(jobs):
                    self.assertTrue(all(int(i[3])==n//4 for i in batch))
                    if stage!="prefix":
                        union.extend(batch)
                if stage=="prefix":
                    self.assertEqual(sorted(sum(jobs,[])),sorted(rows))
            self.assertEqual(sorted(union),sorted(rows))
