import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import firstjob_queue as q, matched_queue as previous


class FirstJob(unittest.TestCase):
    def test_design_and_fit_counts(self):
        self.assertIsNot(q.base, previous)
        self.assertEqual(previous.plan("prior1",None), {4:100})
        main, stress = q.cases(), q.cases("stress")
        self.assertEqual(len({c["seed"] for c in main+stress}),36)
        self.assertEqual(len({c["dataset"] for c in main+stress}),24)
        self.assertNotEqual(main[0]["dataset"],stress[0]["dataset"])
        for jobs, n, size in [(main,24,180000),(stress,12,60000)]:
            self.assertEqual(len(jobs), n)
            self.assertEqual(len({c["dataset"] for c in jobs}),n)
            self.assertEqual(sum(c["gpu"] for c in jobs), n//2)
            self.assertEqual(jobs[0]["order"][0],"pilot")
            self.assertEqual(jobs[1]["order"][-1],"pilot")
            self.assertTrue(all(c["train_bytes"]==size and set(c["order"])==set(q.ARMS) for c in jobs))
            self.assertEqual(sum(len(q.plan(name,None if j==0 else 0)) for j,c in enumerate(jobs)
                                 for name in c["order"]),10*n+5)

    def test_arms(self):
        for choice in range(6):
            self.assertEqual(q.plan("pilot",choice),{choice:100})
            self.assertEqual(q.plan("fixed2",choice),{0:100,5:100})
            self.assertEqual(q.plan("default",choice),{2:100})
            self.assertEqual(q.plan("wide6",choice),q.plan("pilot"))
        for bad in [-1,6,False,1.0]:
            with self.assertRaises(ValueError):
                q.plan("pilot",bad)
        with self.assertRaises(ValueError):
            q.plan("other")

    def test_route_precedes_scoring_and_rejects_drift(self):
        first,second = q.cases()[:2]
        with tempfile.TemporaryDirectory() as tmp, patch.object(q,"ROOT",Path(tmp)), \
                patch.object(q.base,"ROOT",Path(tmp)):
            q.save(q.ROOT/"freeze.json",{})
            observed = []

            def play(c,name,policy):
                observed.append(policy)
                pick,score = q.base.paths(c,name)
                q.base.save(pick,dict(name=name,best=[1,0,75,3],receipts=dict.fromkeys("012345")))
                self.assertEqual(q.route(c)["choice"],0)
                q.base.save(score,{"test":2})

            with patch.object(q.base,"run_one",play):
                q.measure(first,"pilot")
                q.measure(second,"pilot")
                with self.assertRaises(ValueError):
                    q.measure(first,"pilot")
            self.assertEqual(observed,[None,0])
            self.assertFalse(q.route_path(q.cases("stress")[0]).exists())
            p = q.base.paths(first,"pilot")[0]
            p.write_bytes(p.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                q.route(second)
            with self.assertRaises(ValueError):
                q.lock_route(second,p)
