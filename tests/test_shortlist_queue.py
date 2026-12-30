"""Check prospective allocations with synthetic receipts and no test exposure."""
import unittest

from scripts import shortlist_queue as s


class TestPilot(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(len(s.ITEMS),72)
        self.assertEqual(len(set(c['dataset'] for c in s.ITEMS.values())),12)
        for c in s.ITEMS.values():
            self.assertEqual(len(set(c['deploy_seeds']+[c['seed']])),4)
            self.assertEqual(len(s.live_names(c)),5)
            self.assertTrue(set(s.live_names(c))<=set(s.policy.names(c)))

    def test_dynamic_access_and_replay(self):
        c = next(iter(s.ITEMS.values()))
        for name in s.policy.names(c):
            def peek(i,pct):
                return dict(train=[2.]*(pct//5+1),validation=[2.1+i*.01]*(pct//5+1),
                            seconds=list(range(pct//5+1)))
            a = s.numeric(name,c,None,peek)
            self.assertEqual(a['targets'],a['updates']*512)
            self.assertEqual(a['targets'],round(s.FULL*s.policy.BUDGETS[name]))
            self.assertEqual(s.numeric(name,c,None,peek,replay=a),a)

    def test_preflight_only_reads_purchased_prefix(self):
        r = {'validation':[3.]*5+[None]*16,'train':[4.]*5+[None]*16}
        self.assertEqual(s.trace(r,20),dict(train=[4.]*5,validation=[3.]*5))
