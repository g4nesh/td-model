import unittest
from scripts import overnight_dev as dev, cold_policy as p


class PairTest(unittest.TestCase):
    def test_calibration_and_budget(self):
        c = dev.context(dev.books.CONFIRMATION[0],'swiglu','optimizer',0)
        c['train_bytes']=60000
        ids={v['lr']:i for i,v in enumerate(c['configs'])}
        def curve(i,j):
            r = c['configs'][i]['lr']
            peak = (4+j) if r == .0002 else 3
            return [10.]+[1+abs(n-peak)+int(r not in (.0002,.0031)) for n in range(1,21)]
        def receipt(j,r):
            i = ids[r]
            return dict(row=dict(lr=r,dataset=str(j)),validation=curve(i,j))
        bank = [dict(dataset=str(j),receipts={str(ids[r]):receipt(j,r) for r in p.WIDE}) for j in range(2)]
        model = dict(pair=p.fit(bank))
        self.assertEqual(model['pair'],[dict(lr=.0002,cap=30),dict(lr=.0031,cap=20)])
        for method,count in [('paired',2),('single',1),('wide6',6),('race6',6),('extremes',2)]:
            seen = {}
            def peek(i,pct):
                self.assertTrue(seen.get(i,0)<pct<=100)
                seen[i]=pct
                return dict(validation=curve(i,0)[:1+pct//5])
            ix,pct = p.decide(method,c,peek,model)
            self.assertEqual(len(seen),count)
            self.assertEqual((curve(ix,0)[pct//5],ix,pct),min((curve(i,0)[n],i,n*5)
                for i,t in seen.items() for n in range(1,t//5+1)))
            if method=="paired":
                self.assertEqual(sum(seen.values()),50)
        with self.assertRaises(ValueError):
            p.fit([bank[0],bank[0]])
