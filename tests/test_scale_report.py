"""Independent checks of pairing, equal budgets, aborts, and data scope."""
from pathlib import Path
import tempfile
import unittest

from scripts import scale_report as report


def fixture():
    rows=[]
    for m in (report.scale, report.factor):
        for key,c in m.ITEMS.items():
            for name in m.policy.METHODS:
                i=0 if name=='blend50' else 1
                rows.append(dict(key=key, tier=c['tier'], dataset=c['dataset'], parameters=c['parameters'],
                                 train_bytes=c['train_bytes'], seed=c['seed'],deploy_seed=c['deploy_seed'],
                                 policy=name, choice=i, **c['configs'][i], targets=6*report.policy.FULL,
                                 updates=38400, input_tokens=10, output_tokens=1, tokens=11,calls=1,
                                 training_s=38., numeric_s=1.,model_s=1.,search_s=40.,test_s=.1,
                                 deploy_s=5.,total_s=45.,usd=45.*report.COST,validation=1.+i,test=2.+i,
                                 regret=float(i),hit=1-i,completed=6,started=6,over_search=0,over_deploy=0))
    return rows


class ScaleReport(unittest.TestCase):
    def test_contrast(self):
        r=report.paired({'a':1.,'b':2.},{'b':2.,'a':3.})
        self.assertEqual((r['delta'], r['wins'],r['ties']),(-1.,1,1))
        with self.assertRaises(ValueError):
            report.paired({'a':1.},{'b':1.})

    def test_reject_changed_budget(self):
        rows=fixture()
        report.validate(rows)
        for k in ('targets','train_bytes','total_s','test','over_deploy'):
            with self.subTest(k=k),self.assertRaises(ValueError):
                report.validate([{**rows[0],k:rows[0][k]+1},*rows[1:]])
        with self.assertRaises((ValueError,KeyError)):
            report.validate(rows[:-1])
        with self.assertRaises(ValueError):
            report.validate([*rows,rows[0]])

    def test_summary(self):
        rows=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'decisions.csv'
            path.write_text(report.ledger(rows))
            self.assertEqual(rows,report.parse(path))
        s=report.analyze(rows)
        self.assertEqual((s['search_fits'],s['deploy_fits'],s['contexts'],s['decisions']),(880,120,60,1208))
        self.assertEqual(len(report.compact(s).splitlines()),102)
        for name in ('bridge','large','stress'):
            self.assertEqual(s['matched'][name]['blend50']['count'],4)
        self.assertEqual(s['tiers']['rates']['all']['blend50']['contrasts']['qwen']['wins'],6)
        self.assertEqual(s['tiers']['factor']['all']['blend50']['contrasts']['qwen']['wins'],2)
