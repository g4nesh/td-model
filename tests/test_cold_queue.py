"""Test cohort separation, clocks and menu permutations without CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import cold_queue as study, cold_stats


class CampaignTest(unittest.TestCase):
    def test_boundaries(self):
        dev, holdout = study.cases(True), study.cases()
        self.assertEqual((len(dev),len(holdout)),(6,72))
        self.assertEqual(study.policy.NAMES, cold_stats.NAMES)
        self.assertEqual(len({c["seed"] for c in dev+holdout}),78)
        self.assertEqual(study.live.ROOT, study.ROOT)
        self.assertNotEqual(study.ROOT,study.retained.ROOT)
        self.assertEqual(study.live.WIDTH,384)
        self.assertEqual(study.retained.WIDTH,512)
        self.assertIs(study.live.q.books,study.books)
        self.assertIsNot(study.retained.q.books,study.books)
        prior = set(study.retained.q.books.CORPORA)
        self.assertTrue(prior.isdisjoint(study.books.CORPORA))
        self.assertEqual(sum(c["gpu"] for c in holdout),36)
        self.assertEqual(sum(c["gpu"] for c in dev),3)
        for c in dev+holdout:
            self.assertEqual(c["train_bytes"],60000)
            self.assertEqual(study.live.paths(c,"wide6")[0],study.ROOT/f"picks/{c['key']}/wide6.json")
            self.assertEqual(set(c["order"]),set(study.policy.NAMES))

    def test_paired_calibration(self):
        with TemporaryDirectory() as tmp, patch.object(study,"ROOT",Path(tmp)), \
                patch.object(study,"read_calibration",lambda c: study.read(study.calibration_file(c))):
            study.save(Path(tmp)/"freeze.json",{})
            for c in study.cases(True):
                rs={}
                for i,v in enumerate(c["configs"]):
                    if v["lr"] in study.policy.WIDE:
                        rs[str(i)]=dict(row=study.row(c,i), targets=10,eval_targets=5,validation=[3,1,2,3])
                study.save(study.calibration_file(c),dict(dataset=c["dataset"],receipts=rs,seconds=1.,ended=0.))
            lock, costs=study.selectors(write=True)
            self.assertEqual([v['targets'] for v in costs],[120]*3)
            self.assertEqual([v['eval_targets'] for v in costs],[60]*3)
            self.assertTrue(all(v['seconds']>2 for v in costs))
            self.assertTrue(all(x["pair"] == [dict(lr=.0002,cap=10),dict(lr=.00075,cap=10)]
                                for x in lock["results"]))
            study.calibration_file(study.cases(True)[0]).write_text("{}")
            with self.assertRaisesRegex(ValueError,"Calibration changed"):
                study.selectors()
