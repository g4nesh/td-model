import unittest
from scripts.transfer_gap import train_starts, compare


class Gap(unittest.TestCase):
    def test_no_overlapping_targets(self):
        for n in (601991,892315):
            starts=train_starts(n)
            self.assertEqual(starts[0],0)
            self.assertEqual(starts[-1]+65,n)
            self.assertGreaterEqual(min(y-x for x,y in zip(starts,starts[1:])),64)
        with self.assertRaises(ValueError):
            train_starts(1024*64)

    def test_gap_identity(self):
        a=dict(train=1.5,validation=1.75,gap=.25,primary=2.)
        b=dict(train=.5,validation=1.5,gap=1.,primary=1.5)
        result=compare(a,b)
        self.assertEqual(result["training_gain"]-result["validation_gain"],result["gap_increase"])
        self.assertEqual(result["primary_gain"],.5)
