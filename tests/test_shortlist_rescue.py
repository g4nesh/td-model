import unittest
from scripts import shortlist_rescue as rescue
from scripts import shortlist_probe as probe


class RescueTests(unittest.TestCase):
    def test_early_probe_and_no_future(self):
        a = dict(validation=[4.,3.,2.,2.,2.], train=[4.,3.,2.,2.,1.])
        b = dict(validation=[4.,3.,3.,2.,1.], train=[4.,3.,3.,2.,.5])
        self.assertEqual(probe.scores([a,a,b]),
                         dict(validation=1.,train=.5,small_gap=.5,late_gain=2.))
        with self.assertRaises(ValueError):
            probe.scores([a,b,dict(a,train=a["train"]+[0.])])

    def test_observes_only_two_trials(self):
        a = dict(validation=[4.]*10+[2., 2.5], train=[1.])
        b = dict(validation=[4.]*10+[2.5, 3.], train=[1.])
        self.assertEqual(rescue.scores([b,a], .1),
                         dict(rebound=.5, gap=1.5, validation=2.5, separation=.5, static=-.1))
        with self.assertRaises(ValueError):
            rescue.scores([a,b,b], .1)

    def test_equal_target_allocation_and_ties(self):
        data = {i: float(i>8) for i in range(12)}
        four = rescue.allocate(data,4)
        self.assertEqual(four, rescue.allocate(dict(reversed(list(data.items()))),4))
        self.assertTrue(set(range(9,12)) < set(four))
        one = rescue.allocate(data,1)
        self.assertEqual(one, four[:1])
        self.assertEqual(len(one)*(6-2), len(four)*(3-2))
