import unittest
from scripts import recipe_stability as st


class Stability(unittest.TestCase):
    def test_seeds_only(self):
        jobs = [dict(id="first",option="F01",seed=123,test=True,lr=.000321)]
        self.assertEqual(st.repeat(jobs),[dict(id="first-R",option="F01R",seed=100123,test=True,lr=.000321)])
        with self.assertRaises(ValueError):
            st.repeat(jobs+jobs)
        with self.assertRaises(ValueError):
            st.repeat([dict(jobs[0],test=False)])

    def test_average_before_counting(self):
        rows = [dict(book=b, loss=2+d, second=2+d, qwen=2, difference=d, changed=1,
                     first_delta=d-.05, second_delta=d+.05) for b,d in [(1,-.2),(1,.1),(2,.05),(2,.05)]]
        a = st.summarize(rows)
        self.assertEqual((a["books"], a["wins"],a["losses"]), (2,1,1))
        self.assertAlmostEqual(a["delta"],0.)
        self.assertAlmostEqual(a["repeat_delta"],.05)
        self.assertEqual(a["ci95"],[-.05,.05])
