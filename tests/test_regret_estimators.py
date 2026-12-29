"""Only synthetic losses are needed to exercise the frozen predictor interface."""
import json
import math
import unittest
from unittest.mock import patch

from scripts import regret_estimators as r


def fixture():
    for b, size in enumerate((60000, 180000, 60000, 180000)):
        group = []
        for j in range(4):
            speed = .05 + j * .02
            row = dict(train_bytes=size, width=320, batch=8, steps=6400, optimizer='adamw',
                       lr=.00025*(j+1), wd=.075,
                       validation=[4+b*.01-speed*i for i in range(13)],
                       train=[4+b*.01-speed*1.1*i for i in range(13)])
            # The lower rate always wins at the endpoint, despite trailing at 60%.
            group.append((row, 2+j*.25))
        yield str(b), group


class EliminationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(json.dumps(r._fit(list(fixture())), allow_nan=False))
        cls.pair = [a for a,_ in next(fixture())[1][:2]]

    def test_cost_orientation_and_permutation(self):
        self.assertEqual(r._drop(.25).tolist(), [.25, 0])
        self.assertEqual(r._drop(-.4).tolist(), [0, .4])
        scores = r.predict(self.model, self.pair)
        self.assertEqual(tuple(scores), r.METHODS)
        self.assertEqual(r.PRIMARY, 'cost_ensemble')
        self.assertGreater(scores[r.PRIMARY][0], scores[r.PRIMARY][1])
        flipped = r.predict(self.model, self.pair[::-1])
        for name, pair in scores.items():
            self.assertEqual(pair, flipped[name][::-1])
            self.assertTrue(all(math.isfinite(x) and x >= 0 for x in pair))

    def test_live_state_only_and_intermediate_reuse(self):
        unseen = [dict(a, train_bytes=105000) for a in self.pair]
        noisy = [dict(a, final=1e6, test=1e5, run_id='unknown') for a in unseen]
        self.assertEqual(r.predict(self.model, noisy), r.predict(self.model, unseen))
        old = r.predict(self.model, unseen)
        new = r.predict(self.model, [dict(unseen[0], validation=[2]*13), unseen[1]])
        self.assertEqual(old['cost_plan'], new['cost_plan'])
        self.assertNotEqual(old['cost_kernel'], new['cost_kernel'])

    def test_future_missing_mismatched_and_nonfinite_rejected(self):
        for change in (dict(validation=[1]*14), dict(train=[1]*12),
                       dict(train=[2]*12+[math.nan]), dict(optimizer='adam'),
                       dict(batch=16), dict(lr=self.pair[1]['lr']), dict(wd=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                r.predict(self.model, [dict(self.pair[0], **change), self.pair[1]])

    def test_work_out_of_fold(self):
        with patch.object(r, '_groups', fixture), patch.object(r, '_fit', wraps=r._fit) as fitted:
            summary = r.development()
        self.assertEqual(fitted.call_count, 4)
        for book, call in zip(summary['by_work'], fitted.call_args_list, strict=True):
            self.assertNotIn(book, {b for b,_ in call.args[0]})
            self.assertEqual(summary['by_work'][book]['current']['pairs'], 6)
        self.assertGreater(summary['work_average']['current']['mean_regret'], 0)
