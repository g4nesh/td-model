import unittest

from scripts import scale_paper as paper
from tests.test_scale_report import fixture


class PaperChecks(unittest.TestCase):
    def test_sensitivity_removes_largest_gain_as_a_pair(self):
        rows = [dict(tier='small', policy=policy, key=k, test=loss)
                for policy, values in [('a', [1., 3., 2.]), ('b', [4., 2., 2.])]
                for k, loss in enumerate(values)]
        self.assertEqual(paper.sensitivity(rows, 'small', 'a', 'b'), (0, -2/3, .5))
        with self.assertRaises(ValueError):
            paper.sensitivity(rows[:-1], 'small', 'a', 'b')

    def test_write_once(self):
        rows = paper.render(paper.report.analyze(fixture()))
        src = ''.join(f'% begin six-fit {table}\n% end six-fit {table}\n' for table in rows)
        text = paper.update(src, rows)
        self.assertEqual(text, paper.update(text, rows))
        self.assertEqual(6, len(rows["paired"].splitlines()))
        self.assertEqual(28, text.count('% scale:'))
        self.assertIn(r'\textbf{Frozen hybrid} & 2.00000 & 2.00000 & 2.00000 & 2.00000', text)
        for bad in ('', src+src, src[::-1]):
            with self.assertRaises(ValueError):
                paper.update(bad, rows)
