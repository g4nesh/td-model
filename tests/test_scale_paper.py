import unittest

from scripts import scale_paper as paper
from tests.test_scale_report import fixture


class PaperChecks(unittest.TestCase):
    def test_write_once(self):
        rows = paper.render(paper.report.analyze(fixture()))
        src = ''.join(f'% begin six-fit {table}\n% end six-fit {table}\n' for table in rows)
        text = paper.update(src, rows)
        self.assertEqual(text, paper.update(text, rows))
        self.assertEqual(28, text.count('% scale:'))
        self.assertIn(r'\textbf{Frozen hybrid} & 2.00000 & 2.00000 & 2.00000 & 2.00000', text)
        for bad in ('', src+src, src[::-1]):
            with self.assertRaises(ValueError):
                paper.update(bad, rows)
