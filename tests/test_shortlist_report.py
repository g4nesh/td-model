"""Report accounting checks that require neither a GPU nor real test data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import shortlist_report as report


class ReportTest(unittest.TestCase):
    def test_sizes_are_separate(self):
        rows = [dict(key=str(i),tier=t,policy='plan3',train_bytes=60000,dataset='one',
                     test=1+i,total_s=150+i) for i,t in enumerate(('rates','novel','agent'))]
        stats = {r['tier']:r for r in report.summarize(rows)}
        self.assertEqual(stats['main']['works'],1)
        self.assertEqual(stats['main']['searches'],2)
        self.assertEqual(stats['main']['mean_test'],1.5)
        self.assertEqual(stats['agent']['mean_test'],3)

    def test_telemetry_has_two_devices(self):
        with tempfile.TemporaryDirectory() as d, patch.object(report.q,'ROOT',Path(d)):
            logs = Path(d)/'logs'
            logs.mkdir()
            (logs/'gpu-1.csv').write_text(''.join(
                f'2026/12/30 02:32:{sec:02d}.123, {gpu}, {75+gpu}, 2048, 112.53\n'
                for sec in (0,10,20) for gpu in (0,1)))
            data = report.usage()
            self.assertEqual(data['0']['elapsed_s'],20.)
            self.assertEqual(data['1']['util_mean'],76)
