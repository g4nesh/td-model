import unittest

import numpy as np

from scripts.transition_diagnostics import decompose, first_hit


class DiagnosticsTests(unittest.TestCase):
    def test_grid_with_censoring(self):
        data = np.ones((4, 16)) * 3.3
        data[0, 0] = 3.
        data[1, 1] = 2.8
        data[2, -1] = 2.
        self.assertEqual(first_hit(data).tolist(), [200, 240, 800, 840])

    def test_components(self):
        err = np.array([[2.], [4.], [0.], [0.]])
        res = decompose(err, [[0, 1], [2, 3]])
        self.assertAlmostEqual(res["within_group_rmse"]**2, .5)
        self.assertAlmostEqual(res["group_mean_rmse"]**2, 4.5)
        self.assertAlmostEqual(res["total_rmse"]**2, 5.)
