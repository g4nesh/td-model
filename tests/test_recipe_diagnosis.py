import unittest

from scripts.recipe_diagnosis import concordance


class Diagnosis(unittest.TestCase):
    def test_ties(self):
        pairs = [(0,1),(1,2),(2,3),(3,4)]
        self.assertEqual(concordance([1,2,2,1,0], [1,2,3,4,4], pairs), .5)
        self.assertIsNone(concordance([1,2], [1,1], [(0,1)]))
        self.assertEqual(concordance([1,2], [2,1], [(0,1)]), 0)
        self.assertEqual(concordance([1,2], [1,2], [(0,1)]), 1)
