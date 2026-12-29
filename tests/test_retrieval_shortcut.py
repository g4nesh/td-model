
from unittest import TestCase
from scripts import retrieval_shortcut as rule


class RateControlTests(TestCase):
    def test_menu(self):
        self.assertEqual(rule.rates(60000),[0,8,4,10,2,6,1,7,3,9])
        self.assertEqual(rule.rates(180000),[8,14,10,18,6,12,7,13,9,15])

    def test_no_partial_outcome(self):
        row=dict(dataset="d",test=1.7,matched_fixed_blend=True,matched_adaptive_blend=False,fit_seconds=60,
                 deploy_s=7,reference_tests={"qwen":1.9})
        full=rule.aggregate([row])
        self.assertEqual(full["test"],1.7)
        self.assertAlmostEqual(full["fit_plus_deploy_usd"],67*4.39/7200)
        missing=rule.aggregate([row,dict(row,dataset="e",test=None,deploy_s=None)])
        self.assertEqual(missing["missing"],["e"])
        self.assertIsNone(missing["test"])
        self.assertIsNone(missing["fit_plus_deploy_usd"])
