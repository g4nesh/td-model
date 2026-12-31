import unittest
from scripts.firstjob_replay import early_choice, analyze
from scripts.firstjob_history import compare


def panel():
    r, extra = {}, {}
    for i in range(6):
        r[str(i)] = dict(row={"lr":.001*(i+1)}, validation=[6,1+i,2+i,3+i], targets=3*163840)
        extra[f"{i}-10-2"] = .95+abs(i-2)
        extra[f"{i}-15-2"] = .90+abs(i-2)
        extra[f"{i}-15-3"] = .80+abs(i-3)
    return dict(receipts=r, extra=extra, best=[.80,3,15,3])


class AlternativeStarts(unittest.TestCase):
    def test_only_paid_prefix_and_resume(self):
        p = panel()
        self.assertEqual(early_choice(p,10,True),(2,10*163840))
        self.assertEqual(early_choice(p,100,True),(3,15*163840))
        self.assertEqual(early_choice(p,100,False),(0,15*163840))
        del p["extra"]["3-15-3"]
        self.assertEqual(early_choice(p,10,True),(2,10*163840))
        with self.assertRaises(KeyError):
            early_choice(p,15,True)

    def test_early_agreement(self):
        p = panel()
        result = compare([p,p])
        self.assertEqual(result["10"], {"choices":{2:2}, "correct":0})
        self.assertEqual(result["100"]["correct"],2)
        p["best"][1] = 2
        with self.assertRaises(ValueError):
            compare([p])

    def test_exhaustive_first_work(self):
        s = analyze([panel(),panel()],[6*163840]*2)
        self.assertEqual(s["diagnostics"][-1]["first"]["targets"],21*163840)
        self.assertEqual(s["diagnostics"][-1]["exact_panels"],2)
        self.assertEqual(s["diagnostics"][-1]["exact_and_half"],0)
        self.assertEqual(s["diagnostics"][0]["exact_panels"],0)
        self.assertGreater(s["diagnostics"][0]["mean_validation_excess"],0)
