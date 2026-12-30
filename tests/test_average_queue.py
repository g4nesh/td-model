from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from scripts import average_queue as q


class AverageStudy(unittest.TestCase):
    def test_pairing(self):
        cases = q.cases()
        self.assertEqual(len({c["seed"] for c in cases+q.cases(True)}),52)
        self.assertEqual(len(cases),48)
        self.assertEqual(len({c["dataset"] for c in cases}),24)
        self.assertTrue(all(c["train_bytes"]==180000 and c["width"]==512 and
                            set(c["order"])==set(q.NAMES) for c in cases))
        for c in cases:
            self.assertEqual(q.indices(c,"wide6",.0002),q.indices(c,"wideAvg",.0031))
            self.assertEqual(q.indices(c,"defaultAvg",.0002),q.indices(c,"singleAvg",.0026))

    def test_rate_choice(self):
        def data(name, win):
            return dict(dataset=name, receipts={str(i):dict(row=dict(lr=r),validation=[0.,1.+(r!=win)])
                                                for i,r in enumerate(q.WIDE)})
        first=data("a",.0031)
        self.assertEqual(q.fit([first,data("b",.0026)]),.0026)
        self.assertEqual(q.fit([first,data("b",.0031)]),.0031)
        with self.assertRaises(ValueError):
            q.fit([first,first])

    def test_raw_stopping(self):
        self.assertFalse(q.stop([1,2,3]))
        self.assertTrue(q.stop([1,2,3,2]))
        self.assertFalse(q.stop([1,3,4,2]))
        self.assertTrue(q.stop(list(range(21,0,-1))))

    @unittest.skipUnless(find_spec("torch"), "needs training extra")
    def test_average_math_and_exact_restore(self):
        torch=q.engine._torch()
        model=torch.nn.Linear(1,1,bias=False)
        model.register_buffer("angle",torch.tensor([.2]))
        trial=SimpleNamespace(model=model, probes=None)
        trial._score=lambda _: model.weight.detach().reshape(-1).expand(256)*64
        recent=[]
        for value,expected in ((1,[]),(5,[(2,3.)]),(6,[(2,5.5),(3,4.)])):
            with torch.no_grad():
                model.weight.fill_(value)
            self.assertEqual(list(q.smoother(trial,recent,q.snapshot(trial))),expected)
            self.assertEqual(model.weight.item(),value)
            self.assertEqual(model.angle.item(),torch.tensor(.2).item())
