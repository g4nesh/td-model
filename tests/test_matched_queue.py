from copy import deepcopy
from importlib.util import find_spec
import unittest

import numpy as np
from unittest.mock import patch

from scripts import matched_queue as q


def calibration(name):
    receipts, extra = {}, {}
    for i, rate in enumerate(q.WIDE):
        receipts[str(i)] = dict(row={"lr":rate}, targets=327680, validation=[.5, 2+i, 3+i])
        extra[f"{i}-10-2"] = 1+abs(i-4)
    return dict(dataset=name, receipts=receipts, extra=extra, best=[1,4,10,2])


class LockedPanel(unittest.TestCase):
    def test_design(self):
        dev, ev = q.cases(True), q.cases()
        self.assertEqual(len(dev), 8)
        self.assertEqual(len(ev), 96)
        self.assertEqual(len({c["seed"] for c in dev+ev}), 104)
        self.assertFalse({c["dataset"] for c in dev}&{c["dataset"] for c in ev})
        self.assertTrue(all(set(c["order"])==set(q.ARMS) for c in ev))
        self.assertEqual(q.contract("abc")["primary"], "matched2")
        for m, params in zip(q.MODELS, (39987840,71253504)):
            self.assertEqual(q.engine.parameters(*q.MODELS[m]), params)
            for g in (0,1):
                self.assertEqual(sum(c["model"]==m and c["gpu"]==g for c in ev), 24)
        self.assertEqual(q.plan("fixed2",None), {0:100,5:100})
        self.assertEqual(q.plan("prior2",None), {4:100,5:100})
        self.assertEqual(q.plan("early1",None), {4:50})
        self.assertEqual(len(q.plan("wide6",None)), 6)

    def test_lock(self):
        a,b = calibration("a"),calibration("b")
        rule = q.fit([a,b])
        self.assertEqual(q.plan("matched2",rule), {4:100,0:100})
        self.assertEqual(q.plan("raw2",rule), {0:100,1:100})
        self.assertEqual(q.plan("capped1",rule), {4:15})
        self.assertEqual(sum(len(q.plan(name,rule)) for name in q.ARMS),20)
        with self.assertRaises(ValueError):
            q.fit([a,a])
        b["best"][0] += 1
        with self.assertRaises(ValueError):
            q.fit([a,b])

    def test_cost_and_shared_prefix(self):
        self.assertFalse(q.stop([.1,2,3]))
        self.assertTrue(q.stop([.1,2,3,2]))
        c = q.cases()[0]
        data = dict(train=np.arange(129), validation=np.arange(130))
        r = dict(row=q.row(c,4),grid=[0,80,160,240],elapsed_s=1,targets=3*163840,
                 validation=[4,3,4,4],train=[5,4,3,2],updates=240,telemetry=[{}, {}, {}],
                 parameters=q.engine.parameters(*q.MODELS[c["model"]]),eval_targets=65536,
                 runtime=dict(backend="cuda",gpu=str(c["gpu"])),
                 data_sha256={k:q.engine.train._bytes_sha(v) for k,v in data.items()})
        rec = dict(dataset=c["dataset"],name="prior1",key=c["key"],binding="abc",receipts={"4":r},
                   best=[1,4,15,3],extra={"4-10-2":2,"4-15-2":2,"4-15-3":1})
        shared = {}
        self.assertEqual(q.costs(rec), {"targets":491520,"eval_targets":114688})
        with patch.object(q,"sha",return_value="abc"), patch.object(q.books,"load_subset",return_value=(data,{})):
            q.validate(c,"prior1",None,rec,2,shared)
            for kind in ("unpaid","mismatch","wrong_stop","leak"):
                bad = deepcopy(rec)
                if kind=="unpaid":
                    bad["extra"]["4-20-2"]=2
                if kind=="mismatch":
                    bad["extra"]["4-10-2"]=3
                if kind=="wrong_stop":
                    bad["receipts"]["4"]["validation"][-1]=2
                if kind=="leak":
                    bad["receipts"]["4"]["test_loss"]=1.
                with self.assertRaises(ValueError):
                    q.validate(c,"prior1",None,bad,2,shared if kind=="mismatch" else {})

    @unittest.skipUnless(find_spec("torch"),"Requires training extra")
    def test_averaging_restores_live_weights(self):
        torch=q.engine._torch()
        torch.set_num_threads(2)
        c=q.cases()[0]
        trial=q.engine.Live(dict(q.row(c,4),width=64,depth=1,steps=20,train_bytes=1024),
                            dict(train=bytes(range(256))*4,validation=bytes(range(255))*4),"cpu")
        recent=[]
        for step in (5,10,15):
            trial.advance(step)
            orig=trial._checkpoint()["state_sha256"]
            scores=list(q.smoother(trial,recent,q.snapshot(trial)))
            self.assertEqual(len(scores),step//5-1)
            self.assertEqual(trial._checkpoint()["state_sha256"],orig)
        trial.close()
