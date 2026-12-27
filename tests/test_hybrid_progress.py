import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.hybrid_progress import project, run, sha
from tdmodel.hybrid_study import DONORS, design


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.means = [dict(lr=lr, schedule=schedule, loss=(5.0-np.log1p(np.arange(21)*lr*500)).tolist())
                      for schedule in ("flat","cosine") for lr in DONORS]

    def test_nominal_and_grid(self):
        mean = self.means[2]
        curves, alignment = project(self.means, mean["lr"], "flat", mean["loss"][:5])
        self.assertEqual(len(curves), 6)
        for v in curves.values():
            np.testing.assert_allclose(v,mean["loss"][5:])
        self.assertEqual(alignment["joint"]["shift_steps"],0)
        _, a = project(self.means, DONORS[0], "flat", mean["loss"][:5])
        self.assertGreater(a["rate"]["lr"],DONORS[0])
        self.assertGreater(a["clock"]["shift_steps"],0)

    def test_invalid(self):
        for v in ([1]*6, [1]*4, [1]*4+[np.nan]):
            with self.assertRaises(ValueError):
                project(self.means, DONORS[0], "flat", v)
        with self.assertRaises(ValueError):
            project(self.means[1:], DONORS[0], "flat", [1]*5)

    def test_blind_forecasting_needs_no_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def write(name, data):
                (root/name).write_text(json.dumps(data))
                return sha(root/name)
            lock=write("lock.json",dict(model=write("model.json",dict(means=self.means)),
                                        plan=write("plan.json",dict(targets=design("targets")))))
            (root/"locks").mkdir()
            for r in design("targets"):
                write("locks/"+r["run_id"]+"-320.json",dict(run_id=r["run_id"],cutoff=320,model_lock=lock,
                                                          visible=dict(r,loss=[5.,4.,3.,2.,1.])))
            dest=root/"out"
            self.assertEqual(run(root,dest)["runs"],72)
            with self.assertRaises(FileExistsError):run(root,dest)
            (dest/"progress-predictions.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"drift"):run(root,dest,root)
