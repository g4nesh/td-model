"""Exercise a dropped candidate winning at 5% and the pre-test lock."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import retained_queue as queue


class RetainedTests(unittest.TestCase):
    def test_grid(self):
        cases = queue.cases()
        self.assertEqual(len(cases),72)
        self.assertEqual(len({c["seed"] for c in cases}),72)
        self.assertFalse({c["seed"] for c in cases} & {c["seed"]+i for c in queue.q.ITEMS for i in range(4)})
        self.assertEqual(sum(c["gpu"] for c in cases),36)
        self.assertEqual({c["train_bytes"] for c in cases},{60000,105000,180000})
        for c in cases:
            self.assertEqual(set(c["order"]),set(queue.policy.NAMES))

    def test_pick_before_test(self):
        c = queue.cases()[0]
        class Value(int):
            def clone(self):
                return self

            def detach(self):
                return self

        class Live:
            def __init__(self, row, data, device):
                self.model = self
                self.i = int(row["run_id"].split("-")[-2])
                self.row, self.hashes, self.device = row, {}, device
                self.saved = None
                self.probes = []

            def advance(self,pct):
                self.saved = pct
                values = [4., 1. if self.i == 1 else 2., 1.5, 1.6]
                return dict(validation=values[:1+pct//5], train=values[:1+pct//5])

            def state_dict(self):
                return {"weight": Value(self.saved)}

            def load_state_dict(self, weights):
                self.saved = int(weights["weight"])

            def _score(self, probes):
                self.values = [4.,1. if self.saved == 5 and self.i == 1 else 99.]
                return self

            def view(self,*args):
                return self

            def mean(self,*args):
                return self

            def __truediv__(self, v):
                return self

            def tolist(self):
                return self.values

            def close(self):
                self.model = None

        def decide(name, c, peek, model):
            peek(1,10)
            peek(2,10)
            peek(2,15)
            return 1,5

        def test(dataset):
            self.assertTrue(queue.paths(c,"probe3pat")[0].is_file())
            return b"test"

        def score(view, data, pct):
            self.assertEqual((pct,view.step,view.model.saved),(5,80,5))
            return 1.1

        with tempfile.TemporaryDirectory() as tmp, patch.object(queue,"ROOT",Path(tmp)), \
                patch.object(queue.q.books,"load_subset",return_value=({},{})), \
                patch.object(queue.engine,"Live",Live), patch.object(queue.policy,"decide",decide), \
                patch.object(queue.q.books,"load_test",test), patch.object(queue.Inference,"test_prefix",score), \
                patch.object(queue.engine.kernel,"_digest",return_value="a"*64), \
                patch.object(queue.engine.train,"_bytes_sha",return_value="b"*64), \
                patch.object(queue.engine.train,"_sync"), patch("builtins.print"):
            queue.save(queue.ROOT/"freeze.json",{})
            queue.run_one(c,"probe3pat",{},device="cpu")
            pick, result = queue.paths(c,"probe3pat")
            self.assertEqual(queue.read(result)["pick"],queue.sha(pick))
            self.assertEqual(sum(queue.read(pick)["paid"]),25)
            self.assertEqual(queue.read(result)["loss"],1.1)
