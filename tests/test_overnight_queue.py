"""Synthetic queue integration only. No GPU, corpus files or measured outcomes."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import overnight_dev as dev, overnight_queue as queue


class Clock:
    """Both simulated devices execute sequentially on one logical clock."""
    now = 1.
    gpu = 0

    def time(self):
        self.now += .0001
        return self.now

    perf_counter = time

    def runtime(self):
        return dict(backend="cuda", gpu=str(self.gpu), device="simulated", training_forward="bf16")

    def profile(self, row):
        return dict(status="passed", runtime=self.runtime(), state_sha256=queue.fingerprint(row),
                    projected_fit_s=1.1)

    def parallel(self, module, phase):
        assert module == queue.__name__
        for self.gpu in range(2):
            queue.worker(phase, self.gpu)


class FakeLive:
    """Incremental fits with known overfitting after 20% of the original schedule."""
    def __init__(self, row, data):
        assert set(data) == {"train", "validation"}
        self.row, self.pct = row, 0
        self.hashes = {k: queue.engine.train._bytes_sha(v) for k, v in data.items()}
        queue.time.now += .1

    def _checkpoint(self):
        return dict(row=self.row, pct=self.pct, state_sha256=queue.fingerprint([self.row, self.pct]))

    def save(self, path):
        queue.save(path, self._checkpoint())

    @classmethod
    def restore(cls, path, data):
        blob = queue.read(path)
        obj = cls(blob["row"], data)
        obj.pct = blob["pct"]
        return obj

    def advance(self, pct):
        assert self.pct < pct <= 100 and pct % 5 == 0
        queue.time.now += (pct-self.pct)/100
        self.pct = pct
        r = self.row
        grid = [j*r["steps"]//20 for j in range(pct//5+1)]
        points = range(len(grid))
        penalty = abs(100*r["lr"]-.055)
        return dict(row=r, runtime=queue.time.runtime(), data_sha256=self.hashes,
                    parameters=queue.engine.parameters(r["architecture"], r["width"], r["depth"]),
                    updates=grid[-1], targets=grid[-1]*64*r["batch"], grid=grid,
                    telemetry=[dict(step=s) for s in grid[1:]], eval_targets=2*128*64*len(grid),
                    train=[3.-j/10 for j in points],
                    validation=[2.+penalty+((j-4)/20)**2 for j in points],
                    setup_s=.08, elapsed_s=.1+pct/100, seconds=[.09+j/20 for j in points],
                    status="completed" if pct == 100 else "paused",
                    state_sha256=self._checkpoint()["state_sha256"] if pct == 100 else None)

    def test_prefix(self, test, pct):
        assert self.pct == pct and queue.engine.train._bytes_sha(test) not in self.hashes.values()
        queue.time.now += .01
        return 2. + pct/1000 + self.row["seed"]/1e6

    def close(self):
        self.pct = None


class QueueTests(unittest.TestCase):
    def test_two_phase_queue_and_audit(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        clock = Clock()
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.multiple(queue, ROOT=root, time=clock, parallel=clock.parallel))
        self.enterContext(patch.object(dev, "ROOT", root))
        self.enterContext(patch.multiple(queue.engine, Live=FakeLive, preflight=clock.profile))
        self.enterContext(patch.object(queue.engine.train, "_sync", lambda _: None))

        def subset(c):
            code = queue.books.CORPORA.index(c["dataset"])
            return dict(train=np.full(c["train_bytes"], code, dtype=np.uint8),
                        validation=np.full(257, code+50, dtype=np.uint8)), {}

        def test_split(work):
            self.assertTrue((root/"sealed.json").is_file(), "Test accessed before selection seal")
            return np.full(258, queue.books.CORPORA.index(work)+100, dtype=np.uint8)

        self.enterContext(patch.multiple(queue.books, load_subset=subset, load_test=test_split))
        queue.save(root/"freeze.json", queue.contract("0"*40))
        for clock.gpu in range(2):
            dev.preflight(clock.gpu)
        for clock.gpu in range(2):
            dev.development(clock.gpu)
        queue.run()
        seal = queue.read(root/"sealed.json")
        audit = queue.read(root/"verified.json")
        lock = queue.checked_lock()
        self.assertEqual(len(seal["choices"]), 96)
        self.assertEqual(audit["searches"], sum(len(lock["arms"][c["menu"]]) for c in queue.ITEMS))
        self.assertEqual(len(audit["tests"]), sum(len(queue.tasks(c, seal)) for c in queue.ITEMS))
        self.assertEqual(audit["checkpoint"], queue.sha(root/"example.pt"))
        ledger = queue.results()
        for r in ledger:
            self.assertEqual(r["losses"], [2.+r["pct"]/1000+(r["seed"]+j)/1e6 for j in queue.SEEDS])
            self.assertEqual(r["search_targets"], 32768*r["paid"])
            self.assertEqual(r["deployment_targets"], 32768*r["pct"])
        stats = queue.stats
        results = stats.summarize(ledger, controls=(*stats.CONTROLS, "patience6"),
                                  primary=(*stats.PRIMARY, "patience6"))
        for menu in queue.MENUS:
            summary = results[menu]
            self.assertEqual(summary["reuse6"]["contexts"], 48)
            self.assertEqual(summary["budget1"]["works"], 24)
            self.assertEqual(summary["budget1"]["search_targets"], 0)
            self.assertEqual(summary["budget1"]["deployment_targets"], 32768*20)
            self.assertEqual(summary["patience6"]["search_targets"], 32768*30*6)
            self.assertTrue(summary["budget1"]["family_pass"])

        c = queue.ITEMS[0]
        path = queue.search_file(c, "portfolio10")
        r = queue.read(path)
        r["seen"][r["calls"][0][0]] = 5
        with self.assertRaisesRegex(ValueError, "Unpaid observation"):
            queue.verify_choice(c, "portfolio10", r, lock, seal["selectors"])
        r = queue.read(path)
        r["search_targets"] -= 1
        with self.assertRaisesRegex(ValueError, "Uncharged search work"):
            queue.verify_choice(c, "portfolio10", r, lock, seal["selectors"])
        # A receipt with even just different whitespace breaks the sealed hash.
        path.write_text(path.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "Unsealed tests"):
            queue.worker("tests", 0)
