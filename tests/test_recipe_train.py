"""The forecasting worker only exposes test loss on independent refits."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import recipe_train as worker


def example(**changes):
    row = dict(id="trial-A", corpus="example.bin", seed=371, lr=.001, wd=.01,
               optimizer="AdamW", schedule="cosine", train_bytes=8192,
               steps=20, width=64, layers=1, batch=16, test=False)
    return {**row, **changes}


class RecipeTests(unittest.TestCase):
    def test_shards_and_rejections(self):
        rows = [example(id=f"r-{i}") for i in range(5)]
        self.assertEqual(worker.shard(rows, 1, 2), rows[1::2])
        self.assertEqual(worker.shard(rows, 0, 2), rows[::2])
        for bad in [dict(test=1), dict(id="../trial"), dict(steps=41), dict(seed=-1),
                    dict(batch=4), dict(train_bytes=1048577), dict(lr=float("inf")),
                    dict(wd=-.2), dict(width=100), dict(layers=0), dict(optimizer="SGD"),
                    dict(schedule="linear"), dict(architecture="mixer")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                worker.shard([example(**bad)], 0, 1)
        for bad in ([], [example(), example()], [example(), example(id="B", test=True)]):
            with self.assertRaises(ValueError):
                worker.shard(bad, 0, 1)
        with self.assertRaises(ValueError):
            worker.shard(rows, 2, 2)

    def test_schedule_isolated(self):
        engine = worker.engine
        lr, validate = engine._lr, engine._validate
        for batch in (8, 16, 32):
            cfg = worker.recipe(example(schedule="flat", steps=400, batch=batch))
            with worker.binding():
                self.assertGreater(engine._validate(cfg), 0)
                self.assertAlmostEqual(engine._lr(cfg, 1), cfg["lr"]/20)
                self.assertEqual(engine._lr(cfg, 20), cfg["lr"])
                self.assertEqual(engine._lr(cfg, 400), cfg["lr"])
                self.assertAlmostEqual(engine._lr(dict(cfg, schedule="cosine"), 400), .1*cfg["lr"])
            self.assertIs(engine._lr, lr)
            self.assertIs(engine._validate, validate)

    def test_split_isolation_and_repeated_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"text"
            row = example(corpus=str(path))
            train = b"A"*row["train_bytes"]
            valid = b"B"*worker.FOLD
            test = b"C"*worker.FOLD
            path.write_bytes(train+b"Unused middle"+valid+test)
            data, unseen, hashes = worker.load_data(row)
            self.assertEqual(data, dict(train=train, validation=valid))
            self.assertIsNone(unseen)
            self.assertEqual(set(hashes), set(data))
            self.assertEqual(worker.load_data(dict(row, test=True))[1], test)
            path.write_bytes(train+valid+valid)
            self.assertEqual(worker.load_data(row)[2], hashes)
            with self.assertRaises(ValueError):
                worker.load_data(dict(row, test=True))
            path.write_bytes(train[1:]+valid+test)
            with self.assertRaises(ValueError):
                worker.load_data(row)

    def test_failed_attempt_logged_without_terminal_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"text"
            path.write_bytes(bytes(range(251))*600)
            row = example(corpus=str(path))
            with patch.object(worker, "fit", side_effect=FloatingPointError), self.assertRaises(FloatingPointError):
                worker.run([row], folder, device="cpu")
            self.assertFalse((Path(folder)/"trial-A.json").exists())
            failure, = (Path(folder)/".audit").glob("*.failed.json")
            self.assertEqual(json.loads(failure.read_text())["error"], "FloatingPointError")


@unittest.skipUnless(find_spec("torch"), "Requires optional PyTorch training extra")
class TrainingTests(unittest.TestCase):
    def test_real_fits_replay_and_no_test_peeking(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            corpus = root/"text"
            corpus.write_bytes(bytes(range(251))*600)
            for opt, schedule, arch, batch in (("Adam", "flat", "gelu", 8),
                                               ("AdamW", "cosine", "swiglu", 16)):
                row = example(id=opt, corpus=str(corpus), optimizer=opt, schedule=schedule,
                              architecture=arch, batch=batch)
                out = root/(opt+".json")
                worker.run([row], root, device="cpu")
                result = json.loads(out.read_text())
                self.assertIsNone(result["test"])
                self.assertEqual(result["grid"], list(worker.GRID))
                self.assertEqual(result["targets"], batch*64*20)
                self.assertEqual(len(result["telemetry"]), 20)
                self.assertAlmostEqual(result["telemetry"][-1]["learning_rate"],
                                       row["lr"] * (.1 if schedule == "cosine" else 1))
                self.assertLess(result["prefix_seconds"], result["train_seconds"])
                with patch.object(worker, "fit", side_effect=AssertionError):
                    worker.run([row], root, device="cpu")
                with self.assertRaises(ValueError):
                    worker.run([dict(row, seed=101)], root, device="cpu")
                audit = worker.fit(dict(row, test=True), "cpu")
                self.assertEqual(result["state_sha256"], audit["state_sha256"])
                self.assertEqual(result["validation"], audit["validation"])
                self.assertGreater(audit["test"], 0.)
                self.assertEqual(audit["test_targets"], worker.FOLD-64)
                self.assertEqual(audit["telemetry"], result["telemetry"])
            corpus.write_bytes(bytes(range(250))*600)
            with self.assertRaises(ValueError):
                worker.run([row], root, device="cpu")

    def test_restoration_and_sibling_isolation(self):
        for opt, schedule in (("Adam", "flat"), ("AdamW", "cosine")):
            cfg = worker.recipe(example(optimizer=opt, schedule=schedule))
            with worker.binding():
                proof = worker.engine.preflight(cfg, "cpu")
            self.assertEqual(proof["status"], "passed")
            self.assertIn("exact restore", proof["checks"])


if __name__ == "__main__":
    unittest.main()
