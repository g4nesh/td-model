"""Synthetic checks for both byte Transformer backbones and live promotion."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

from scripts import overnight_fit as fit


def recipe(architecture):
    row = dict(run_id="synthetic", dataset="fixture", width=64, depth=1, batch=16, steps=20,
               lr=.001, wd=.1, optimizer="adamw", architecture=architecture, train_bytes=1024, seed=22)
    data = {"train": bytes(range(256))*4, "validation": bytes(reversed(range(256)))*4}
    return row, data


class LedgerTests(unittest.TestCase):
    def test_schedule_and_shape(self):
        r, data = recipe("gelu")
        plan = dict(r, steps=1000)
        self.assertAlmostEqual(fit._lr(plan, 1), r["lr"]/50)
        self.assertEqual(fit._lr(plan, 50), r["lr"])
        self.assertAlmostEqual(fit._lr(plan, 1000), .1*r["lr"])
        self.assertEqual(fit.parameters("gelu", 192, 3), 578*192 + 3*(12*192*192 + 4*192))
        self.assertEqual(fit.parameters("swiglu", 256, 4), 513*256 + 4*(4*256*256+3*704*256+2*256))
        for patch in [dict(architecture="other"), dict(width=161), dict(depth=0), dict(steps=101),
                      dict(batch=13), dict(optimizer="unknown"), dict(lr=float("inf")), dict(seed=-2),
                      dict(wd=-1), dict(parameters=1), dict(train_bytes=0)]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                fit.Live(dict(r, **patch), data)
        with self.assertRaises(ValueError):
            fit.Live(r, dict(data, test=data["validation"]))
        with self.assertRaises(ValueError):
            fit.Live(r, dict(data, validation=data["train"]))


@unittest.skipUnless(find_spec("torch"), "Needs the optional training dependencies")
class LiveTests(unittest.TestCase):
    def test_architectures_are_causal_and_different(self):
        torch = fit._torch()
        torch.set_num_threads(2)
        for arch, width, depth in (("gelu", 192, 3), ("swiglu", 256, 4)):
            r, _ = recipe(arch)
            model = fit._model(dict(r, width=width, depth=depth))
            self.assertEqual(sum(p.numel() for p in model.parameters()), fit.parameters(arch, width, depth))
            self.assertEqual(hasattr(model, "pos"), arch == "gelu")
            self.assertEqual(hasattr(model, "cos"), arch == "swiglu")
            tokens = torch.arange(64)[None, :]
            z = tokens.clone()
            z[:, 31:] += 77
            with torch.inference_mode():
                a, b = model(tokens), model(z)
            self.assertEqual(a.shape, (1, 64, 256))
            self.assertTrue(torch.equal(a[:, :31], b[:, :31]))
            self.assertFalse(torch.equal(a[:, 31:], b[:, 31:]))

    def test_staged_and_restored_match_full(self):
        torch = fit._torch()
        test = bytes(range(127))*5
        for arch in ("gelu", "swiglu"):
            r, data = recipe(arch)
            if arch == "swiglu":
                r.update(batch=32, optimizer="adam")
            original = torch.get_rng_state()
            a = fit.Live(r, data, "cpu")
            for pct in (0, 4, 18, 105, 25.):
                with self.assertRaises(ValueError):
                    a.advance(pct)
            early = a.advance(5)
            self.assertEqual(early["status"], "paused")
            self.assertIsNone(early["state_sha256"])
            with self.assertRaises(ValueError):
                a.advance(5)
            with self.assertRaises(ValueError):
                a.test(test)
            self.assertGreater(a.test_prefix(test, 5), 0.)
            for pct in (0, 1, 5., 10, 100, 105, True):
                with self.subTest(pct=pct), self.assertRaises(ValueError):
                    a.test_prefix(test, pct)
            for split in data.values():
                with self.assertRaises(ValueError):
                    a.test_prefix(split, 5)
            a.advance(35)
            with self.assertRaises(ValueError):
                a.test_prefix(test, 5)
            with tempfile.TemporaryDirectory() as folder:
                p = Path(folder)/"live.pt"
                digest = a.save(p)
                with self.assertRaises(FileExistsError):
                    a.save(p)
                with self.assertRaises(ValueError):
                    fit.Live.restore(p, dict(data, validation=test), "cpu")
                b = fit.Live.restore(p, data, "cpu")
                self.assertEqual(digest, fit.file_sha(p))
            self.assertEqual(a.test_prefix(test, 35), b.test_prefix(test, 35))
            a.advance(60)
            b.advance(85)
            continued = a.advance(100)
            restored = b.advance(100)
            c = fit.Live(r, data, "cpu")
            whole = c.advance(100)
            self.assertEqual(early["train"], whole["train"][:2])
            for receipt in (continued, restored, whole):
                json.dumps(receipt, allow_nan=False)
                self.assertEqual(receipt["state_sha256"], whole["state_sha256"])
                self.assertEqual(receipt["telemetry"], whole["telemetry"])
                self.assertEqual(receipt["validation"], whole["validation"])
                self.assertEqual(receipt["targets"], 20 * 64 * r["batch"])
                self.assertEqual(receipt["grid"], list(range(21)))
                self.assertTrue(all(x<y for x,y in zip(receipt["seconds"], receipt["seconds"][1:])))
                self.assertGreater(receipt["elapsed_s"], receipt["seconds"][-1])
                self.assertGreater(receipt["seconds"][-1], receipt["train_s"])
            self.assertEqual(a.test(test), b.test(test))
            self.assertEqual(b.test(test), c.test(test))
            self.assertEqual(a.test_prefix(test, 100), c.test(test))
            with self.assertRaises(ValueError):
                a.test(data["validation"])
            self.assertTrue(torch.equal(original, torch.get_rng_state()))
            for fit_obj in (a, b, c):
                fit_obj.close()
                with self.assertRaises(ValueError):
                    fit_obj.test(test)
                with self.assertRaises(ValueError):
                    fit_obj.test_prefix(test, 100)

    def test_preflight(self):
        for arch in ("gelu", "swiglu"):
            r, _ = recipe(arch)
            proof = fit.preflight(r, "cpu")
            self.assertEqual(proof["status"], "passed")
            self.assertGreater(proof["projected_fit_s"], 0)
            self.assertLess(proof["profile_validation"], 5.55)
            json.dumps(proof, allow_nan=False)

    def test_cuda_preflight(self):
        torch = fit._torch()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("Requires BF16 CUDA")
        for arch in ("gelu", "swiglu"):
            r, _ = recipe(arch)
            proof = fit.preflight(r)
            self.assertEqual(proof["status"], "passed")
            self.assertGreater(proof["peak_allocated_bytes"], 0)
