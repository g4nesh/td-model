"""Small deterministic checks that do not need the historical archive or GPU."""
from copy import deepcopy
import json
import math
import unittest

from scripts import recipe_forecast as forecast


def recipe(lr, opt="AdamW", schedule="cosine"):
    return dict(id=f"{opt}-{schedule}-{lr}", lr=lr, optimizer=opt, schedule=schedule,
                wd=.075 if opt == "AdamW" else .0001, architecture="gelu",
                corpus="synthetic", steps=1600, train_bytes=65536, width=384, layers=6,
                batch=16, parameters=10848000)


def probe(row, gap):
    train = [5.6, 2.3, 2., 1.8, 1.65]
    return dict(row, train=train, validation=[v+gap*i/4 for i, v in enumerate(train)])


class RecipeForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Same settings with different traces make a trace-dependent target.
        records = [(probe(recipe(lr, opt, sched), gap), 1.5+2*gap+100*lr)
                   for lr in (.0002, .0011, .0022) for opt in ("Adam", "AdamW")
                   for sched in ("cosine", "flat") for gap in (.01, .1, .2, .4)]
        cls.model = json.loads(json.dumps(dict(version=forecast.VERSION,
                                               trace=forecast._fit(records, True),
                                               plan=forecast._fit(records, False)),
                                          sort_keys=True, allow_nan=False))
        cls.probes = [probe(recipe(lr, opt, sched), .1) for lr, opt, sched in (
            (.00032, "Adam", "cosine"), (.0016, "Adam", "flat"),
            (.00032, "AdamW", "flat"), (.0016, "AdamW", "cosine"))]
        cls.candidate = recipe(.00055)

    def test_static_control_and_trace_response(self):
        lo = probe(self.candidate, .01)
        hi = probe(self.candidate, .4)
        self.assertEqual(forecast.predict_plan(self.model, lo), forecast.predict_plan(self.model, hi))
        self.assertLess(forecast.predict(self.model, lo), forecast.predict(self.model, hi))
        # No endpoint field or arbitrary recipe label enters the feature map.
        changed = dict(lo, test=99., final_validation=77., seed=42, id="other")
        self.assertEqual(forecast.predict(self.model, lo), forecast.predict(self.model, changed))

    def test_transfer_borrows_probe_information_without_updating_weights(self):
        before = deepcopy(self.model)
        def score(rows):
            return forecast.predict_transfer(self.model, rows, self.candidate)
        value = score(self.probes)
        self.assertEqual(value, score(self.probes[::-1]))
        self.assertLess(value, score([probe(x, .4) for x in self.probes]))
        self.assertEqual(before, self.model)

    def test_transfer_requires_same_context_distinct_settings_and_clean_candidate(self):
        for probes, candidate in (
            ([], self.candidate), (self.probes*2, self.candidate),
            (self.probes, probe(self.candidate, .1)),
            (self.probes, dict(self.candidate, corpus="elsewhere")),
            (self.probes, dict(self.candidate, steps=3200)),
            (self.probes, dict(self.candidate, architecture="swiglu")),
            (self.probes, dict(recipe(.0016), id="different label")),
        ):
            with self.assertRaises(ValueError):
                forecast.predict_transfer(self.model, probes, candidate)

    def test_malformed_inputs(self):
        row = self.probes[0]
        for changes in (dict(train=row["train"]+[0.]), dict(validation=row["validation"][:4]),
                        dict(train=[math.nan]*5), dict(validation=[-1.]*5), dict(schedule="other"),
                        dict(optimizer="other"), dict(lr=0.), dict(batch=32.5), dict(parameters=None)):
            with self.assertRaises(ValueError):
                forecast.predict(self.model, dict(row, **changes))

    def test_older_split_has_equivalent_token_exposure(self):
        row = self.probes[0]
        self.assertEqual(forecast.split(row), forecast.split(dict(row, steps=3200, batch=8)))

    @unittest.skipUnless((forecast.ROOT / "runs/overnight-2026-12-30/dev").is_dir()
                         and (forecast.ROOT / "runs/factor-2026-12-29/curves").is_dir(),
                         "historical archives not restored")
    def test_archive_fit_and_round_trip(self):
        model = forecast.fit()
        self.assertEqual(model["n"], 1536)
        self.assertEqual(model["schedules"], {"flat": 64, "cosine": 1472})
        self.assertEqual(model["architectures"],
                         {"gelu": 576, "swiglu": 576, "causal_mixer": 320, "ema_ssm": 64})
        frozen = json.loads(json.dumps(model, allow_nan=False, sort_keys=True))
        for n in (65536, 393216):
            for size in (10848000, 39987840):
                rows = [dict(p, train_bytes=n, parameters=size) for p in self.probes]
                candidate = dict(self.candidate, train_bytes=n, parameters=size)
                value = forecast.predict_transfer(frozen, rows, candidate)
                self.assertEqual(value, forecast.predict_transfer(model, rows, candidate))
                self.assertTrue(0 < value < math.inf)


if __name__ == "__main__":
    unittest.main()
