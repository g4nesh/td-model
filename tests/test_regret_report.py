import unittest

from scripts import regret_report as rep, regret_sensitivity as sens
from scripts.regret_transport import collection, transport
from scripts.regret_predict import forecast
from tests.test_regret_estimators import fixture
from tests.test_regret_policy import selector, response


class RegretReceipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = next(iter(rep.q.ITEMS.values()))
        cls.bank = [
            dict(train=[5.5-.2*k for k in range(21)],
                 validation=[5.5-.16*k-i*.005 for k in range(20)] + [2.3+i*.1],
                 seconds=[k+.01 for k in range(21)], row=rep.q.q.plan.recipe(cls.c, i))
            for i in range(12)]
        cls.acts = {name:rep.q.policy.decide(name, cls.c, cls.c["configs"], cls.bank,
                                          selector, response) for name in rep.q.policy.METHODS}

    def test_known_gate_labels(self):
        labels = [r["validation"][-1] for r in self.bank]
        gates = list(rep.gates(self.c, self.acts, labels))
        self.assertEqual(len(gates), 72)
        for g in gates:
            self.assertEqual(tuple(g), rep.stats.GATE_FIELDS)
            self.assertEqual(g["panel_best"], labels[g["group"]*4])
            self.assertEqual(g["loss_low"], labels[g["lo"]])
            self.assertEqual(g["loss_high"], labels[g["hi"]])
            rep.stats.gate_metrics(g)
        name = rep.q.policy.PRIMARY
        falsified = dict(self.acts)
        falsified[name] = dict(falsified[name], seen=[20]*12)
        with self.assertRaisesRegex(ValueError, "gate budget"):
            list(rep.gates(self.c, falsified, labels))

    def test_decomposition(self):
        r = sens.compare(self.acts, self.bank, self.c, rep.q.policy.model())
        self.assertEqual(r["choice"], r["deduplicated"])
        self.assertAlmostEqual(r["cut20"] + r["current_cut60"],
                               self.acts["blend50"]["validation"] - 2.3)
        self.assertAlmostEqual(r["cut20"] + r["cut60"],
                               self.acts[rep.q.policy.PRIMARY]["validation"] - 2.3)
        self.assertEqual(sens.summarize([r])["pair_dedup_changes"], 0)
        sample = list(fixture())
        self.assertEqual(sens.distinct(sample*2), sample)

    def test_collection_boundaries(self):
        original = transport.ROOTS
        with collection():
            for path in ("runs/scale-2026-12-29/freeze.json", "/workspace/q32/model.pt",
                         "runs/regret-2026-12-29/../old.json", "data/regret-text-20261229/a.bin"):
                with self.assertRaises(ValueError):
                    transport.safe(path)
            for path in ("runs/regret-2026-12-29/freeze.json", "data/regret-text-20261229/a.txt"):
                self.assertEqual(str(transport.safe(path)), path)
        self.assertIs(transport.ROOTS, original)

    def test_portable_predictor(self):
        gate = self.acts["cost_ensemble"]["gates"][0]
        pair = [dict(**{k:self.bank[i]["row"][k] for k in rep.q.policy.est._FIELDS},
                     train=self.bank[i]["train"][:13], validation=self.bank[i]["validation"][:13])
                for i in gate["pair"]]
        result = forecast(pair)
        self.assertEqual(result["cost_if_dropped"], gate["drop_cost"])
        self.assertEqual(gate["pair"][result["keep_index"]], gate["keep"])
        self.assertEqual(forecast(pair[::-1])["drop_lr"], result["drop_lr"])
        for bad in (dict(test=5), dict(batch=99), dict(train=[.1]*14), dict(lr="bad")):
            with self.assertRaises(ValueError):
                forecast([dict(pair[0], **bad), pair[1]])
