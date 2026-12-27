import unittest
from scripts.reversal_diagnostics import diagnostics
from tdmodel.reversal import METHODS


class DiagnosticChecks(unittest.TestCase):
    def test_overfit_is_distinct_from_losing_the_lead(self):
        rows, ranks, estimates, curves = {}, {"early":{}, "reversal":{}}, {}, {}
        for seed in range(2):
            ids=[f"{seed}{i}" for i in range(4)]
            ranks["early"][seed]=ids
            ranks["reversal"][seed]=[ids[i] for i in [1,0,3,2]]
            for j,i in enumerate(ids):
                rows[i]=dict(seed=seed,steps=2560,train_bytes=65536,lr=[.0041,.0026,.00167,.0064][j],
                             dataset="moby",architecture="ema_ssm",schedule="cosine")
                estimates[i]={name:dict(risk=1-seed) for name in METHODS}
                v0=2+.1*j
                end=[2.02 if seed==0 else 1.99,1.95,2.,2.2][j]
                curves[i]=dict(train=[2]*5+[1.85]*16,validation=[v0]*5+[end]*16)
        summary=diagnostics(dict(panels=ranks["early"],rows=rows),
                            dict(rankings=ranks,predictions=estimates),curves)
        self.assertEqual(summary["seed_signal"]["discordant"],1)
        self.assertEqual(summary["seed_signal"]["methods"]["reversal"]["higher"],1)
        self.assertEqual(summary["overlap_leader_event_and_large_loss"],1)
        self.assertEqual(summary["switches"]["reversal"]["fixed_large_loss"],2)
        self.assertEqual(summary["conditional_warning_histogram"],{"25":1})
