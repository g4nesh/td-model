from unittest import TestCase
from scripts import overnight_predict as p
from scripts.overnight_dev import contexts, books
from scripts import overnight_stop as stop, overnight_learn as learn


def fixture(j):
    return dict(train=[2.5-.01*i for i in range(21)],
                validation=[2.5+.003*(i-j-4)**2 for i in range(21)])


class OnlineTests(TestCase):
    @classmethod
    def setUpClass(cls):
        bank = [(c, [fixture(j) for j in range(12)]) for c in contexts(books.DEVELOPMENT)]
        cls.model = dict(fixed=learn.fit(bank), flex=stop.fit(bank), binding="synthetic")

    def test_complete_roundtrip(self):
        for task, name in (("fixed", "portfolio10"), ("fixed", "probe20"), ("flex", "budget1"),
                           ("flex", "probe3pat"), ("flex", "tuned1")):
            model = dict(self.model, winners={"optimizer": {task: name}})
            obs = []
            def ask(rows):
                return p.recommend(model, "gelu", "optimizer", 105000, task, 612, rows)
            for _ in range(120):
                out = ask(obs)
                if out["action"] == "retrain":
                    break
                j, pct = out["index"], out["pct"]
                row = dict(index=j, pct=pct, **{k:v[:1+pct//5] for k,v in fixture(j).items()})
                with self.assertRaises(ValueError):
                    ask(obs + [dict(row, validation=row["validation"]+[1.])])
                obs.append(row)
            self.assertEqual(out["action"], "retrain")
            self.assertEqual(out["fresh_seed"], 613)
            self.assertEqual(out["search_targets_spent"], sum(max([r["pct"] for r in obs
                if r["index"] == j]+[0]) * 32768 for j in range(12)))
            with self.assertRaises(ValueError):
                ask(obs+[{}])
