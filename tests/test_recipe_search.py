"""Public information and negative controls for the two proposal experiments."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import recipe_search as study
from scripts.recipe_plan import plan, BOOKS, GRID


class TestRecipeSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(Path("reports/recipe-2027-01-01/frozen.json").read_bytes())

    def setUp(self):
        self.root = TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.folder = Path(self.root.name)
        (self.folder/"bank").mkdir()
        self.rows = plan(BOOKS[0], 0)
        for i, row in enumerate(self.rows):
            obj = dict(row=row, grid=[0, 80, 160, 240, 320, 640, 960, 1280, 1600], status="completed",
                       train=[5., 3., 2.6, 2., 1.9, 99.], validation=[5., 3., 2.6, 2.2, 2.1+.01*i, 100.],
                       test=None, probes={"target": 500.})
            (self.folder/"bank"/(row["id"]+".json")).write_text(json.dumps(obj))
        self.probes = [study.read_prefix(self.folder, r) for r in self.rows[:4]]

    def test_no_endpoint_and_no_test(self):
        self.assertFalse({"test", "probes"} & self.probes[0].keys())
        self.assertEqual(self.probes[0]["validation"], [5., 3., 2.6, 2.2, 2.1])
        path = self.folder/"bank"/(self.rows[0]["id"]+".json")
        for changes in (dict(grid=[0,80,160,240,400]), dict(test=2.9), dict(status="failed")):
            obj = json.loads(path.read_bytes())
            path.write_text(json.dumps(dict(obj, **changes)))
            with self.assertRaises(ValueError):
                study.read_prefix(self.folder, self.rows[0])
            path.write_text(json.dumps(obj))

    def test_shuffle_and_ranks(self):
        values = [4., 2., 6., 1.]
        shuffled = study.advise(self.probes, values, "shuffled", 101)
        self.assertCountEqual([r["forecast"] for r in shuffled], values)
        self.assertTrue(all(r["forecast"] != v for r,v in zip(shuffled,values)))
        ranks = study.advise(self.probes, values, "rank", 101)
        self.assertEqual([r["rank"] for r in ranks], [3,2,4,1])
        self.assertIsNone(study.observe(self.model, self.probes, "qwen"))

    def test_agent_generates_directly(self):
        with patch("scripts.recipe_generate.generate",
                   return_value={"choice": study.gen.FALLBACK}) as generate:
            outputs = study.freeform(object(), self.model, self.probes, "Context", 170)
        self.assertEqual(len(outputs), 8)
        self.assertEqual(generate.call_count, 5)
        self.assertFalse(outputs["default"]["uses_probes"])
        self.assertEqual(outputs["early"]["choice"], study.settings(self.probes[0]))
        controls, advised = [x.args[1] for x in generate.call_args_list[:2]]
        self.assertTrue(all("forecast" not in u and u == {k:v for k,v in a.items() if k!="forecast"}
                            for u,a in zip(controls, advised)))

    def test_menu_reveals_only_proposed_recipes(self):
        calls = []

        class MockQwen:
            def choose(self, menu, history, context, seed):
                calls.append((menu, history))
                return {"choice":menu[0]["id"]}

        result = study.menu(MockQwen(), self.model, self.probes, self.rows[4:],
                            lambda r: study.read_prefix(self.folder, r), "Context", 32)
        self.assertEqual(result["grid"]["choice"], list(GRID))
        self.assertEqual(len(set(result["numerical"]["choice"])), 3)
        self.assertEqual(len(calls), 18)
        for i, (menu, history) in enumerate(calls):
            turn = i%3
            arm = study.REPEATED[i//3]
            self.assertEqual([r["id"] for r in history], [r["option"] for r in self.rows[:4+turn]])
            self.assertTrue(all(len(r["validation"]) == len(r["train"]) == 5 for r in history))
            self.assertEqual(len(menu), 16-turn)
            self.assertFalse(any("validation" in r or "train" in r for r in menu))
            self.assertEqual("forecast" in menu[0], arm in ("trace","static","shuffled"))
            self.assertEqual("rank" in menu[0], arm == "rank")
            self.assertEqual("forecast" in history[0], arm not in ("qwen","rank"))
