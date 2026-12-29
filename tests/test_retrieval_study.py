import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts import retrieval_study as study, retrieval_queue as queue


class RetrievalStudy(TestCase):
    def test_plan_and_restore(self):
        seen = set()
        original = study.agent_bank.CORPORA
        original_fn = study.search.select
        for name in study.STUDIES:
            with study.binding(name):
                bank = study.agent_bank
                self.assertEqual(len(bank.CORPORA), 8)
                self.assertEqual(len(study.search.POLICIES), 17)
                self.assertIs(study.search.select, study.rules.select)
                self.assertIs(study.search.seal, study.seal)
                self.assertEqual(study.search.CAPS, (600,))
                self.assertEqual(study.search.RESERVE, 110)
                for g in range(2):
                    jobs = bank._assignment(g)
                    self.assertEqual(len({j['run_id'] for j in jobs}), 96)
                    self.assertEqual({j['width'] for j in jobs}, {512 if name=='scale' else 320})
                    self.assertEqual({j['seed'] % 2 for j in jobs}, {g})
                for d in bank.CORPORA:
                    a = bank.row(d, 0)
                    b = bank.row(d, 23, True)
                    self.assertNotEqual(a["seed"], b["seed"])
                    self.assertEqual(a["train_bytes"], b["train_bytes"])
                    prompt = study.qwen.context(d)
                    self.assertNotIn(d, prompt)
                    self.assertIn(str(a["train_bytes"]), prompt)
                    self.assertIn(str(a["parameters"]), prompt)
                    if name != "scale":
                        self.assertNotIn(d, seen)
                        seen.add(d)
            self.assertIs(study.agent_bank.CORPORA, original)
            self.assertIs(study.search.select, original_fn)
        self.assertEqual(len(seen), 24)

    def test_preserve_and_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root/'profile0/candidate/final/fixture.pt'
            f.parent.mkdir(parents=True)
            f.write_bytes(b'original')
            dst = root/'elsewhere/probe.pt'
            queue.link(f, dst)
            queue.link(f, dst)
            self.assertTrue(f.samefile(dst))
            bad = root/'bad'
            bad.write_bytes(b'different')
            with self.assertRaises(ValueError):
                queue.link(bad, dst)
            self.assertEqual(dst.read_bytes(), b'original')
            with patch.object(queue.shutil,'disk_usage') as usage:
                usage.return_value.free = 10
                with self.assertRaises(ValueError):
                    queue.capacity(root, 'search', 192)
