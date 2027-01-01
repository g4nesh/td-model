from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import recipe_finish as queue


class Queue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"bank").mkdir()
        self.rows = [dict(id=f"b10r0-P{i}") for i in range(10)]

    def test_support_only_unstarted_tail(self):
        def write(rows, path):
            (path/(rows[0]["id"]+".json")).touch(exist_ok=False)
        with patch("scripts.recipe_train.run", side_effect=write) as run:
            queue.help_bank(self.root,self.rows,None)
        self.assertEqual([c.args[0][0] for c in run.call_args_list], self.rows[:4:-1])
        self.assertEqual(queue.missing(self.root,self.rows), self.rows[:5])

    def test_targeted_help(self):
        with patch("scripts.recipe_train.run",
                   side_effect=lambda rows,p:(p/(rows[0]["id"]+".json")).touch()) as run:
            queue.help_bank(self.root,self.rows,{"b10r0-P7"})
        run.assert_called_once_with([self.rows[7]], self.root/"bank")

    def test_device_binding(self):
        with patch("subprocess.Popen") as proc:
            queue.launch("train", ["file","folder"],1,True)
        self.assertEqual(proc.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"],"1")
