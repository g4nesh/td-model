import unittest

from scripts.average_replay import replay, table


class TestAverageReplay(unittest.TestCase):
    def record(self):
        return dict(receipts={str(i): dict(row={"lr": i+1}, validation=[.01, 3+i, 4+i],
                                          targets=327680) for i in range(6)},
                    extra={f"{i}-10-2": 2+abs(i-1) for i in range(6)}, best=[2, 1, 10, 2])

    def test_charge_setup_and_match_objective(self):
        data = {i: table(self.record()) for i in range(4)}
        raw, avg = (replay(data, obj, 1) for obj in ("raw", "averaged"))
        self.assertEqual(raw["same_checkpoint"], 0)
        self.assertEqual(avg["same_checkpoint"], 12)
        self.assertAlmostEqual(avg["training_saving_setup_serves_two_jobs"], 1-14/24)
        self.assertAlmostEqual(avg["training_saving_setup_extra"], 1-14/12)
        self.assertEqual(avg["half_when_setup_extra"], 0)
        self.assertEqual(replay(data, "raw", 2)["exact_panels"], 6)

    def test_rejects_missing_recipe_and_incorrect_receipt(self):
        for field in ("targets", "row", "best"):
            r = self.record()
            if field == "best":
                r["best"][2] = 5
            elif field == "row":
                r["receipts"]["2"]["row"]["lr"] = 1
            else:
                r["receipts"]["2"]["targets"] += 1
            with self.assertRaises(ValueError):
                table(r)

    def test_excludes_both_calibration_works(self):
        data = {i: table(self.record()) for i in range(3)}
        data[0][1]["averaged"] = (1, 0, 5, 1)
        a = replay(data, "averaged", 1)
        self.assertEqual(a["heldout_choices"], 3)
        self.assertEqual(a["same_checkpoint"], 0)
