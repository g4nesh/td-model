import unittest
from scripts import check_matched as check, matched_report
from tests.test_matched_report import ledger


class IndependentCostTests(unittest.TestCase):
    def test_variable_pair_floor_is_more_optimistic(self):
        rows = [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]] * 12
        self.assertEqual(check.minimum_targets(rows, 2), dict(per_work=72, constant=168, indices=[0, 1]))
        self.assertEqual(check.minimum_targets(rows, 1), dict(per_work=24, constant=84, indices=[0]))
        with self.assertRaises(ValueError):
            check.minimum_targets(rows[1:], 2)

    def test_independent_csv_math_checks_strict_decision_and_tampering(self):
        rows, charges = ledger()
        report = matched_report.summarize(rows, charges)
        fees = {(r["model"],r["rep"]):r for r in charges}
        table = {(r["dataset"],r["model"],r["rep"],r["name"]):r for r in rows}
        self.assertTrue(check.contrasts(report, table, fees))
        for r in rows:
            if r["name"] == "matched2" and r["model"] == "s640":
                r["test_loss"] += 0.002
        report = matched_report.summarize(rows, charges)
        self.assertFalse(check.contrasts(report, table, fees))
        report["primary_pass_zero"] = True
        with self.assertRaises(ValueError):
            check.contrasts(report, table, fees)

    def test_verify_typed_csv_digest(self):
        import csv
        import json
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        rows, charges = ledger()
        rates = [0.0002, 0.00055, 0.00075, 0.0026, 0.00175, 0.0031]
        for r in rows:
            r["choice"] = 4
            r["seconds"] = float(r["seconds"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [{k:r[k] for k in ("dataset", "model", "rep", "seed", "gpu")}
                     for r in rows if r["name"] == "matched2"]
            frozen = root/"matched-freeze.json"
            frozen.write_text(json.dumps(dict(confirmation=cases, rates=rates)))
            csv_path = root/"matched-searches.csv"
            with csv_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=matched_report.FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            verified = root/"verified.json"
            verified.write_text(json.dumps(dict(ledger=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())))
            fees = dict(failed_attempts=[], requires_cost_reconciliation=False, calibration_cost=charges,
                        charged_policies=list(check.LEARNED), verified=check.digest(verified),
                        freeze=check.digest(frozen),
                        total={k:sum(r[k] for r in rows+charges) for k in check.COSTS})
            (root/"matched.json").write_text(json.dumps(fees))
            with patch.object(check, "LOCK", check.digest(frozen)):
                self.assertEqual(len(check.load(root)[1]), 960)
                csv_path.write_text(csv_path.read_text().replace("6.0,", "6.1,", 1))
                with self.assertRaises(ValueError):
                    check.load(root)
