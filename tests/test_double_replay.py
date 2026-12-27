"""Synthetic receipt and rendering tests; no real outcomes are opened."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.double_replay import GRID, QUERIES, digest, load_payload, run


def fixture(root):
    long, analysis = root/"long", root/"analysis"
    for path in (long/"targets", long/"locks", analysis):
        path.mkdir(parents=True)
    def write(path, value):
        blob = (json.dumps(value, sort_keys=True)+"\n").encode()
        path.write_bytes(blob)
        return digest(blob)
    live, few = ["hybrid_primary", "doubled_lr_clock"], ["few_curve"]
    targets = [dict(run_id=f"r{i}-{a}-{s}", architecture=a, cell=a, steps=3200, lr=lr, wd=.075, seed=100+i, schedule=s)
               for i, lr in enumerate((.0004, .0008, .0014, .0021)) for a in ("gru", "lstm", "tcn") for s in ("flat", "cosine")]
    plan = dict(targets=targets, parent_lock="parent", methods=live, grid=GRID, prefix_steps=GRID[:5], query_steps=QUERIES, cutoff=640)
    plan_sha = write(long/"plan.json", plan)
    summary = dict(status="passed", audit=dict(status="passed"), population=dict(horizon=3200, cutoff=640, query_steps=QUERIES,
                   live_methods=live, exploratory_few_methods=few, runs=24, runs_per_architecture=8),
                   provenance=dict(long_plan_sha256=plan_sha, parent_lock_sha256="parent", target_sha256={}, prefix_sha256={}), methods_by_scope={})
    records = []
    for binding in targets:
        rid = binding["run_id"]
        row = dict(binding, loss=[4.-.05*i for i in range(21)], state=[{}]*4, status="completed", plan_sha256=plan_sha, model_lock="parent",
                   checkpoints={"640": "checkpoint"}, started_utc="2026-01-01T00:00:00+00:00", completed_utc="2026-01-01T00:03:00+00:00")
        predictions = {m: [v+offset for v in row["loss"][5:]] for m, offset in zip(live+few, (.1, .2, .05))}
        receipt = dict(run_id=rid, cutoff=640, model_lock="parent", checkpoint="checkpoint", issued_utc="2026-01-01T00:01:00+00:00",
                       visible={k: row[k][:5] if k == "loss" else row[k] for k in ("architecture", "lr", "schedule", "loss", "state")},
                       forecasts={m: predictions[m] for m in live})
        sha = write(long/"locks"/(rid+"-640.json"), receipt)
        summary["provenance"]["prefix_sha256"][rid] = sha
        row["seal"] = dict(sha256=sha, resume_utc="2026-01-01T00:02:00+00:00")
        summary["provenance"]["target_sha256"][rid] = write(long/"targets"/(rid+".json"), row)
        for method in live+few:
            records.append(dict(run_id=rid, architecture=row["architecture"], schedule=row["schedule"], lr=row["lr"], seed=row["seed"],
                                cutoff=640, method=method, role="sealed_live" if method in live else "exploratory_few_shot", prediction=predictions[method]))
    for a in ("gru", "lstm", "tcn"):
        summary["methods_by_scope"][a] = {m: {"all": dict(trajectory_mae=e, endpoint_mae=e)} for m, e in zip(live+few, (.1, .2, .05))}
    blob = ("\n".join(json.dumps(r) for r in records)+"\n").encode()
    (analysis/"double-predictions.jsonl").write_bytes(blob)
    summary["provenance"]["double_predictions_sha256"] = digest(blob)
    write(analysis/"double.json", summary)
    return long, analysis


class DoubleReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.long, self.analysis = fixture(self.root)

    def test_receipts_aggregates_and_html(self):
        payload = load_payload(self.long, self.analysis)
        self.assertEqual(len(payload["rows"]), 24)
        self.assertEqual(payload["queries"], QUERIES)
        self.assertEqual(payload["rows"][0]["architecture"], "gru")
        out = run(self.long, self.analysis, self.root/"report")
        html = out.read_text()
        self.assertIn("640 · forecast locked", html)
        self.assertIn("Retrospective · extra same-architecture donors", html)
        self.assertIn("Math.expm1", html)
        self.assertNotIn("__PAYLOAD__", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("<script src=", html)
        with self.assertRaisesRegex(ValueError, "already exists"):
            run(self.long, self.analysis, self.root/"report")

    def change_summary(self, function):
        path = self.analysis/"double.json"
        data = json.loads(path.read_text())
        function(data)
        path.write_text(json.dumps(data))

    def test_failed_audit_and_aggregate_mismatch(self):
        self.change_summary(lambda x: x["audit"].update(status="failed"))
        with self.assertRaisesRegex(ValueError, "Passed double audit"):
            load_payload(self.long, self.analysis)
        self.change_summary(lambda x: x["audit"].update(status="passed"))
        self.change_summary(lambda x: x["methods_by_scope"]["gru"]["hybrid_primary"]["all"].update(endpoint_mae=.9))
        with self.assertRaisesRegex(ValueError, "Aggregate MAE"):
            load_payload(self.long, self.analysis)

    def test_tampered_prediction_hash(self):
        path = self.analysis/"double-predictions.jsonl"
        path.write_text(path.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "Predictions hash"):
            load_payload(self.long, self.analysis)

    def test_rebound_prediction_must_match_sealed_receipt(self):
        path = self.analysis/"double-predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["prediction"][0] += .2
        blob = ("\n".join(json.dumps(r) for r in rows)+"\n").encode()
        path.write_bytes(blob)
        self.change_summary(lambda x: x["provenance"].update(double_predictions_sha256=digest(blob)))
        with self.assertRaisesRegex(ValueError, "Sealed prediction"):
            load_payload(self.long, self.analysis)

    def test_target_hash_and_duplicate_records(self):
        target = next((self.long/"targets").glob("*.json"))
        original = target.read_bytes()
        target.write_bytes(original+b" ")
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            load_payload(self.long, self.analysis)
        target.write_bytes(original)
        path = self.analysis/"double-predictions.jsonl"
        blob = path.read_bytes()+path.read_bytes().splitlines()[0]+b"\n"
        path.write_bytes(blob)
        self.change_summary(lambda x: x["provenance"].update(double_predictions_sha256=digest(blob)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_payload(self.long, self.analysis)

    def test_rebound_late_receipt_is_rejected(self):
        path = next((self.long/"locks").glob("*.json"))
        receipt = json.loads(path.read_text())
        receipt["issued_utc"] = "2026-01-01T00:02:30+00:00"
        blob = json.dumps(receipt).encode()
        path.write_bytes(blob)
        rid = receipt["run_id"]
        target = self.long/"targets"/(rid+".json")
        row = json.loads(target.read_text())
        row["seal"]["sha256"] = digest(blob)
        target.write_text(json.dumps(row))
        self.change_summary(lambda x: x["provenance"]["prefix_sha256"].update({rid: digest(blob)}))
        self.change_summary(lambda x: x["provenance"]["target_sha256"].update({rid: digest(target.read_bytes())}))
        with self.assertRaisesRegex(ValueError, "ordering"):
            load_payload(self.long, self.analysis)


if __name__ == "__main__":
    unittest.main()
