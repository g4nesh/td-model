"""Synthetic sealed campaigns, generated without training or private inputs."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import check_firstjob as verify, firstjob_queue as queue, firstjob_report as report


def fixture(root, out, stress):
    lock = queue.contract("f"*40)
    queue.save(root/"freeze.json", lock)
    frozen = verify.digest(root/"freeze.json")
    queue.save(root/"selectors.json", dict(frozen=frozen, rule="first_validation_winner",
                                           campaigns=["main", "stress"]))
    queue.save(root/"started.json", {"start": 0})
    for gpu in (0, 1):
        for opt in ("adam", "adamw"):
            queue.save(root/f"profile/g768-{gpu}-{opt}.json", {})
    books = {b["dataset"]: b for b in verify.read(verify.CATALOG)["datasets"]}
    rows = []
    for c in lock["main"]+lock["stress"][:stress]:
        label, g, j = c["campaign"], c["gpu"], c["ordinal"]
        book = books[c["dataset"]]
        test = book["split_files"]["test"]
        data = dict(train=book["prefix_sha256"][str(c["train_bytes"])],
                    validation=book["split_files"]["validation"]["sha256"])
        selected = 2 if label == "main" else 4
        for name in c["order"]:
            fits, extra = {}, {}
            for i in queue.plan(name, selected if j else None):
                recipe = queue.base.row(c, i)
                n = 3 if i == selected else 5
                grid = list(range(0, 80*n+1, 80))
                fits[str(i)] = dict(row=recipe, data_sha256=data, grid=grid, updates=n*80, parameters=71253504,
                                    elapsed_s=1., runtime=dict(gpu=str(g), backend="cuda"),
                                    telemetry=[dict(step=x) for x in grid[1:]], train=[1.]*(n+1),
                                    validation=[.1]+[11., 10., 9., 10., 10.][-n:],
                                    targets=n*163840, eval_targets=(n+1)*16384)
                for k in range(2, n+1):
                    for w in range(2, min(k, 3)+1):
                        extra[f"{i}-{5*k}-{w}"] = 1.+abs(i-selected)
            # Every averaged score ties within a recipe. Earliest step and short window win.
            i = {"default": 2, "fixed2": 0 if label == "main" else 5}.get(name, selected)
            loss, weights = 1.+abs(i-selected), f"{c['seed']*10+i:064x}"
            pick, score, clock = [root/d/c["key"]/(name+".json") for d in ("picks", "scores", "timing")]
            start = len(rows)*40+10
            seconds = float(sum(len(r["telemetry"]) for r in fits.values()))
            queue.save(pick, dict(name=name, key=c["key"], dataset=c["dataset"], receipts=fits, extra=extra,
                                  best=[loss,i,10,2], weights=weights, start=start+.1, locked=start+.2,
                                  selector=verify.digest(root/"selectors.json"), binding=frozen))
            route, fee = None, 0.
            if name == "pilot":
                path = root/f"{label}-route.json"
                if not j:
                    queue.save(path, dict(frozen=frozen, pick=verify.digest(pick), choice=i, locked=start+.25))
                route, fee = verify.digest(path), .05
            queue.save(score, dict(pick=verify.digest(pick), test_sha=test["sha256"], loss=loss+.5,
                                   seconds=seconds-.3, end=start+seconds-.2))
            queue.save(clock, dict(start=start, end=start+seconds, seconds=seconds, score=verify.digest(score),
                                   route=route, routing_s=fee))
            evals = sum(r["eval_targets"] for r in fits.values())+16384*(len(extra)+1)+64*((test["bytes"]-1)//64)
            rows.append(dict(campaign=label, ordinal=j, dataset=c["dataset"], name=name, seed=c["seed"],
                             gpu=g, seconds=seconds, routing_s=fee, targets=sum(r["targets"] for r in fits.values()),
                             eval_targets=evals, test_loss=loss+.5, choice=i, pct=10, window=2,
                             lr=lock["rates"][i], fits=len(fits), weights=weights, validation=loss))
    queue.save(root/"completion.json", dict(stress=stress, admissions=list(range(stress//2)), elapsed=6200, end=6200))
    queue.save(root/"sealed.json", dict(files={str(p.relative_to(root)):verify.digest(p)
                                               for p in root.rglob("*.json")}))
    queue.save(root/"verified.json", dict(sealed=verify.digest(root/"sealed.json"),
                                         ledger=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()))
    (root/"telemetry.csv").write_text("2026/12/31 00:00:00.100, 0, 88 %\n2026/12/31 00:00:15.100, 1, 90 %\n")
    with patch.object(queue, "audit", return_value=rows), patch.object(queue, "ROOT", root), \
            patch.object(report, "OUT", out), patch("builtins.print"):
        report.run()
    return frozen


class CheckFirstJob(unittest.TestCase):
    def test_full_and_partial_campaigns(self):
        for count in (0, 2, 12):
            with self.subTest(stress=count), TemporaryDirectory() as d:
                root, out = Path(d)/"run", Path(d)/"report"
                with patch.object(verify, "LOCK", fixture(root, out, count)):
                    result = verify.verify(root, out)
                self.assertEqual(result["checked_rows"], (24+count)*4)
                self.assertTrue(result["primary_pass_zero"])
                main = result["campaigns"]["main"]
                self.assertEqual(main["vs"]["default"]["same_weights"], 24)
                self.assertFalse(main["vs"]["default"]["pass_zero"])
                pilot = main["methods"]["pilot"]
                self.assertEqual(pilot["fits"], 29)
                parts = pilot["evaluation_breakdown"]
                self.assertEqual(parts["raw"], (24*4+5*6)*16384)
                self.assertEqual(parts["averaged"], (24*3+5*7)*16384)
                self.assertEqual(parts["winner_recheck"], 24*16384)
                self.assertEqual(sum(parts.values())+pilot["targets"], pilot["all_targets"])
                if count == 2:
                    stress = result["campaigns"]["stress"]
                    self.assertEqual(stress["status"], "partial")
                    self.assertFalse(stress["passes_both_references"])
                    self.assertEqual(stress["pilot"]["choice"], 4)

    def test_mismatches(self):
        with TemporaryDirectory() as d:
            root, out = Path(d)/"run", Path(d)/"report"
            with patch.object(verify, "LOCK", fixture(root, out, 2)):
                table = out/"firstjob-searches.csv"
                raw = table.read_bytes()
                table.write_bytes(raw.replace(b"pilot", b"default", 1))
                with self.assertRaisesRegex(ValueError, "CSV"):
                    verify.verify(root, out)
                table.write_bytes(raw)
                report_path = out/"firstjob.json"
                obj = verify.read(report_path)
                obj["campaigns"]["main"]["methods"]["pilot"]["vs"]["wide6"]["same_weights"] = 0
                report_path.write_text(json.dumps(obj))
                with self.assertRaisesRegex(ValueError, "Aggregate"):
                    verify.verify(root, out)
                p = next((root/"timing").rglob("*.json"))
                p.write_bytes(p.read_bytes()+b" ")
                with self.assertRaisesRegex(ValueError, "changed receipt"):
                    verify.verify(root, out)

    def test_replay_rejects_wrong_tie_break_and_unpaid_probes(self):
        with TemporaryDirectory() as d:
            root = Path(d)/"run"
            fixture(root, Path(d)/"report", 0)
            lock = verify.read(root/"freeze.json")
            case = lock["main"][0]
            book = verify.read(verify.CATALOG)["datasets"][0]
            pick = verify.read(root/"picks"/case["key"]/"default.json")
            args = (pick, [2], case, book, lock["rates"], {})
            pick["best"][2] = 15
            with self.assertRaisesRegex(ValueError, "selection"):
                verify.candidates(*args)
            pick["best"][2] = 10
            fit = pick["receipts"]["2"]
            fit["eval_targets"] -= 8192
            with self.assertRaisesRegex(ValueError, "probe mismatch"):
                verify.candidates(*args)
            fit["eval_targets"] += 8192
            del pick["extra"]["2-15-3"]
            with self.assertRaisesRegex(ValueError, "Missing averaged"):
                verify.candidates(*args)
