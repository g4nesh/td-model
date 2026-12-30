"""Synthetic standalone export checks with hand-computable costs."""
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import stdev
import tempfile
import unittest

from scripts import check_direct_costs as check


def fixture(folder, study):
    name, refs, others = check.DESIGNS[study]
    methods, rows = {}, []
    for method in (name, *refs, *sorted(others)):
        fee = study == "cold" and method in ("paired","single")
        s = 10 if method in refs else 4
        methods[method] = dict(seconds=s, targets=s*100, test_loss=1., vs={})
        for i in range(24):
            for rep in range(3):
                raw = s - int(fee)
                rows.append(dict(dataset=f"work{i}", rep=rep, name=method, seed=3*i+rep,
                                 seconds=raw, targets=100*raw, test_loss=1.))
    for ref in refs:
        methods[name]["vs"][ref] = dict(test_delta=0., test_upper=0., pass_loss=True, zero_margin=True,
            seconds_saving=.6, targets_saving=.6, seconds_half_upper=-1., targets_half_upper=-100.,
            pass_seconds=True, pass_targets=True, pass_all=True)
    report = dict(works=24, seeds_per_work=3, primary=name, methods=methods, primary_pass=True,
                  margin=.005, one_sided_alpha=.05, reference=refs[0], references=list(refs))
    if study == "cold":
        report["calibration_cost"] = report["overhead"] = [
            dict(rep=i,seconds=24,targets=2400,eval_targets=300) for i in range(3)]
    with (folder/f"{study}-searches.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (folder/f"{study}.json").write_text(json.dumps(report))
    return rows,report


class DirectAudit(unittest.TestCase):
    def test_both_and_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for study in ("retained", "cold"):
                _, report = fixture(folder,study)
                result = check.audit(folder,study)
                self.assertTrue(result["primary_pass"])
                for ref in report["references"]:
                    c = result["vs"][ref]
                    self.assertAlmostEqual(c["seconds_ratio_upper"], .4)
                    self.assertAlmostEqual(c["targets_ratio_upper"], .4)
                    self.assertEqual(c["half_cost_no_loss_fraction"], 1.)

    def test_bad_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            data, report = fixture(Path(d),"cold")
            for bad in (data[:-1], data+[data[0]], data[1:]+[dict(data[0],seed=1200)],
                        data[1:]+[dict(data[0],seconds=float("nan"))]):
                with self.assertRaises(ValueError):
                    check.panel(bad,set(report["methods"]),{i:{} for i in range(3)})

    def test_disagreeing_gate(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            _, report = fixture(folder,"retained")
            report["methods"]["probe3pat"]["vs"]["wide6"]["pass_loss"] = False
            (folder/"retained.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,"pass_loss"):
                check.audit(folder,"retained")

    def test_ratio_bound(self):
        a, b = [2.,6.]*12, [10.]*24
        self.assertAlmostEqual(check.ratio_upper(a,b), (4+check.T*stdev(a)/sqrt(24))/10)
        self.assertAlmostEqual(check.ratio_upper(a,[3*x for x in a]),1/3)
        self.assertIsNone(check.ratio_upper(a,[1.]*23+[1000.]))
