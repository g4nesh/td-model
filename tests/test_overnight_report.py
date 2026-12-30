"""Generate all tables from the synthetic integration fixture."""
import csv
import json

from scripts import overnight_explorer as explorer, overnight_report as report
from tests.test_overnight_crosscheck import synthetic_run


def test_end_to_end_analysis(tmp_path, monkeypatch):
    target = tmp_path/"report"
    monkeypatch.setattr(report, "ROOT", tmp_path)
    for module in (report, explorer):
        monkeypatch.setattr(module, "OUT", target)
    synthetic_run(tmp_path, monkeypatch)
    (tmp_path/"telemetry.csv").write_text(
        "timestamp, index, utilization.gpu\n2026/12/30 00:01:00.001, 0, 96 %\n"
        "2026/12/30 00:01:15.001, 1, 92 %\n")
    report.run()
    explorer.main()
    with (target/"claims.csv").open() as stream:
        claims = list(csv.DictReader(stream))
    assert len(claims) == 10
    assert sum(r["task"] == "flex" for r in claims) == 6
    assert json.loads((target/"compute.json").read_text())["study_window_seconds"] == 15
    assert "PAYLOAD" not in (target/"explorer.html").read_text()
    amort = report.amortization(dict(compute=dict(development=dict(device_seconds=24, train_targets=96)),
                                     cv_seconds=3), dict(total_s=2, total_targets=2),
                                dict(total_s=6, total_targets=4))
    assert amort["time"]["break_even"] == 8 and amort["time"]["half_cost"] == 30
    assert amort["targets"]["half_cost"] is None
