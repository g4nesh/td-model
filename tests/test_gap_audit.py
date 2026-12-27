from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import gap_stress_gate, gap_supported
from scripts.gap_audit import verify_resume, warmups, stamp, inventory
from scripts.gap_stress_collect import design
from scripts.gap_gate import rank_all
from tdmodel import gap_pairs
from tdmodel.trajectory_collect import file_sha

REPORT = Path("reports/gap-match-2026-12-27")


def test_prior_predictions_recover_identically_and_control_mask():
    issued = json.loads((REPORT/"issued.json").read_text())
    model = json.loads((REPORT/"fitted.json").read_text())["model"]
    result = gap_stress_gate.forecast(issued["inputs"],model)
    assert result["forecasts"] == issued["forecasts"]
    assert result["previous_curves"] == issued["previous_curves"]
    amended = gap_supported.forecast(issued["inputs"],model)
    assert amended["forecasts"] == {m:v for m,v in result["forecasts"].items() if m != "previous_blend"}
    assert amended["previous_curves"] == {}
    gate = json.loads((REPORT/"gate.json").read_text())
    assert rank_all(issued, gate["scores"]) == gate["rankings"]


def test_stress_design_units():
    panels, rows = design()
    rankings = dict(primary=panels, llm={p: ids[::-1] for p,ids in panels.items()})
    truth = {i:1+ord(i[-1])*.01 for i in rows}
    report = gap_pairs.analyze(panels,rows,rankings,truth,truth,reuse=True)
    assert report["design"]["cells"] == 8
    assert report["methods"]["primary"]["paired"]["wins"] == 16
    assert not report["primary"]["formal_pilot_win"]["applicable"]
    assert report["methods"]["primary"]["bootstrap"]["percentile_95"] == pytest.approx([-.03,-.03])
    with pytest.raises(ValueError):
        gap_pairs.analyze(panels,rows,rankings,truth,truth)
    rows["S000a"]["train_bytes"] = 900
    with pytest.raises(ValueError):
        gap_pairs.analyze(panels,rows,rankings,truth,truth,reuse=True)


def test_timing_and_manifest(tmp_path):
    with pytest.raises(ValueError):
        stamp("2026-12-20T23:00:00")
    root = tmp_path/"runs"
    root.mkdir()
    a = root/"a.log"
    a.write_text("A")
    manifest = tmp_path/"pod-files.sha256"
    line = f"{file_sha(a)}  {a}\n"
    manifest.write_text(line)
    assert inventory(root,tmp_path) == {a:file_sha(a)}
    manifest.write_text(2*line)
    with pytest.raises(ValueError):
        inventory(root,tmp_path)
    manifest.write_text(line)
    a.write_text("B")
    with pytest.raises(ValueError):
        inventory(root,tmp_path)


def test_warmups_and_prefix_integrity():
    rec = dict(train=[4.,3.], validation=[4.,3.1], telemetry=[1], data={}, row={"lr":.001},
               parent_sha256=None, checkpoint_sha256="parent")
    b = deepcopy(rec)
    b.update(checkpoint_sha256="final",parent_sha256="parent")
    verify_resume(rec,b)
    assert warmups({"panel":["a","b"]},dict(a=rec,b=b)) == [["a","b"]]
    for key in ("train","validation","telemetry"):
        edited = deepcopy(b)
        edited[key][0] += 1
        with pytest.raises(ValueError):
            verify_resume(rec,edited)
        with pytest.raises(ValueError):
            warmups({"panel":["a","b"]},dict(a=rec,b=edited))
    b.update(parent_sha256="wrong")
    with pytest.raises(ValueError):
        verify_resume(rec,b)


def test_estimate_diagnostics():
    from scripts.gap_diagnostics import assess_copy
    inputs = {"first":{"validation":[5.55,2.22,1.85,1.4,1.34]}}
    r = {"response":"[5.5500, 2.2200, 1.8500, 1.4000]", "query":{"ids":["first"]}}
    assert assess_copy(r, inputs)["all_close"]
    r["response"]="[5.5500, 2.2200, 1.8500, 1.5000]"
    result=assess_copy(r,inputs)
    assert result["first_close"] and not result["all_close"]
    r["response"]="[1.2]"
    with pytest.raises(ValueError):
        assess_copy(r,inputs)
