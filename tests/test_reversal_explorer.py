"""Synthetic-only replay, provenance checks and an optional offline JS smoke test."""
import json
import re
import shutil
import subprocess

import pytest

from scripts import reversal_explorer as explorer
from tdmodel.trajectory_collect import file_sha, write_json
from tests.test_reversal_score import fixture


@pytest.fixture
def report(tmp_path):
    plan, gate, curves = fixture()
    for name in explorer.POLICIES:
        gate["rankings"].setdefault(name, plan["panels"])
    write_json(tmp_path/"plan.json", plan)
    gate["plan"] = file_sha(tmp_path/"plan.json")
    prefix, gaps = {}, {}
    for rid, t in curves.items():
        prefix[rid] = dict(plan["rows"][rid], train=t["train"][:5], validation=t["validation"][:5])
        gaps[rid] = dict(gap_ratio=1.4, gap_ridge_no_speed=1.3)
    issued = dict(plan=gate["plan"], panels=plan["panels"], inputs=prefix,
                  gaps=gaps, predictions=gate["predictions"])
    write_json(tmp_path/"issued.json", issued)
    gate["issued"] = file_sha(tmp_path/"issued.json")
    write_json(tmp_path/"gate.json", gate)
    write_json(tmp_path/"trajectories.json", curves)
    write_json(tmp_path/"scores.json", explorer.score(plan, gate, curves))
    return tmp_path


def test_complete_offline_replay(report):
    explorer.main([str(report)])
    html = (report/"explorer.html").read_text()
    data = json.loads(re.search(r'application/json">(.*?)</script>', html).group(1))
    assert len(data["labels"]) == 32 and len(data["runs"]) == 128 and len(data["ranking"]) == 19
    assert data["summary"]["k1"]["early"] == [0, .5]
    assert data["summary"]["k2"]["early"] == [32, 0.]
    assert data["runs"]["R000a"]["forecasts"]["gap_ratio"] == {"validation": 1.4}
    assert "llm" not in data["runs"]["R000a"]["forecasts"]
    assert "https://" not in html and "fetch(" not in html and "<script src" not in html


@pytest.mark.parametrize("name", ["issued", "trajectories", "scores"])
def test_mixed_reports_rejected_before_writing(report, name):
    path = report/(name+".json")
    value = json.loads(path.read_text())
    if name == "issued":
        value["inputs"]["R000a"]["train"][0] += .1
    elif name == "trajectories":
        value["R000a"]["train"][0] += .1
    else:
        value["k1"]["early"]["retained"] += 1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        explorer.main([str(report)])
    assert not (report/"explorer.html").exists()


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js unavailable for optional JS smoke test")
def test_inline_controls_switch_policy_budget_and_rate(report):
    explorer.main([str(report)])
    html = (report/"explorer.html").read_text()
    js = html.split("<script>")[1].split("</script>")[0]
    data = re.search(r'application/json">(.*?)</script>', html).group(1)
    bootstrap = """
const assert=require("node:assert/strict");
const nodes={};
function Option(label,value){ this.value=value; }
const window={addEventListener(){}}, document={getElementById(id){
  return nodes[id]??={clientWidth:326,clientHeight:220,value:"",
    add(o){this.value ||= o.value}, buttons:Array.from({length:4},()=>({focus(){}})),
    querySelectorAll(){return this.buttons}};
}};
for(const [id,v] of Object.entries({budget:"1",range:"2",cursor:"20"}))document.getElementById(id).value=v;
document.getElementById("evidence").textContent = """ + json.dumps(data) + ";\n"
    checks = r"""
assert.equal(focusId, "R000b");
$("policy").value="early"; $("policy").onchange();
assert.equal(focusId, "R000a"); assert.match($("metrics").innerHTML,/0\.5000/);
assert.match($("explain").textContent,/meets the overfitting criterion/);
$("budget").value="2"; $("budget").onchange();
assert.equal(focusId, "R000b");
$("menu").value="R151"; $("menu").onchange();
assert.equal(focusId, "R151b");
for(const name in D.policies){
 $("policy").value=name; $("policy").onchange();
 assert.doesNotMatch($("plot").innerHTML+$("ranking").innerHTML,/NaN|undefined|Infinity/);
}
$("policy").value="llm"; $("policy").onchange(); assert.equal($("marker").hidden,true);
$("policy").value="fusion75_gap_ratio"; $("policy").onchange();
assert.equal(forecast.validation,1.4);
$("ranking").buttons[2].onclick(); assert.equal(focusId,"R151c");
$("cursor").value="4"; $("cursor").oninput(); assert.match($("point").innerHTML,/20%/);
"""
    subprocess.run(["node"], input=bootstrap + js + checks, text=True, check=True)
