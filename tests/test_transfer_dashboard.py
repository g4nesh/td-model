import copy
from html.parser import HTMLParser
import json
import re
import shutil
import subprocess

import pytest

from scripts.transfer_dashboard import render, main
from tdmodel.transfer_metrics import evaluate


def fixture():
    panels = {p: [p+"1", p+"2"] for p in "ABCD"}
    truth = {rid: [5-i*.14+(j*.05 if i>4 else 0) for i in range(21)]
             for members in panels.values() for j, rid in enumerate(members)}
    issued = dict(panels=panels, visible={rid: dict(loss=y[:5], lr=.001, schedule="cosine", steps=16000) for rid,y in truth.items()},
                  predictions={"blend_half": {rid: [v+.02 for v in y[5:]] for rid,y in truth.items()}},
                  prefix={"secret-path": "omitted"})
    choices = {"full": panels, "uncertain2": {p: [ids[1]] for p,ids in panels.items()},
               "qwen_all": {p: [ids[0]] for p,ids in panels.items()}}
    costs = {policy: {p: dict(updates=100, gpu_s=1000 if policy=="full" else 700,
             input_tokens=40 if policy=="qwen_all" else 10,output_tokens=4,training_tokens=51200) for p in panels} for policy in choices}
    scores = evaluate(panels, {r:y[-1] for r,y in truth.items()}, choices, costs)
    dense = {r:y[-1]+.01 for r,y in truth.items()}
    llm = {"qwen_all": {r:[y[-1]+.1,y[-1]-.1] for r,y in truth.items()},
           "qwen_short": {ids[0]:[2.1,2.2] for ids in panels.values()}}
    return issued, truth, scores, dense, llm


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external = []
        self.ids = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if "src" in attrs or tag=="link":
            self.external.append((tag,attrs))


def test_render_offline_smoke_and_payload(tmp_path):
    args = fixture()
    before = copy.deepcopy(args)
    page = render(*args)
    (tmp_path/"synthetic-dashboard.html").write_text(page)
    assert args == before
    parser = Assets(); parser.feed(page)
    assert not parser.external
    assert len(parser.ids) == len(set(parser.ids))
    data = json.loads(re.search(r'<script id="report-data" type="application/json">(.*?)</script>',page,re.S).group(1))
    assert set(data["runs"]) == set(args[1])
    assert data["policies"]["uncertain2"]["macro"]["quality"]["best_regret_nats"] == pytest.approx(.05)
    assert "secret-path" not in page
    assert "live primary" in page and "ranking" in page.lower()
    assert "endpoint only" in page and "The test split stays reserved" in page
    assert "Pool searches include proposal cost" in page


def test_untrusted_names_cannot_escape_data_script():
    args = fixture()
    bad = '</script><img src=x onerror=alert(1)>'
    args[0]["predictions"][bad] = args[0]["predictions"].pop("blend_half")
    page = render(*args)
    assert bad not in page
    assert '\\u003c/script\\u003e' in page
    assert page.count("</script>") == 2


@pytest.mark.parametrize("change", ["missing_truth", "wrong_prefix", "short_prediction", "wrong_regret", "partial_dense", "nan"])
def test_bad_inputs_fail_explicitly(change):
    args = list(fixture())
    if change=="missing_truth": args[1].pop("A1")
    if change=="wrong_prefix": args[0]["visible"]["A1"]["loss"][0] += .1
    if change=="short_prediction": args[0]["predictions"]["blend_half"]["A1"].pop()
    if change=="wrong_regret": args[2]["policies"]["uncertain2"]["per_panel"]["A"]["quality"]["best_regret_nats"] += 1
    if change=="partial_dense": args[3].pop("A1")
    if change=="nan": args[4]["qwen_all"]["A1"][0] = float("nan")
    with pytest.raises(ValueError): render(*args)


def test_no_dense_audit_is_allowed():
    args = list(fixture()); args[3] = {}
    assert "Dense audit not supplied" in render(*args)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node optional for JS syntax and score checks")
def test_javascript_parses_and_weight_null_semantics(tmp_path):
    page = render(*fixture())
    code = page.split('<script>')[1].split('</script>')[0]
    path = tmp_path/"dashboard.js"; path.write_text(code)
    subprocess.run(["node","--check",str(path)],check=True,capture_output=True)
    helper = code.split("function scoreValue",1)[1].split("function label",1)[0]
    checks = '''
const c={regret:2,gpu_s:.5,llm_tokens:null};
if(scoreValue(c,{regret:.6,gpu_s:.4,llm_tokens:0})!==1.4)throw Error('weighted score');
if(scoreValue(c,{regret:.6,gpu_s:.3,llm_tokens:.1})!==null)throw Error('null dropped');
if(scoreValue(c,{regret:0,gpu_s:0,llm_tokens:0})!==null)throw Error('zero weights');
'''
    subprocess.run(["node","-e","function scoreValue"+helper+checks],check=True,capture_output=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node optional for offline page bootstrap")
def test_full_javascript_bootstrap_with_synthetic_dom(tmp_path):
    page = render(*fixture())
    payload = re.search(r'<script id="report-data" type="application/json">(.*?)</script>',page,re.S).group(1)
    code = page.split('<script>')[1].split('</script>')[0]
    # Exercise actual page initialization and updates, without a browser/network.
    harness = r'''
class Element {
  constructor(id){this.id=id;this.value='';this.textContent='';this.content='';}
  set innerHTML(v){this.content=v;if(['panel','run','method'].includes(this.id))this.value=(v.match(/value="([^"]*)"/)||[])[1]||'';}
  get innerHTML(){return this.content;}
  addEventListener(){}
}
const elements={};
const document={getElementById:id=>elements[id]||(elements[id]=new Element(id)),addEventListener(){}};
document.getElementById('report-data').textContent=PAYLOAD;
for(const [id,value] of [['qualityWeight','60'],['gpuWeight','30'],['tokenWeight','10']])document.getElementById(id).value=value;
'''.replace("PAYLOAD",json.dumps(payload))
    checks = r'''
if(!document.getElementById('ranking').innerHTML.includes('uncertain2'))throw Error('no rankings');
if(!document.getElementById('trajectory').innerHTML.includes('polyline'))throw Error('no curve');
if(!document.getElementById('tokenbars').innerHTML.includes('ranking only 120'))throw Error('token decomposition');
document.getElementById('method').value='llm:qwen_short';document.getElementById('run').value='A2';plot();
if(!document.getElementById('chartSummary').textContent.includes('did not query'))throw Error('missing LLM falsely filled');
for(const id of ['qualityWeight','gpuWeight','tokenWeight'])document.getElementById(id).value='0';updateWeights();
if(!document.getElementById('rankSummary').textContent.includes('No defined'))throw Error('zero weights');
'''
    path = tmp_path/"bootstrap.js"; path.write_text(harness+code+checks)
    subprocess.run(["node",str(path)],check=True,capture_output=True)


def test_invalid_shared_proposal_decomposition_is_rejected():
    args = fixture()
    args[2]["policies"]["qwen_all"]["totals"]["input_tokens"] = 0
    with pytest.raises(ValueError, match="shared proposal"):
        render(*args)


def test_cli_exclusive_output(tmp_path):
    values = fixture(); argv = []
    for name,value in zip(("issued","truth","scores","dense","llm"),values):
        path = tmp_path/(name+".json"); path.write_text(json.dumps(value)); argv += ["--"+name,str(path)]
    output = tmp_path/"fake.html"; argv += ["--output",str(output)]
    main(argv)
    assert output.read_text().startswith("<!doctype html>")
    with pytest.raises(FileExistsError): main(argv)
