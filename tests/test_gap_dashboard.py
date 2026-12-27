from copy import deepcopy
from html.parser import HTMLParser
from itertools import product
import json
import shutil
import subprocess

import pytest

from scripts import gap_dashboard as dashboard


def fixture(reuse=False):
    d={key:{} for key in dashboard.FIELDS}
    methods=("primary","llm","gap_ensemble","fusion50_gap_masked")
    d["rankings"]={m:{} for m in methods}
    d["forecasts"]={m:{} for m in ("gap_ensemble","validation_only")}
    grid=product(("causal_mixer","ema_ssm"),("war","lesmis"),(128,) if reuse else (128,192),
                 (3200,) if reuse else (4800,9600),(65536,524288) if reuse else (3000000,))
    for j,(arch,book,width,steps,train_bytes) in enumerate(grid):
        for seed in (0,1):
            panel=f"{'S' if reuse else 'G'}{j:02d}{seed}";ids=[panel+c for c in "abcd"]
            d["panels"][panel]=ids
            for k,rid in enumerate(ids):
                d["rows"][rid]=dict(run_id=rid,architecture=arch,dataset=book,width=width,steps=steps,
                    parameters=350000,train_bytes=train_bytes,seed=380000+2*j+seed,
                    lr=(.00167,.00260,.00410,.00640)[k] if reuse else (.0007,.0021)[k//2],
                    schedule="cosine" if reuse else ("flat","cosine")[k%2])
                val=[4-.05*q+.015*k+.005*j+.002*seed for q in range(21)]
                train=[v-.01*q for q,v in enumerate(val)]
                d["validation"][rid]=val;d["train"][rid]=train;d["dense"][rid]=val[-1]+.002
                d["raw"][rid]=(.1,.5,.3,.1)[k]
                d["forecasts"]["gap_ensemble"][rid]=dict(validation=val[-1]+.01,train=train[-1]+.02,gap=.19)
                d["forecasts"]["validation_only"][rid]=dict(validation=val[-1],train=None,gap=None)
            d["rankings"]["primary"][panel]=ids[:]
            d["rankings"]["llm"][panel]=[ids[1],ids[2],ids[0],ids[3]]
            d["rankings"]["gap_ensemble"][panel]=ids[:]
            d["rankings"]["fusion50_gap_masked"][panel]=list(reversed(ids))
            d["usage"][panel]={a:dict(gpu_s=1.5,input_tokens=200,output_tokens=4) for a in ("raw","advice","design","estimate")}
    return d


def test_complete_cells_input_immutability_and_primary_arithmetic():
    data=fixture();before=deepcopy(data);prepared=dashboard.prepare(data)
    assert data==before and len(prepared["cells"])==16
    result=dashboard.comparison(prepared)
    assert result["mean"]==pytest.approx(-.015)
    assert result["cell_wins"]==16 and result["choices_differ"]==32
    assert len(result["cells"])==16 and all(len(c["deltas"])==2 for c in result["cells"])


def test_secondary_reuse_grid_and_equal_cell_aggregation():
    data=fixture(True);before=deepcopy(data);prepared=dashboard.prepare(data)
    assert data==before and len(prepared["cells"])==8
    assert prepared["study"]==dict(secondary=True,kind="high_reuse",runs=64,panels=16,cells=8,
                                   cell_fields=["architecture","dataset","train_bytes"])
    assert {c["train_bytes"] for c in prepared["cells"]}=={65536,524288}
    result=dashboard.comparison(prepared)
    assert result["mean"]==pytest.approx(-.015)
    assert result["cell_wins"]==8 and result["choices_differ"]==16
    html=dashboard.render(data)
    assert "Secondary high-reuse challenge · offline explorer" in html
    assert "64 runs · 16 seed groups · 8 matched cells" in html
    assert "All 64 endpoints" in html and "128 runs" not in html and "All 128 endpoints" not in html
    assert "Width 128 and duration 3,200 updates are fixed" in html
    assert "architecture, book and training-data size" in html
    assert "__CELL_COUNT__" not in html and "__STUDY_EYEBROW__" not in html


@pytest.mark.parametrize("field,value",[
    ("width",192),("steps",4800),("train_bytes",262144),("schedule","flat"),("lr",.00168),
])
def test_reuse_requires_actual_locked_dimensions_and_recipe(field,value):
    data=fixture(True);data["rows"]["S000a"][field]=value
    with pytest.raises(ValueError):dashboard.prepare(data)


@pytest.mark.parametrize("reuse",[False,True])
def test_full_factorial_grid_required(reuse):
    data=fixture(reuse);prefix="S00" if reuse else "G00"
    for rid,row in data["rows"].items():
        if rid.startswith(prefix):row["dataset"]="third book"
    with pytest.raises(ValueError,match="factorial"):dashboard.prepare(data)


@pytest.mark.parametrize("reuse",[False,True])
def test_k2_loss_ties_use_frozen_rank_order(reuse):
    data=fixture(reuse);panel=next(iter(data["panels"]));a,b,c,d=data["panels"][panel]
    data["validation"][b][-1]=data["validation"][a][-1]
    data["rankings"]["primary"][panel]=[b,a,c,d]
    data["rankings"]["llm"][panel]=[a,b,c,d]
    data["dense"][a]=9.;data["dense"][b]=1.
    result=dashboard.comparison(dashboard.prepare(data),k=2,metric="dense")
    cell=next(c for c in result["cells"] if panel in c["cell"]["panels"])
    assert cell["deltas"][cell["cell"]["panels"].index(panel)]==-8.


def test_dense_never_reranks_k2_finalists():
    data=fixture();panel=next(iter(data["panels"]));a,b,c,_=data["panels"][panel]
    data["dense"][a]=9.;data["dense"][b]=.1;data["dense"][c]=.01
    prepared=dashboard.prepare(data)
    result=dashboard.comparison(prepared,k=2,metric="dense")
    # Primary deploys a by fixed-window NLL; Qwen deploys b. No dense oracle.
    cell=next(c for c in result["cells"] if panel in c["cell"]["panels"])
    assert cell["deltas"][cell["cell"]["panels"].index(panel)]==pytest.approx(8.9)


def test_equal_choices_and_negative_gaps_are_retained():
    data=fixture();data["rankings"]["primary"]=deepcopy(data["rankings"]["llm"])
    for rid in data["rows"]:
        data["forecasts"]["gap_ensemble"][rid]=dict(validation=2.,train=2.1,gap=-.1)
    result=dashboard.comparison(dashboard.prepare(data))
    assert result["mean"]==0 and result["cell_ties"]==16 and result["choices_differ"]==0


@pytest.mark.parametrize("change",[
    lambda d:d["dense"].pop("G000a"),
    lambda d:d["validation"]["G000a"].pop(),
    lambda d:d["validation"]["G000a"].__setitem__(4,float("nan")),
    lambda d:d["train"]["G000a"].__setitem__(3,True),
    lambda d:d["rankings"]["primary"]["G000"].__setitem__(1,"G000a"),
    lambda d:d["rows"]["G001a"].__setitem__("seed",380000),
    lambda d:d["raw"].__setitem__("G000a",.9),
    lambda d:d["forecasts"]["gap_ensemble"]["G000a"].__setitem__("gap",.7),
    lambda d:d["usage"]["G000"]["raw"].__setitem__("gpu_s",-1),
])
def test_invalid_or_incomplete_data_fails_closed(change):
    data=fixture();change(data)
    with pytest.raises(ValueError):dashboard.render(data)


class Tags(HTMLParser):
    def __init__(self):super().__init__();self.tags=[]
    def handle_starttag(self,tag,attrs):self.tags.append((tag,dict(attrs)))


def test_html_is_offline_escaped_and_labels_limits():
    data=fixture();payload='</script><img src=x onerror="alert(1)">'
    data["rankings"][payload]=deepcopy(data["rankings"]["primary"])
    html=dashboard.render(data)
    assert payload not in html and "\\u003c/script\\u003e" in html
    parser=Tags();parser.feed(html)
    assert sum(tag=="script" for tag,_ in parser.tags)==2
    assert not any("src" in attrs or tag in ("iframe","link","img") for tag,attrs in parser.tags)
    assert "connect-src 'none'" in html and "__DATA__" not in html and "__CORE__" not in html
    for phrase in ("same raw Qwen3-14B option probabilities","50/50 describes the ranking weight",
                   "Dense labels never rerank", "endpoint forecast", "does not independently authenticate"):
        assert phrase in html


@pytest.mark.skipif(shutil.which("node") is None,reason="Node unavailable")
@pytest.mark.parametrize("reuse",[False,True])
def test_browser_core_matches_independent_python_arithmetic(tmp_path,reuse):
    data=fixture(reuse);panel=next(iter(data["panels"]));a,b,c,d=data["panels"][panel]
    data["validation"][b][-1]=data["validation"][a][-1]
    data["rankings"]["primary"][panel]=[b,a,c,d]
    data["rankings"]["llm"][panel]=[a,b,c,d]
    data["dense"][a]=9.;data["dense"][b]=1.
    prepared=dashboard.prepare(data)
    program="const D="+json.dumps(prepared)+";\n"+dashboard.CORE_JS+"\nconsole.log(JSON.stringify(paired('primary','llm',2,'dense')));"
    # Use executable arithmetic rather than snapshotting implementation strings.
    path=tmp_path/"core.js";path.write_text(program)
    result=subprocess.run([shutil.which("node"),str(path)],text=True,capture_output=True,check=True)
    actual=json.loads(result.stdout);expected=dashboard.comparison(prepared,k=2,metric="dense")
    assert actual["mean"]==pytest.approx(expected["mean"],abs=1e-15)
    assert actual["cell_wins"]==expected["cell_wins"] and actual["choices_differ"]==expected["choices_differ"]
    for a,b in zip(actual["cells"],expected["cells"]):assert a["deltas"]==pytest.approx(b["deltas"])
    cell=next(c for c in actual["cells"] if panel in c["cell"]["panels"])
    assert cell["deltas"][cell["cell"]["panels"].index(panel)]==-8.


@pytest.mark.skipif(shutil.which("node") is None,reason="Node unavailable")
@pytest.mark.parametrize("reuse",[False,True])
def test_full_browser_script_syntax(tmp_path,reuse):
    html=dashboard.render(fixture(reuse))
    script=html.split('</script><script>',1)[1].split('</script>',1)[0]
    path=tmp_path/"dashboard.js";path.write_text(script)
    subprocess.run([shutil.which("node"),"--check",str(path)],capture_output=True,text=True,check=True)


@pytest.mark.skipif(shutil.which("node") is None,reason="Node unavailable")
@pytest.mark.parametrize("reuse",[False,True])
def test_render_logic_executes_on_mobile_and_desktop_dom_surfaces(tmp_path,reuse):
    """Exercise all view branches with a minimal DOM; this is not visual QA."""
    html=dashboard.render(fixture(reuse))
    script=html.split('</script><script>',1)[1].split('</script>',1)[0]
    prepared=dashboard.prepare(fixture(reuse))
    stub=r'''
const nodes=new Map();let viewport=1000;
class Node{constructor(){this.value='';this.style={};this.dataset={};this.innerHTML='';this.textContent=''}
get clientWidth(){return viewport}setAttribute(){}querySelectorAll(){return []}
replaceChildren(...children){this.children=children;if(children.length)this.value=children[0].value}}
global.document={getElementById(id){if(!nodes.has(id))nodes.set(id,new Node());return nodes.get(id)},createElement(){return new Node()}};
global.window={addEventListener(){}};
document.getElementById('study-data').textContent=JSON.stringify(INPUT);
document.getElementById('finishers').value='1';document.getElementById('metric').value='validation';document.getElementById('curveMode').value='loss';
'''
    checks=r'''
function assert(ok,msg){if(!ok)throw new Error(msg)}
assert(document.getElementById('different').textContent===INPUT.study.panels+'/'+INPUT.study.panels,'disagreement count');
assert(document.getElementById('cellWins').textContent===INPUT.study.cells+'/'+INPUT.study.cells,'cell count');
assert(document.getElementById('comparisonKind').textContent===(INPUT.study.secondary?'Secondary high-reuse challenge':'Locked primary comparison'),'study label');
assert(document.getElementById('pairedPlot').style.height===(34+(INPUT.study.secondary?48:36)*INPUT.study.cells+40)+'px','plot count sizing');
if(INPUT.study.secondary){assert(document.getElementById('pairedPlot').innerHTML.includes('64 KiB train'),'data size axis');assert(document.getElementById('pairedPlot').innerHTML.includes('512 KiB train'),'second data size axis');assert(document.getElementById('trajectory').innerHTML.includes('640 steps'),'actual cutoff label')}
for(const width of [1000,320])for(const k of ['1','2'])for(const metric of ['validation','dense']){
viewport=width;document.getElementById('finishers').value=k;document.getElementById('metric').value=metric;
document.getElementById('policyA').value='fusion50_gap_masked';document.getElementById('policyB').value='llm';update();
for(const name of ['gap_ensemble','validation_only'])for(const mode of ['loss','gap']){
document.getElementById('forecast').value=name;document.getElementById('curveMode').value=mode;runView();scatter();
for(const id of ['pairedPlot','trajectory','gapScatter'])assert(!/NaN|Infinity|undefined/.test(document.getElementById(id).innerHTML),'invalid plot '+id)}}
assert(document.getElementById('gapSummary').textContent.includes('0/'+INPUT.study.runs),'missing gap coverage');
console.log('views passed');
'''
    path=tmp_path/"views.js";path.write_text("const INPUT="+json.dumps(prepared)+";\n"+stub+script+checks)
    result=subprocess.run([shutil.which("node"),str(path)],capture_output=True,text=True,check=True)
    assert "views passed" in result.stdout


def test_cli_exclusive_output(tmp_path):
    source=tmp_path/"synthetic.json";source.write_text(json.dumps(fixture()));target=tmp_path/"explorer.html"
    dashboard.main([str(source),str(target)])
    before=target.read_bytes()
    with pytest.raises(FileExistsError):dashboard.main([str(source),str(target)])
    assert target.read_bytes()==before
