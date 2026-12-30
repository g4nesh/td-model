"""Build a self-contained pilot explorer with python -m scripts.shortlist_view."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from scripts import shortlist_analysis as stats
from tdmodel.horizon_metrics import check

LABELS = {
    "plan3": "Three-fit shortlist", "plan2": "Two-fit shortlist", "reuse6": "Six-fit reuse",
    "gp6": "Bayesian · 6", "gp3": "Bayesian · 3", "grid3": "Fixed grid · 3",
    "grid6": "Balanced grid · 6", "random3": "Random · 3", "random6": "Random · 6",
    "reuse3": "Reuse · 3", "live3": "Dynamics · 3", "blind3": "Static at 60% · 3",
    "early3": "Current loss · 3", "live48": "Dynamics · 4.8", "early48": "Current loss · 4.8",
    "blind48": "Static at 60% · 4.8", "half6": "Successive halving", "lower3": "Lowest rates",
    "global3": "Global ranking", "shuffled3": "Shuffled curves", "qwen3": "Qwen · 3",
    "qwen6": "Qwen · 6", "qwen_plan3": "Qwen + scores · 3", "qwen_plan6": "Qwen + scores · 6",
}


def build(folder):
    """Check the published tables against the underlying ledger when available."""
    folder = Path(folder)
    ledger = folder/"decisions.csv"
    if ledger.exists():
        stats.export(stats.read_rows(ledger), folder, write=False)
    info = json.loads((folder/"contrasts.json").read_text())
    check(info["primary"] == "plan3" and info["stretch"] == "plan2" and
          info["references"] == ["reuse6", "gp6"], "Unexpected primary arms")
    tiers = {k: {} for k in ("main", *stats.TIERS)}
    with (folder/"methods.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            group, policy = r["tier"], r["policy"]
            check(group in tiers and policy in LABELS and policy not in tiers[group],
                  "Unexpected or duplicate policy")
            fields = ("fits", "searches", "live_searches", "search_s", "total_s", "usd",
                      "test", "tokens", "over_search", "over_deploy")
            values = {k: float(r[k]) for k in fields}
            check(all(0 <= x < math.inf for x in values.values()) and
                  0 < values["search_s"] < values["total_s"] and
                  values["fits"] == stats.FITS[policy] and
                  values["live_searches"] <= values["searches"], "Invalid measurements")
            tiers[group][policy] = values
    views = {}
    for t, group in tiers.items():
        pairs = {}
        for p in stats.CANDIDATES:
            pairs[p] = {}
            for ref in stats.REFERENCES:
                pair = info["tiers"][t][p][ref]
                for key, field in [("search_saving", "search_s"), ("total_saving", "total_s"),
                                   ("test_delta", "test")]:
                    a, b = group[p][field], group[ref][field]
                    expected = a-b if field == "test" else 1-a/b
                    check(abs(expected-pair[key]) < 1e-7, "Contrast drift")
                pairs[p][ref] = {k: pair[k] for k in
                                 ("test_delta", "test_upper95_t", "search_saving", "total_saving")}
        views[t] = dict(rows=group, pairs=pairs, decisions=info["decisions"][t])
    data = dict(views=views, labels=LABELS, margin=info["margin"], books=info["df"]+1)
    return HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)
                        .replace("<", r"\u003c"))


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Can three fits replace six? · TD Model</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f5;color:#192e39;font:15px/1.5 system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1190px;margin:auto;padding:32px 4% 48px}header,nav,.row,.tabs,.legend{
display:flex;align-items:center;flex-wrap:wrap;gap:8px}header,.row{justify-content:space-between}
h1,h2,p{margin:0}h1{font:normal clamp(27px,4vw,42px)/1.22 Georgia,serif;letter-spacing:-.7px;margin:4px 0 15px}
h2{font-size:17px;letter-spacing:-.25px}.overline{color:#41606a;font-size:11px;font-weight:750;letter-spacing:1.65px}
button{border:0;cursor:pointer;color:inherit;font:inherit;background:none;padding:4px 0}button:hover{text-decoration:underline}
nav,.tabs{background:#e8edeb;border-radius:9px;gap:1px;padding:3px}nav button,.tabs button{font-size:13px;
padding:7px 11px;border-radius:7px;font-weight:600}button[aria-pressed=true]{background:#183746;color:white}
button:focus-visible,[tabindex]:focus-visible{outline:2px solid #1f689e;outline-offset:2px}
#context,.note,footer,.legend{color:#49616b;font-size:13px}#context{margin:6px 0 16px}
section,aside{background:white;border:1px solid #d6e0dd;border-radius:13px;padding:18px;min-width:0}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 342px;gap:14px;margin:14px 0}
.legend{font-size:12px}svg{width:100%;height:auto;display:block;overflow:visible;font:12px system-ui,sans-serif}
svg text{fill:#516872}svg circle{cursor:pointer}#focus{min-height:36px;background:#f1f5f3;border-radius:6px;
padding:8px 10px;font-size:13px}#focus b{margin-right:8px}.tabs button{padding:5px 10px}
aside h2{margin:7px 0}aside table{font-size:13px}th{font-weight:600;color:#48606b}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}th,td{text-align:right;
padding:7px 8px;border-bottom:1px solid #e9eeed}th:first-child,td:first-child{text-align:left}
aside th,aside td{padding:7px 0}.check{display:flex;justify-content:space-between;font-size:13px;gap:8px}
#checks{margin:12px 0}.pass{color:#076951}.miss{color:#944213}#paired{margin-top:8px}
#ledger{overflow:auto;max-height:530px;margin-top:6px}#ledger th{background:white;position:sticky;top:0}
#ledger td{padding:4px 8px}#ledger tr.on{background:#eaf4ef}#ledger td:first-child{font-weight:600}
#ledger td:last-child{font-size:12px;color:#455b65}.note{margin-top:8px}footer{margin:18px 0}
@media(max-width:930px){.grid{grid-template-columns:1fr}main{padding:22px 3%}section,aside{padding:13px}}
@media(max-width:520px){nav button{padding:6px 8px}#focus{min-height:55px}.legend{font-size:11px}}
</style>
<main>
<header><div><div class="overline">TD MODEL &nbsp; / &nbsp; SEARCH PILOT</div><h1>Can three fits replace six?</h1></div>
<nav aria-label="Search menu"><button data-view="main">Main</button><button data-view="rates">Familiar</button>
<button data-view="novel">Novel</button><button data-view="agent">Qwen pool</button></nav></header>
<p id="context"></p>
<div class="grid"><section>
<div class="row"><h2>Time and final test loss</h2><div class="legend">● Live search &nbsp; ○ Replay estimate</div></div>
<p class="note">Lower left is better. Select any point or policy name for exact values.</p>
<div id="plot"></div><div id="focus" aria-live="polite"></div>
</section>
<aside><div class="row"><span class="overline" id="kind"></span>
<div class="tabs" aria-label="Shortlist"><button data-plan="plan3">3 fits</button><button data-plan="plan2">2 fits</button></div></div>
<h2 id="comparison"></h2><div id="paired"></div>
<div id="checks"></div>
<p class="note" id="threshold"></p></aside></div>
<section><div class="row"><h2>All policies</h2><span class="note" id="counts"></span></div>
<div id="ledger"><table aria-label="Per-policy mean outcomes"><thead id="head"></thead><tbody id="body"></tbody></table></div>
<p class="note">Fit equivalents count training targets. Tokens count Qwen input and output. On Qwen menus, every policy pays for the proposal.</p>
</section>
<footer>Times assume warm devices and exclude model loading. Total time includes search, one fresh training run and testing.
Replay estimates use measured prefixes and inference, and may omit live overhead.
USD estimates prorate the two-A100 rate of $4.39 per hour by single-device time.
Each work has equal weight. Three fresh seeds enter each test mean. Only the three-fit shortlist on Main is primary.</footer>
<noscript>Open the accompanying methods.csv and contrasts.json to review the numbers without JavaScript.</noscript>
</main>
<script>
'use strict';
const D=__DATA__, $=id=>document.getElementById(id);
const color={plan3:'#00765a',plan2:'#ae4a0b',reuse6:'#25498a',gp6:'#724390'};
const short={plan3:'Plan 3',plan2:'Plan 2',reuse6:'Reuse 6',gp6:'GP 6'};
const desc={main:'Familiar and novel menus weighted equally · 1.83M parameters',
rates:'Original 12 learning rates · 1.83M parameters',novel:'New log-spaced rates, shuffled by work · 1.83M parameters',
agent:'Qwen3-32B proposals · 21.86M parameters · Optimizer and decay also vary'};
let tier='main',plan='plan3',selected=plan,sort='test',dir=1;
const view=()=>D.views[tier],label=p=>D.labels[p],ink=p=>color[p]||'#607780';
const mode=r=>r.live_searches===r.searches?'Live':r.live_searches?'Mixed':'Replay';
const signed=x=>(x>0?'+':'')+x.toFixed(5), pct=x=>(100*x).toFixed(2)+'%';
function highlight(p){
  selected=p;
  const r=view().rows[p];
  $('focus').innerHTML='<b style="color:'+ink(p)+'">'+label(p)+'</b>'+r.test.toFixed(6)+' nats/byte · '+
    r.total_s.toFixed(3)+' s · $'+r.usd.toFixed(5)+' · '+mode(r);
  document.querySelectorAll('[data-row]').forEach(e=>e.classList.toggle('on',e.dataset.row===p));
  const marker=$('mark'),pt=$('pt-'+p);
  marker.setAttribute('cx',pt.getAttribute('cx'));marker.setAttribute('cy',pt.getAttribute('cy'));
  marker.setAttribute('stroke',ink(p));
}
function selectPolicy(p){
  if(p==='plan3'||p==='plan2'){plan=p;compare();}
  highlight(p);
}
function chart(){
  const rows=view().rows,keys=Object.keys(rows);
  const w=Math.max(285,$('plot').clientWidth),h=w<440?294:325,l=67,b=h-54,r=w-21,t=40;
  function bounds(field){
    const a=keys.map(k=>rows[k][field]),lo=Math.min(...a),hi=Math.max(...a),pad=(hi-lo)*.08||.001;
    return [lo-pad,hi+pad];
  }
  const [x0,x1]=bounds('total_s'),[y0,y1]=bounds('test');
  let html='<svg viewBox="0 0 '+w+' '+h+'" role="group" aria-label="Test loss by end-to-end seconds">';
  function text(x,y,s,align='middle',fill='#516872'){
    return '<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" style="fill:'+fill+'">'+s+'</text>';
  }
  function line(x,y,X,Y,c='#dce5e3'){
    return '<line x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'" stroke="'+c+'"/>';
  }
  html+=text(0,17,'Test loss · nats per byte','start')+text((l+r)/2,h-7,'Mean end-to-end time · seconds');
  for(let i=0;i<=4;i++){
    const y=b-i*(b-t)/4;
    html+=line(l,y,r,y)+text(l-9,y+4,(y0+i*(y1-y0)/4).toFixed(y1-y0<.01?5:4),'end');
  }
  const n=w<440?3:5;
  for(let i=0;i<=n;i++){
    const x=l+i*(r-l)/n;
    html+=text(x,b+20,(x0+i*(x1-x0)/n).toFixed(1));
  }
  const points=keys.map(p=>({p,x:l+(rows[p].total_s-x0)*(r-l)/(x1-x0),
    y:b-(rows[p].test-y0)*(b-t)/(y1-y0)})).sort((a,b)=>Number(!!color[a.p])-Number(!!color[b.p]));
  const occupied=[];
  for(const {p,x,y} of points.filter(a=>color[a.p])){
    const anchor=x>(l+r)/2?'end':'start',tx=x+(anchor==='start'?14:-14);
    let ty=y;
    for(let i=0;i<27;i++){
      ty=y+Math.ceil(i/2)*(i%2?19:-19);
      if(ty>=t&&ty<=b-4&&!occupied.some(([X,Y])=>Math.abs(X-tx)<115&&Math.abs(Y-ty)<18))break;
    }
    occupied.push([tx,ty]);
    html+=line(x,y,tx,ty,ink(p))+'<g style="font-weight:700;paint-order:stroke;stroke:white;stroke-width:4;pointer-events:none">'+
      text(tx,ty+4,short[p],anchor,ink(p))+'</g>';
  }
  for(const {p,x,y} of points){
    const m=rows[p],aria=label(p)+', '+m.test.toFixed(6)+' nats per byte, '+m.total_s.toFixed(2)+' seconds, '+mode(m);
    html+='<circle tabindex="0" role="button" aria-label="'+aria+'" data-point="'+p+'" id="pt-'+p+
      '" cx="'+x+'" cy="'+y+'" r="'+(color[p]?5.8:3.7)+'" fill="'+(mode(m)==='Live'?ink(p):'white')+
      '" stroke="'+ink(p)+'" stroke-width="1.8"><title>'+aria+'</title></circle>';
  }
  $('plot').innerHTML=html+'<circle id="mark" fill="none" r="10" stroke-width="2" pointer-events="none"/></svg>';
  document.querySelectorAll('[data-point]').forEach(e=>{
    e.onfocus=e.onmouseenter=()=>highlight(e.dataset.point);
    e.onclick=()=>selectPolicy(e.dataset.point);
    e.onkeydown=v=>{if(v.key==='Enter'||v.key===' '){v.preventDefault();e.onclick();}};
  });
  highlight(selected);
}
function compare(){
  const pair=view().pairs[plan], d=view().decisions[plan];
  $('kind').textContent=tier==='main'&&plan==='plan3'?'PRIMARY':'EXPLORATORY';
  $('comparison').textContent=label(plan);
  const row=(title,k,format)=>'<tr><td>'+title+'</td><td>'+format(pair.reuse6[k])+'</td><td>'+format(pair.gp6[k])+'</td></tr>';
  $('paired').innerHTML='<table><thead><tr><th>vs. reference</th><th>Reuse 6</th><th>GP 6</th></tr></thead><tbody>'+
    row('Search saved','search_saving',pct)+row('Total saved','total_saving',pct)+
    row('Test loss Δ','test_delta',signed)+row('95% upper','test_upper95_t',signed)+'</tbody></table>';
  const flag=(txt,key)=>'<div class="check">'+txt+'<b class="'+(d[key]?'pass':'miss')+'">'+(d[key]?'Met':'Unmet')+'</b></div>';
  $('checks').innerHTML=flag('Pilot · 30% total savings','pilot_pass')+flag('50% search savings','half_search')+
    flag('50% total savings','half_total');
  $('threshold').textContent='Δ is shortlist minus reference in nats/byte. Each check requires live runs within time limits and a one-sided 95% paired t upper bound below +'+D.margin.toFixed(3)+' against both references. This allows a small loss increase.';
  document.querySelectorAll('[data-plan]').forEach(e=>e.setAttribute('aria-pressed',e.dataset.plan===plan));
}
const cols=[['policy','Policy'],['fits','Fits'],['test','Test loss'],['search_s','Search s'],['total_s','Total s'],
  ['usd','USD'],['tokens','Tokens'],['live_searches','Timing']];
function table(){
  const rows=view().rows, keys=Object.keys(rows).sort((a,b)=>dir*(sort==='policy'?label(a).localeCompare(label(b)):
    rows[a][sort]-rows[b][sort])||a.localeCompare(b));
  $('head').innerHTML='<tr>'+cols.map(([k,s])=>'<th aria-sort="'+(sort===k?(dir===1?'ascending':'descending'):'none')+
    '"><button data-sort="'+k+'">'+s+(k===sort?(dir===1?' ↑':' ↓'):'')+'</button></th>').join('')+'</tr>';
  $('body').innerHTML=keys.map(p=>{
    const m=rows[p];
    return '<tr data-row="'+p+'"><td><button data-pick="'+p+'" style="color:'+ink(p)+'">'+label(p)+'</button></td>'+
      [m.fits,m.test.toFixed(6),m.search_s.toFixed(2),m.total_s.toFixed(2),'$'+m.usd.toFixed(5),
      Math.round(m.tokens).toLocaleString('en-US'),mode(m)].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
  }).join('');
  document.querySelectorAll('[data-sort]').forEach(e=>e.onclick=()=>{
    dir=sort===e.dataset.sort?-dir:1;sort=e.dataset.sort;table();highlight(selected);
  });
  document.querySelectorAll('[data-pick]').forEach(e=>e.onclick=()=>selectPolicy(e.dataset.pick));
}
function render(){
  const rows=view().rows,first=rows.plan3;
  $('context').textContent=desc[tier]+' · '+D.books+' works · '+first.searches+' paired searches per policy';
  $('counts').textContent=Object.keys(rows).length+' policies · Mean test loss in nats per byte';
  document.querySelectorAll('[data-view]').forEach(e=>e.setAttribute('aria-pressed',e.dataset.view===tier));
  selected=plan;compare();table();chart();
}
document.querySelectorAll('[data-view]').forEach(e=>e.onclick=()=>{tier=e.dataset.view;render();});
document.querySelectorAll('[data-plan]').forEach(e=>e.onclick=()=>selectPolicy(e.dataset.plan));
window.addEventListener('resize',chart);
render();
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", nargs="?", type=Path, default=stats.OUT)
    target = cli.parse_args().directory
    page = build(target)
    path = target/"explorer.html"
    path.write_text(page, encoding="utf-8")
    print(path, path.stat().st_size, "bytes")
