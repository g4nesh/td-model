"""Render a self-contained comparison from the two audited elimination ledgers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from statistics import fmean

import numpy as np

from scripts import regret_analysis as stats
from scripts.regret_queue import ITEMS, books, policy
from scripts.scale_explorer import LABELS as PREVIOUS
from tdmodel.horizon_metrics import check


LABELS = {
    policy.PRIMARY: "Elimination predictor", "blend50": "Frozen 50/50 hybrid",
    "reuse_32": "Six-fit reuse rule", "qwen_direct": "Qwen direct", "qwen": "Qwen ranking",
    "gp_ei": "Bayesian search (GP-EI)", "grid": "Fixed grid",
    "cost_kernel": "Kernel residual", "cost_ridge": "Direct cost ridge",
    "cost_residual": "Paired residual ridge", "cost_knn": "Nearest pairs",
    "cost_shrink": "Shrunken kernel", "cost_plan": "Plan only",
    "cost_guard": "Predictor with 0.01 margin", "cost_vote": "Cost model vote",
    "lower_rate": "Lower-rate finalist", "recent_slope": "Recent validation slope",
    "reuse_cost": "Reuse pair then predictor", "qwen_cost": "Qwen then predictor",
}
for key in policy.base.METHODS:
    LABELS.setdefault(key, PREVIOUS[key])

# Only these arms are guaranteed to see exactly the primary model's pair.
SAME_PAIR = (*policy.est.METHODS, "blend50", "blend_both", "cost_guard",
             "cost_vote", "lower_rate", "recent_slope")
FIELDS = ("test", "gate2_regret", "panel_regret", "regret", "tokens", "usd")


def accuracy(folder, info):
    """Percentage-point contrasts with the same paired draws as the loss analysis."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for g in stats.read_gates(folder/"gates.csv"):
        correct = stats.gate_metrics(g)["pair_correct"]
        for size in ("all", str(g["train_bytes"])):
            groups[g["tier"], size][g["policy"]][g["dataset"]].append(correct)
    n = len(books.CORPORA)
    samples = np.random.default_rng(info["seed"]).integers(n, size=(info["draws"], n))
    probabilities = {}
    for (tier, size), group in groups.items():
        for name, works in group.items():
            check(set(works) == set(books.CORPORA), "Incomplete book coverage")
            scores = {k: 100*fmean(v) for k, v in works.items()}
            probabilities[tier, size, name] = scores
        for name in group:
            if name != policy.PRIMARY:
                delta = stats._paired(probabilities[tier, size, policy.PRIMARY],
                                      probabilities[tier, size, name], samples)
                # stats._paired counts negative differences as wins for losses.
                delta["wins"], delta["losses"] = delta["losses"], delta["wins"]
                info["tiers"][tier][size][name]["accuracy"] = delta
    return probabilities


def build(folder):
    """Verify the original analysis before importing any values into the page."""
    stats.run(folder, ITEMS)
    info = json.loads((folder/"contrasts.json").read_text())
    check(set(LABELS) == set(policy.METHODS) and info["primary"] == policy.PRIMARY,
          "Explorer policy mismatch")
    scores = accuracy(folder, info)
    views = {}
    with (folder/"methods.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            t, size, p = (row[k] for k in ("tier", "train_bytes", "policy"))
            arm = {k: float(row[k]) if row[k] else None for k in FIELDS}
            arm["accuracy"] = fmean(scores[t, size, p].values()) if (t, size, p) in scores else None
            view = views.setdefault(t, {}).setdefault(size, dict(
                n=int(row["n"]), updates=int(float(row["updates"])), rows={},
                contrasts=info["tiers"][t][size], search_over=0, deploy_over=0))
            for key in ("over_search", "over_deploy"):
                view[key[5:] + "_over"] += int(row[key])
            view["rows"][p] = arm
    titles = {**books.TITLES, "history": "Peloponnesian War"}
    data = dict(views=views, primary=policy.PRIMARY, pairs=SAME_PAIR,
                titles=titles, labels=LABELS, draws=info["draws"], sha=info["sha256"])
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("{{data}}", payload)


def run(folder, write=False):
    page = build(folder)
    path = folder/"explorer.html"
    if write and not path.exists():
        with path.open("x", encoding="utf-8") as f:
            f.write(page)
    check(path.read_text(encoding="utf-8") == page, "Explorer drift")
    print(f"Verified {path}")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>The cost of dropping a finalist · TD Model</title>
<style>
:root{--ink:#152d38;--sub:#516371;--line:#d7dfdf;--sea:#00695e;--clay:#a34720;--paper:#fafaf7}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:14px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;padding:28px 28px 60px;margin:auto}
header{border-top:4px solid var(--sea);padding-top:14px}
small,.tag{font-size:11px;color:var(--sea);font-weight:750;text-transform:uppercase;letter-spacing:.11em}
h1{font:normal clamp(32px,4vw,48px)/1.08 Georgia,serif;letter-spacing:-.035em;margin:8px 0}
h2{font-size:18px;line-height:1.3;margin:0}
p,figcaption{color:var(--sub);margin:4px 0}
nav{display:grid;grid-template-columns:1fr .78fr 1fr 1fr;gap:12px;margin:22px 0 10px}
label{font-size:12px;font-weight:650}
select{display:block;width:100%;margin-top:4px;background:white;border:1px solid #a8bbbc;
border-radius:5px;color:var(--ink);font:500 14px system-ui;padding:9px 6px;text-overflow:ellipsis}
nav label{min-width:0}
button,select,summary,input{cursor:pointer}
:focus-visible{outline:3px solid #447cb4;outline-offset:2px}
#scope,#note,figcaption,footer,.fine{font-size:13px}
#note{color:var(--ink)}
section{background:white;margin:18px 0 24px;border:1px solid var(--line);border-radius:9px;
display:grid;grid-template-columns:36% 1fr;overflow:hidden}
aside{background:#ecf2ef;padding:20px}
#mean{font:normal 39px/1.18 Georgia,serif;margin:6px 0;letter-spacing:-.03em}
.good{color:var(--sea)}.bad{color:var(--clay)}
.number,.line{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:6px}
.number{border-top:1px solid #cddad6;padding:8px 0;font-size:13px}
#means{margin-top:17px}
figure{margin:0;padding:20px 24px;min-width:0}
#bars{margin:11px 0}
.book{display:grid;grid-template-columns:minmax(140px,38%) 1fr 85px;gap:7px;align-items:center;font-size:13px;min-height:27px}
.book span:last-child{text-align:right;font-weight:600}
.axis{position:relative;background:linear-gradient(90deg,transparent calc(50% - .5px),#677984 calc(50% - .5px),#677984 calc(50% + .5px),transparent calc(50% + .5px));height:26px}
.axis i{position:absolute;top:8px;height:10px;background:currentColor;border-radius:2px}
.axis i.tie{border-radius:50%;width:5px;height:5px;top:11px;margin-left:-2.5px}
.scroll{overflow:auto;margin-top:12px;border-block:1px solid #9eb2b1;max-height:640px}
table{border-collapse:separate;border-spacing:0;white-space:nowrap;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:9px 8px;text-align:right}
thead th{position:sticky;top:0;background:var(--paper);z-index:2;color:var(--sub);font-size:12px}
th:first-child{position:sticky;left:0;text-align:left;background:inherit;z-index:1}
thead tr,tbody tr{background:var(--paper)}
thead th:first-child{z-index:3}
tbody th{font-weight:520}
th.active{color:var(--ink)}
tr.primary{background:#dceee8}tr.comparator{background:#faeade}
tbody tr:hover{background:#e4ebf1}
button{font:inherit;color:inherit;border:0;background:none;padding:0;text-decoration:underline;
text-underline-offset:3px;text-decoration-color:#93abae;text-align:left}
footer{margin-top:22px;overflow-wrap:anywhere}
summary{font-weight:650}
footer p{margin:11px 0}
@media(max-width:790px){
main{padding:16px 14px 35px}nav{grid-template-columns:1fr 1fr;gap:9px}
section{grid-template-columns:1fr}aside,figure{padding:15px}
.book{grid-template-columns:35% 1fr 70px;line-height:1.15;font-size:12px}
th:first-child{max-width:145px;white-space:normal;line-height:1.25}
#means{margin-top:12px}#mean{font-size:32px}}
</style>
</head>
<body><main>
<header><small>TD Model &nbsp; / &nbsp; Experimental search</small>
<h1>What does dropping a finalist cost?</h1>
<p>At 60% of training, the predictor keeps the run it expects would cost more to lose.
Does that choice also improve the final model?</p></header>
<nav aria-label="Compare the primary predictor with a reference">
<label>Experiment<select id="tier"><option value="rates">Rate search · 1.83M</option>
<option value="shift">Stress test · 21.86M</option></select></label>
<label>Training bytes<select id="size"></select></label>
<label>Measure<select id="metric"></select></label>
<label>Compare predictor with<select id="ref"></select></label>
</nav>
<p id="scope"></p><p id="note"></p>
<noscript>Enable JavaScript to view the embedded data. No connection is required.</noscript>
<section aria-live="polite">
<aside><small id="tag"></small><div id="mean"></div><p id="direction"></p>
<p id="interval" class="fine"></p><div id="means"></div></aside>
<figure><h2>Paired differences by book</h2><p id="legend" class="fine"></p>
<div id="bars"></div><figcaption id="count"></figcaption></figure>
</section>
<div class="line"><h2 id="header"></h2>
<label><input id="same" type="checkbox"> Only methods using the hybrid’s exact pair</label></div>
<p class="fine">Select a strategy to compare it above. Rows are ordered by the selected measure.
A dash means the strategy has no comparable 60% cut.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Strategies sorted by the selected measure">
<table><thead><tr id="columns"></tr></thead><tbody id="rows"></tbody></table></div>
<footer>
<p id="caps"></p>
<details><summary>How to interpret these results</summary>
<p><b>One choice, two outcomes.</b> Each screen starts with four candidates in each of three groups.
At 20%, two advance. At 60%, one finishes. The cost of a wrong 60% choice is the final validation
loss of the kept candidate minus the better finalist’s loss. A correct choice costs zero.
Pair accuracy counts choices that kept a best finalist. Panel regret includes the earlier cut as well.</p>
<p><b>Search quality.</b> Each strategy picks its completed run with the lowest validation loss.
Search regret compares that value with the best of all twelve. Test loss comes from retraining the
selected configuration on a separate seed. Identical choices share a measurement. All losses are nats per byte.</p>
<p><b>Comparisons.</b> The primary method uses 50% kernel, 25% paired ridge and 25% nearest-pair forecasts.
Its first cut matches the frozen hybrid, which finishes the current validation leader. The reuse rule
finishes two rates per group, the lowest two at 60k and the middle two otherwise. Qwen3-32B
uses constrained, non-thinking responses. GP-EI uses a Gaussian process with expected improvement.</p>
<p><b>Limits.</b> Six works have equal weight. Seeds, training sizes and candidate groups repeat within works.
The stress test changes model width, batch, optimizer options and learning rates together.
The paired 95% intervals resample whole books and carry no adjustment for comparing many methods.
The rankings are exploratory.</p>
<p><b>Costs.</b> Each search costs six fit equivalents in training targets. A fresh fit and test follow.
Warm estimates include measured prefix time, scoring, Qwen calls, retraining and testing at $4.39 per two-A100 hour.
They omit cold starts, archiving and possible resume overhead. Full curves were trained for replay.
Token totals include prompts and responses. Actual time and spend can differ.</p>
<p id="hashes"></p></details></footer></main>
<script type="application/json" id="data">{{data}}</script>
<script>
'use strict';
const el=id=>document.getElementById(id);
const {views,primary,pairs,titles,labels,draws,sha}=JSON.parse(el('data').textContent);
const spec={
  test:['Fresh-seed test loss','Test loss',5,'nats/byte'],
  gate2_regret:['60% elimination cost','60% cost',5,'nats/byte'],
  accuracy:['Pair accuracy','Correct',1,'percentage points'],
  panel_regret:['Panel regret','Panel regret',5,'nats/byte'],
  regret:['Search regret','Search regret',5,'nats/byte'],
  tokens:['Qwen tokens','Qwen tokens',1,'tokens'],
  usd:['Warm cost','Est. USD',5,'USD']
};
const fmt=(x,n=0)=>x.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n});
function value(k,x,signed=false){
  if(x===null)return '—';
  const sign=!signed||x===0?'':x>0?'+':'−',n=spec[k][2];
  const digits=x!==0&&Math.abs(x)<0.5*10**(-n)?Math.abs(x).toExponential(2):fmt(Math.abs(x),n);
  return sign+digits+(k==='accuracy'&&!signed?'%':'');
}
function menu(id,keys,title,fallback){
  const node=el(id),old=node.value;
  node.replaceChildren(...keys.map(k=>new Option(title(k),k)));
  node.value=keys.includes(old)?old:fallback;
}
function draw(){
  const tier=el('tier').value,t=views[tier],m=el('metric').value,higher=m==='accuracy';
  menu('size',['all',...Object.keys(t).filter(k=>k!=='all')],k=>k==='all'?'All sizes':fmt(+k),'all');
  const size=el('size').value,v=t[size],rows=v.rows;
  const keys=Object.keys(labels).filter(k=>!el('same').checked||pairs.includes(k));
  const refs=keys.filter(k=>k!==primary&&rows[k][m]!==null);
  menu('ref',refs,k=>labels[k],'blend50');
  const ref=el('ref').value,contrast=v.contrasts[ref][m],diff=Object.entries(contrast.by_book);
  const print=x=>value(m,x,true),color=x=>x===0?'':(x<0)!==higher?'good':'bad';
  el('scope').textContent=diff.length+' books · '+v.n+' searches per method · '+fmt(v.updates)+' search updates · 19,660,800 training targets + one fresh fit';
  const note=tier==='rates'?'Two seed pairs per size.':'One seed pair per size. This also changes the search menu.';
  const lens=['gate2_regret','accuracy','panel_regret'].includes(m);
  el('note').textContent=note+' '+(lens?(pairs.includes(ref)?'Both methods see the same two finalists.':'First cuts can differ, so these methods may see different pairs.'):
    size==='105000'?'31.21 targets per training byte, just below the reuse threshold of 32.':'Each book contributes equally to the mean.');
  el('tag').textContent=spec[m][0]+' · '+spec[m][3];
  el('mean').textContent=print(contrast.delta);
  el('mean').className=color(contrast.delta);
  el('direction').textContent='Predictor minus '+labels[ref]+'.';
  el('interval').textContent='95% interval ['+contrast.descriptive95.map(print).join(', ')+']';
  el('means').innerHTML=[primary,ref].map(k=>'<div class="number"><span>'+labels[k]+'</span><b>'+value(m,rows[k][m])+'</b></div>').join('');
  el('legend').textContent=(higher?'Positive':'Negative')+' favors the predictor. Bars rescale for each comparison.';
  const scale=Math.max(...diff.map(([,x])=>Math.abs(x)))||1;
  el('bars').innerHTML=diff.map(([book,x])=>{
    const width=Math.abs(x)/scale*50,left=x<0?50-width:50;
    const style='left:'+left+'%;'+(x===0?'':'width:'+width+'%');
    return '<div class="book"><span>'+titles[book]+'</span><div aria-hidden="true" class="axis"><i class="'+
      (x===0?'tie':color(x))+'" style="'+style+'"></i></div><span class="'+color(x)+'">'+print(x)+'</span></div>';
  }).join('');
  el('count').textContent='Predictor wins '+contrast.wins+' · Ties '+contrast.ties+' · Comparator wins '+contrast.losses+' · '+fmt(draws)+' book resamples';
  el('header').textContent=keys.length+' strategies · exploratory ranking';
  el('columns').innerHTML='<th scope="col">Strategy</th>'+Object.keys(spec).map(k=>
    '<th scope="col"'+(m===k?' class="active" aria-sort="'+(higher?'descending':'ascending')+'"':'')+'>'+spec[k][1]+(m===k?(higher?' ↑':' ↓'):'')+'</th>').join('');
  const order=k=>rows[k][m]===null?Infinity:(higher?-1:1)*rows[k][m];
  el('rows').innerHTML=keys.sort((a,b)=>order(a)-order(b)||rows[a].test-rows[b].test).map(k=>{
    const role=k===primary?'primary':k===ref?'comparator':'';
    const name=refs.includes(k)?'<button data-id="'+k+'" aria-pressed="'+(k===ref)+'">'+labels[k]+'</button>':labels[k];
    return '<tr class="'+role+'"><th scope="row">'+name+'</th>'+Object.keys(spec).map(f=>
      '<td>'+(m===f?'<b>':'')+value(f,rows[k][f])+(m===f?'</b>':'')+'</td>').join('')+'</tr>';
  }).join('');
  el('caps').textContent='Across all methods in this view, '+v.search_over+' searches and '+v.deploy_over+' deployments exceeded a time cap. Warm limits per search and deployment were '+(tier==='rates'?'360 and 90':'1,200 and 300')+' A100 seconds.';
}
menu('metric',Object.keys(spec),k=>spec[k][0],'test');
for(const id of ['tier','size','metric','ref','same'])el(id).onchange=draw;
el('rows').onclick=e=>{
  if(e.target.dataset.id){
    el('ref').value=e.target.dataset.id;
    draw();
    el('ref').focus({preventScroll:true});
    el('ref').scrollIntoView({block:'center'});
  }
};
el('hashes').textContent='SHA-256 · decisions.csv '+sha['decisions.csv']+' · gates.csv '+sha['gates.csv'];
draw();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create the page if absent")
    run(stats.OUT, parser.parse_args().write)
