"""Build an offline, read-only browser for audited four-rate portfolio decisions.

    python -m scripts.portfolio_explorer reports/portfolio-2026-12-27 [explorer.html]

Only audited series are included. All rankings and metric checks use the original
precision. The browser gets the observed validation paths, test scalar, and
forecasts rounded for display. No fitted models or training probes are embedded.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from scripts import portfolio_analysis as analysis, portfolio_paths as scoring
from tdmodel import portfolio_trajectory as pt
from tdmodel.horizon_metrics import check, read, sha


def _keep(name, k, menu, ids, gate, curves):
    """Recover identities for scored selectors. Uniform has no single realized choice."""
    if name.startswith("race_"):
        _, a, b = name.split("_")
        return analysis.race(ids, curves, [(int(a)//5, k+1), (int(b)//5, k)])[0]
    if name.startswith("validation_") and name.removeprefix("validation_").isdigit():
        return analysis.race(ids, curves, [(int(name.removeprefix("validation_"))//5, k)])[0]
    return gate["rankings"][name.removeprefix("direct_")][menu][:k]


def _metrics(details, scores):
    summary = {}
    for k, methods in scores["metrics"].items():
        summary[k] = {}
        check(k in ("1", "2") and all(r["budgets"][k].keys() == methods.keys() for r in details.values()),
              "Policy lists differ")
        for name, reference in methods.items():
            results = [r["budgets"][k][name] for r in details.values()]
            mean = analysis.aggregate(results)
            check(all(math.isclose(mean[f], reference[f], abs_tol=1e-12, rel_tol=1e-12) for f in mean)
                  and all(r["fraction"] == results[0]["fraction"] for r in results), "Metric mismatch")
            summary[k][name] = {key: mean[key] for key in ("fraction", "retained", "regret", "test_difference")}
    check(summary.keys() == {"1", "2"} and scores["n"] == len(details), "Missing budget or menu")
    return summary


def series_data(folder, model):
    letter = folder.name
    audit, plan, gate, issued, curves, scores = (read(folder/(name+".json")) for name in
                                                ("audit", "plan", "gate", "issued", "trajectories", "scores"))
    check(audit["status"] == "passed" and audit["runs"] == len(curves) and audit["gate"] == sha(folder/"gate.json")
          and gate["plan"] == sha(folder/"plan.json") and gate["issued"] == sha(folder/"issued.json"),
          "Audit or forecast binding mismatch")
    paths = scoring._forecast(letter, model, plan, issued)
    scoring._records(letter, plan, issued, paths, curves)  # validates the complete prefixes
    check(all(math.isfinite(r["test"]) and r["test"] >= 0 for r in curves.values()), "Invalid test outcome")
    if (folder/"paths.json").exists():
        files = read(folder/"paths.json")["files"]
        check(all(sha(folder/(key+".json")) == files[key] for key in ("gate", "trajectories", "issued")),
              "Scored inputs changed")
    details = analysis.trials(plan, gate, curves)
    metrics = _metrics(details, scores)
    menus = []
    for menu, trial in details.items():
        original = plan["panels"][menu]
        rows = plan["rows"]
        ids = sorted(original, key=lambda i: rows[i]["lr"])
        check(len({rows[i]["lr"] for i in ids}) == 4 and all(
            len({rows[i][key] for i in ids}) == 1 for key in
            ("train_bytes", "parameters", "architecture", "dataset", "seed", "steps", "schedule")),
            "Expected a matched four-rate menu")
        runs = [dict(id=i, rate=rows[i]["lr"], actual=curves[i]["validation"], test=curves[i]["test"],
                     forecast=[[round(value, 6) for value in paths[i][method]] for method in pt.METHODS])
                for i in ids]
        # Compacted method arrays share the key order of metrics[k] in the JSON.
        choices = {}
        for k, methods in metrics.items():
            choices[k] = []
            for name, stats in methods.items():
                if name == "uniform":
                    choices[k].append(None)
                    continue
                keep = original if name == "exhaustive" else _keep(name, int(k), menu, ids, gate, curves)
                check(analysis.outcome(original, keep, curves, stats["fraction"]) == trial["budgets"][k][name],
                      "Deployment mismatch")
                choices[k].append([ids.index(i) for i in keep])
        winner = min(original, key=lambda i: curves[i]["validation"][-1])
        menus.append(dict(menu=menu, runs=runs, choices=choices, winner=ids.index(winner),
                          parameters=rows[ids[0]]["parameters"], **trial["settings"]))
    return dict(menus=menus, metrics=metrics, replay=letter in ("A", "B"),
                screen_seconds=audit["screen_wall_s"], training_seconds=audit["training_wall_s"])


def bundle(root):
    model = pt.fit()
    series = {}
    for letter in "ABCDEF":
        folder = root/letter
        if (folder/"audit.json").is_file():
            series[letter] = series_data(folder, model)
        elif folder.is_dir():
            print(f"Skipping {letter} until audit.json is available", file=sys.stderr)
    check(series, "No audited series found")
    return dict(series=series, methods=list(pt.METHODS), primary=pt.PRIMARY)


def render(data):
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("%%DATA%%", payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, nargs="?", help="Defaults to ROOT/explorer.html")
    args = parser.parse_args(argv)
    output = args.output or args.root/"explorer.html"
    check(output.suffix == ".html", "Choose an HTML output")
    data = bundle(args.root)
    page = render(data)
    if output.exists():
        check(output.read_text(encoding="utf-8") == page, "Different file already exists. Choose a new output")
    else:
        with output.open("x", encoding="utf-8") as f:
            f.write(page)
    print(output, list(data["series"]), output.stat().st_size, "bytes")


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Four learning rates · TD Model</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182d2b;--soft:#50615e;--line:#d8dfda;--green:#006550;--actual:#0c5868;--forecast:#ad4613}
body{margin:0;background:#f5f5f0;color:var(--ink);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1240px;margin:auto;padding:25px 32px 52px}
header,.row,.stripe,.key,.timeline,.stats,.pager{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row,.stripe{justify-content:space-between}
header{padding-bottom:10px;border-bottom:1px solid var(--ink);font-size:13px;color:var(--soft)}
.brand,.kicker{font-size:11px;letter-spacing:.135em;text-transform:uppercase;font-weight:760;color:var(--green)}
.brand{display:flex;align-items:center;gap:10px}
h1,h2,h3,p{margin:0}h1,h2{font:normal clamp(34px,4.2vw,54px)/1.12 Georgia,serif;letter-spacing:-.036em}
h1{margin:19px 0 7px}h2{font-size:29px}h3{font-size:19px;font-weight:610;letter-spacing:-.02em}
small,p,footer,summary{color:var(--soft)}small,footer,.note{font-size:13px}
.controls{background:#173c37;color:white;border-radius:12px;display:grid;grid-template-columns:1fr 1.52fr 1fr;
gap:12px 16px;padding:16px 18px;margin:20px 0 12px}
label{font-size:12.5px;font-weight:610;min-width:0;display:block}
select,button{font:500 14px system-ui,sans-serif;background:white;color:var(--ink);border:1px solid #a9b9b4;
border-radius:6px;min-height:38px;padding:6px 9px;cursor:pointer}
select{display:block;width:100%;margin-top:4px;text-overflow:ellipsis}
button:hover:not(:disabled){background:#e4f4ee;color:var(--green);border-color:var(--green)}
button:disabled{opacity:.55;cursor:default}
:focus-visible{outline:3px solid #db8939;outline-offset:3px}
.pager{gap:6px}.pager button{font-size:13px;min-height:34px;padding:4px 10px}
.stripe{margin:14px 0}.stripe p{font-size:14px}.stripe b{color:var(--ink)}
.sheet{padding:19px 20px 16px;margin-top:18px;background:#fff;border:1px solid var(--line);border-radius:12px}
.sheet:first-of-type{margin-top:10px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:0;padding-bottom:16px;border-bottom:1px solid var(--line)}
.stats div{padding:0 16px;border-left:1px solid var(--line)}.stats div:first-child{padding-left:0;border:0}
.stats strong{display:block;font-size:clamp(21px,2.2vw,30px);font-weight:580;line-height:1.24;letter-spacing:-.03em}
.stats small{display:block}.ok{color:var(--green)}.warn{color:var(--forecast)}
.legend{margin:18px 0 12px}.key{gap:14px;font-size:13px}.line{display:inline-block;width:23px;margin:0 6px 4px 0;
border-top:3px solid var(--actual)}.dash{border-top:3px dashed var(--forecast)}
input{accent-color:var(--green);cursor:pointer}input[type=checkbox]{vertical-align:-2px}
.plots{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
article{padding:10px 10px 7px;border:1px solid var(--line);border-radius:8px}
article.chosen{background:#f0f8f4;border-color:#438373;box-shadow:inset 0 3px 0 var(--green)}
article small{font-size:12px}article .row{gap:4px}
.tag{font-weight:650;font-size:12px}.rate{font-weight:650;font-size:16px}
.plot{display:block;width:100%;height:auto;font:11.7px system-ui,sans-serif;color:#465c58;margin:6px 0}
.results{display:grid;grid-template-columns:repeat(3,1fr);gap:3px;text-align:right}
.results span:first-child{text-align:left}
.results b{display:block;font-weight:580;font-size:14px}
.timeline{display:grid;grid-template-columns:auto 1fr auto;margin:14px 0 7px}
.timeline label{font-size:14px}.timeline input{width:100%;min-width:50px;margin:0}
.timeline output{min-width:45px;text-align:right;font-weight:650}
.scroll{overflow-x:auto;margin:12px 0}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}
td,th{border-bottom:1px solid #e4e9e5;padding:10px 12px}
th{font-size:12px;font-weight:620;color:var(--soft)}
th:first-child{text-align:left}th[scope=row]{font-size:14px;color:var(--ink);font-weight:530}
tbody tr:first-child{background:#edf6f1}tbody tr:last-child > *{border-bottom:0}
#paired{margin-top:6px}summary{cursor:pointer;font-size:14px;font-weight:620}
details{margin-top:12px}details p{margin-top:8px}footer{margin-top:16px}
@media(max-width:1040px){.plots{grid-template-columns:repeat(2,minmax(0,1fr))}.plot{max-height:207px}
main{padding:20px}.stats div{padding:0 10px}.controls{grid-template-columns:.95fr 1.2fr 1fr}}
@media(max-width:760px){.controls{grid-template-columns:repeat(2,minmax(0,1fr));padding:12px;gap:10px}
.stats{grid-template-columns:1fr 1fr;row-gap:12px}.stats div:nth-child(odd){border-left:0;padding-left:0}
.sheet{padding:15px}header{font-size:12px}.pager{margin:0}.timeline{gap:7px}}
@media(max-width:560px){main{padding:14px 10px 36px}.sheet{padding:12px}
.controls,.plots{grid-template-columns:minmax(0,1fr)}.stats small{font-size:12px}.stats div{padding:0 6px}
.key{gap:8px}.plot{max-height:205px}h2{font-size:25px}.timeline label{font-size:13px}
td,th{padding:8px}table,th[scope=row]{font-size:13px}.stripe{gap:6px}}
</style></head><body><main>
<header><span class="brand"><svg aria-hidden="true" width="34" height="20" viewBox="0 0 34 20" fill="none"
stroke="currentColor" stroke-width="2"><path d="M1 1Q5 14 15 15T33 18M1 1Q6 9 13 9T33 3"/></svg>
TD Model &nbsp; / &nbsp; Training dynamics</span><span id="scope"></span></header>
<h1>Which learning rate should finish?</h1>
<p>Compare four matched runs. A forecast at 20% predicts the remaining validation loss.
The ranking policy decides which runs to finish.</p>
<noscript>This offline explorer needs JavaScript to draw the curves and replay the choices.</noscript>
<form class="controls" aria-label="Replay settings">
<label>Experiment series<select id="series"></select></label>
<label>Matched menu<select id="menu"></select></label>
<label>Completion budget<select id="finish"><option value="1">Finish one run</option>
<option value="2" selected>Finish two runs</option></select></label>
<label>Ranking policy<select id="rank"></select></label>
<label>Compare against<select id="base"></select></label>
<label>Forecast to plot<select id="model"></select></label>
</form>
<div class="stripe"><p id="context"></p>
<nav class="pager" aria-label="Browse menus"><button id="back" aria-label="Previous menu">←</button>
<button id="next" aria-label="Next menu">→</button><button id="miss">Next missed winner</button></nav></div>
<section class="sheet" aria-label="Decision and curves">
<div id="stats" class="stats" role="status"></div>
<div class="row legend"><h3>Validation loss <small> &nbsp; nats per byte · lower is better</small></h3>
<div class="key"><span><i class="line"></i>Observed</span><span><i class="line dash"></i>Forecast</span>
<label><input type="checkbox" id="initial"> Include 0%</label></div></div>
<div id="plots" class="plots"></div>
<div class="timeline"><label for="step">Inspect forecast</label>
<input type="range" id="step" min="5" max="20" value="20" step="1"><output id="percent" for="step"></output></div>
<p id="timing" class="note"></p>
</section>
<section class="sheet"><div class="row"><h2>Deployment on this menu</h2><span class="kicker" id="menuId"></span></div>
<div class="scroll" tabindex="0" role="region" aria-label="Deployment outcomes"><table>
<thead><tr><th>Selector</th><th>Rates finished</th><th>Deployed</th><th>Validation</th>
<th>Regret</th><th>Test Δ</th><th>Targets</th><th>Budget</th></tr></thead>
<tbody id="outcomes"></tbody></table></div>
<p class="note">Deploy the lowest final validation loss among the finishers. Regret measures excess over
the best of all four. Test Δ compares those same two choices on separate test text. Negative favors the shortlist.</p>
</section>
<section class="sheet"><div class="row"><h2 id="seriesName"></h2><span class="kicker" id="menus"></span></div>
<p id="paired"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Matched series comparison"><table>
<thead><tr><th>Selector</th><th>Budget</th><th>Winner kept</th><th>Mean regret</th><th>Mean test Δ</th></tr></thead>
<tbody id="means"></tbody></table></div>
<p id="wall" class="note"></p>
<details><summary>How to read the comparison</summary>
<p>Each menu shares a dataset, architecture, schedule, training horizon and seed. The four runs vary in
peak learning rate. Menus share settings across seeds, so these comparisons are descriptive.</p>
<p>A 20% screen spends 20% on all four runs, then 80% on each finisher. One completion uses 40% of
the exhaustive training targets and two use 60%. Direct policies choose before training and skip unused
prefixes. Validation rules use the indicated percentage. Races successively narrow the field at two checkpoints.
Exhaustive always finishes four. Uniform is the exact mean over every subset of the chosen size following a 20% screen.</p>
<p>The curve selector changes only the plot. The forecast uses measurements from 0% through 20%, including
the initialization even when hidden. The shared chart scale defaults to 5% onward. Forecast error is predicted
minus actual loss. Later readings are visible here for inspection and never entered the 20% forecasts.</p>
<p>Selectors based on the frozen rankings were issued before continuations. Validation races and direct budgets
are replays. Only the train-plus-gap pair was continued first and timed. The remaining runs finished for audit,
so a smaller hypothetical budget does not establish savings on the full experiment.</p>
</details></section>
<footer>TD Model · Matched learning-rate experiments · Local copy with no network requests</footer>
</main>
<script type="application/json" id="data">%%DATA%%</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const data=JSON.parse(el('data').textContent);
const groups={A:'Two books',B:'Wider models',C:'New architectures',D:'Long runs',E:'Shifted rates'};
const corpora={monte:'Monte Cristo',david:'David Copperfield',darwin:'Darwin',python:'CPython',
               quijote:'Don Quijote',wealth:'Wealth of Nations'};
const models={ema_ssm:'EMA SSM',causal_mixer:'Causal mixer',alibi_gqa:'ALiBi GQA',depthwise_tcn:'Depthwise TCN'};
const names={reversal_split:'Train + gap',early:'Lowest validation at 20%',three_case:'Three-case rule',
             rp_local:'Local retrieval',rp_local_recipe:'Recipe retrieval',guarded:'Guarded vote',
             exhaustive:'Exhaustive',uniform:'Uniform expectation',gap_ratio:'Gap ratio',
             traj_blend:'Trajectory blend',traj_neighbor_gain:'Nearest recipe gain'};
const label=name=>names[name] || name.replaceAll('_',' ');
const format=n=>n.toLocaleString('en-US');
const pct=n=>Number((n*100).toFixed(1))+'%';
const signed=n=>(n>0?'+':'')+n.toFixed(5);
const rate=r=>r.rate.toFixed(7).replace(/0+$/,'');
const series=()=>data.series[el('series').value];
const menu=()=>series().menus[+el('menu').value];
const finish=()=>el('finish').value;
const final=r=>r.actual[20];
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const total=Object.values(data.series).reduce((n,s)=>n+s.menus.length,0);
el('scope').textContent=total+' matched menus  /  '+total*4+' runs  /  16 forecast steps';
for(const [id,s] of Object.entries(data.series))
  el('series').add(new Option(id+' · '+groups[id]+(s.replay?' · replayed curves':' · issued curves'),id));
for(const m of [data.primary,...data.methods.filter(m=>m!==data.primary)])
  el('model').add(new Option(label(m),m));
function description(m){
  const scale=el('series').value==='E'?' · ×'+(m.runs[0].rate/.00167).toFixed(2):'';
  return [m.menu,corpora[m.dataset]||m.dataset,models[m.architecture]||m.architecture,
          format(m.steps)+' steps',m.passes+' passes'].join(' · ')+scale;
}
function updateSeries(){
  el('menu').replaceChildren();
  series().menus.forEach((m,i)=>el('menu').add(new Option(description(m),i)));
  updateBudget();
}
function updateBudget(){
  const methods=Object.keys(series().metrics[finish()]).filter(n=>n!=='uniform');
  const top=['reversal_split','early','three_case','rp_local','guarded','gap_ratio','traj_blend','grid_local','grid_guard'];
  for(const id of ['rank','base']){
    const box=el(id), previous=box.value;
    const bins={};
    for(const name of [...new Set([...top.filter(n=>methods.includes(n)),...methods])]){
      const group=top.includes(name)?'Featured · 20% screen':name.startsWith('direct_')?'Direct · no screen':
        name==='exhaustive'?'Full budget':/^validation_\d+$|^race_/.test(name)?'Checkpoint rules':
        name.startsWith('traj_')?'Trajectory endpoints':'Other 20% policies';
      if(!bins[group]){
        bins[group]=document.createElement('optgroup');
        bins[group].label=group;
      }
      const pretty=names[name]?names[name]+' · '+name:name;
      bins[group].append(new Option(pretty,name));
    }
    box.replaceChildren(...Object.values(bins));
    const race=previous.startsWith('race_')&&methods.find(n=>n.startsWith(previous.split('_').slice(0,2).join('_')+'_'));
    box.value=methods.includes(previous)?previous:race||(id==='rank'?'reversal_split':'early');
  }
  draw();
}
function outcome(s,m,k,name){
  const keep=m.choices[k][Object.keys(s.metrics[k]).indexOf(name)];
  const index=keep.reduce((a,b)=>final(m.runs[a])<=final(m.runs[b])?a:b);
  const chosen=m.runs[index],best=m.runs[m.winner];
  return {keep,index,chosen,best,regret:final(chosen)-final(best),test:chosen.test-best.test,
          fraction:s.metrics[k][name].fraction};
}
function move(direction,miss=false){
  const s=series(), menus=s.menus;
  for(let i=1;i<=menus.length;i++){
    const idx=(+el('menu').value+direction*i+menus.length)%menus.length;
    if(!miss || outcome(s,menus[idx],finish(),el('rank').value).regret>0){
      el('menu').value=idx;
      draw();
      return;
    }
  }
}
function chart(r,pred,first,tick,low,high){
  const x=i=>39+(i-first)*222/(20-first), y=v=>140-117*(v-low)/(high-low);
  function path(values,offset,line){
    return '<polyline fill="none" stroke-width="2.4" stroke-linejoin="round" '+line+' points="'+
      values.map((v,i)=>x(i+offset)+','+y(v)).join(' ')+'"/>';
  }
  const marker=(v,col,radius)=>'<circle cy="'+y(v)+'" cx="'+x(tick)+'" r="'+radius+'" stroke="white" fill="'+col+'"/>';
  const text=(a,b,v,anchor='middle')=>'<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'" fill="currentColor">'+v+'</text>';
  let g='<svg viewBox="0 0 278 165" class="plot" role="img"><title>Learning rate '+rate(r)+
    ', final forecast '+pred[15].toFixed(5)+', actual '+final(r).toFixed(5)+'</title>';
  g+='<rect x="39" y="23" width="'+(x(4)-39)+'" height="117" fill="#ddece7"/>';
  for(const v of [low,(low+high)/2,high]){
    g+='<path d="M39 '+y(v)+'H261" stroke="#d5dfda"/>'+text(33,y(v)+4,v.toFixed(2),'end');
  }
  for(const t of [first,4,12,20]) g+=text(x(t),158,5*t+'%');
  g+='<path d="M'+x(4)+' 18V140" stroke="#5d7871" stroke-dasharray="3 3"/>'+text(x(4),13,'Cutoff');
  g+='<path d="M'+x(tick)+' 23V140" stroke="#9faeaa"/>';
  g+=path(r.actual.slice(first),first,'stroke="var(--actual)"');
  g+=path([r.actual[4],...pred],4,'stroke="var(--forecast)" stroke-dasharray="5 3"');
  return g+marker(r.actual[tick],'var(--actual)',4.2)+marker(pred[tick-5],'var(--forecast)',3.2)+'</svg>';
}
function drawCurves(){
  const s=series(),m=menu(),o=outcome(s,m,finish(),el('rank').value);
  const first=el('initial').checked?0:1,tick=+el('step').value;
  const j=data.methods.indexOf(el('model').value);
  const vals=m.runs.flatMap(r=>[...r.actual.slice(first),...r.forecast[j]]);
  const low=Math.max(0,Math.floor(Math.min(...vals)*10-.15)/10);
  const high=Math.ceil(Math.max(...vals)*10+.15)/10;
  el('percent').textContent=tick*5+'%';
  el('step').setAttribute('aria-valuetext',tick*5+'% of training');
  el('plots').innerHTML=m.runs.map((r,i)=>{
    const pred=r.forecast[j],a=r.actual[tick],b=pred[tick-5];
    const selected=o.index===i;
    const status=selected?'Deployed':o.keep.includes(i)?'Finished':'Skipped';
    const best=final(r)===final(o.best);
    return '<article class="'+(selected?'chosen':'')+'"><div class="row"><span class="rate">'+rate(r)+'</span>'+
      '<span class="tag '+(best&&!selected?'warn':selected?'ok':'')+'">'+status+(best?' · Winner':'')+'</span></div>'+
      chart(r,pred,first,tick,low,high)+'<div class="results"><span><small>Actual</small><b>'+a.toFixed(4)+
      '</b></span><span><small>Forecast</small><b>'+b.toFixed(4)+'</b></span><span><small>Error</small><b>'+
      (b-a>0?'+':'')+(b-a).toFixed(4)+'</b></span></div></article>';
  }).join('');
  const mae=m.runs.flatMap(r=>r.forecast[j].map((v,i)=>Math.abs(v-r.actual[i+5]))).reduce((a,b)=>a+b,0)/64;
  el('timing').textContent=(s.replay?'Retrospective curves reconstructed after training. ':'Curves issued at 20% before any continuation. ')+
    'Mean absolute error over 64 future points is '+mae.toFixed(5)+' nats/byte. Changing the plot leaves the ranking policy fixed.';
}
function row(name,values){
  return '<tr><th scope="row">'+esc(label(name))+'</th>'+values.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>';
}
function draw(){
  const s=series(),m=menu(),k=finish(),policy=el('rank').value,base=el('base').value;
  const pick=outcome(s,m,k,policy),targets=4*m.steps*512,id=el('series').value;
  const policyList=[...new Set([policy,base])];
  el('context').textContent=description(m)+' · Seed '+m.seed+' · '+format(m.parameters)+' parameters';
  const stat=(title,value,detail,cls='')=>'<div><small>'+title+'</small><strong class="'+cls+'">'+
      value+'</strong><small>'+detail+'</small></div>';
  el('stats').innerHTML=stat('Deployed rate',rate(pick.chosen),'Loss '+final(pick.chosen).toFixed(5))+
    stat('Best rate of four',rate(pick.best),'Loss '+final(pick.best).toFixed(5))+
    stat('Validation regret',pick.regret.toFixed(5),pick.regret?'Winner missed':'Winner retained',pick.regret?'warn':'ok')+
    stat('Training budget',pct(pick.fraction),format(Math.round(targets*pick.fraction))+' targets');
  el('menuId').textContent=m.menu+' · '+format(targets)+' targets at full budget';
  el('outcomes').innerHTML=[...new Set([...policyList,'exhaustive'])].map(name=>{
    const o=outcome(s,m,k,name);
    return row(name,[o.keep.length===4?'All four':o.keep.map(i=>rate(m.runs[i])).join('  /  '),
      rate(o.chosen),final(o.chosen).toFixed(5),o.regret.toFixed(5),signed(o.test),
      format(Math.round(targets*o.fraction)),pct(o.fraction)]);
  }).join('');
  const paired=s.menus.map(v=>outcome(s,v,k,policy).regret-outcome(s,v,k,base).regret);
  const n=paired.length,wins=paired.filter(d=>d<0).length,ties=paired.filter(d=>d===0).length;
  el('seriesName').textContent='Series '+id+' · '+groups[id];
  el('menus').textContent=n+' menus / '+n*4+' runs';
  const mismatch=s.metrics[k][policy].fraction!==s.metrics[k][base].fraction;
  el('paired').textContent=policy===base?'Both controls select the same policy.':
    label(policy)+' had lower regret than '+label(base)+' on '+wins+' menus, tied on '+ties+
    ' and had higher regret on '+(n-wins-ties)+'. Mean paired difference '+signed(paired.reduce((a,b)=>a+b,0)/n)+
    ' nats/byte.'+(mismatch?' The two policies use different training budgets.':'');
  el('means').innerHTML=[...policyList,'uniform'].map(name=>{
    const v=s.metrics[k][name];
    return row(name,[pct(v.fraction),pct(v.retained),v.regret.toFixed(5),signed(v.test_difference)]);
  }).join('');
  el('wall').textContent='Measured across this series on two GPUs, the 20% screen plus two train + gap completions took '+
    (s.screen_seconds/60).toFixed(2)+' min. Including the other two completions took '+(s.training_seconds/60).toFixed(2)+
    ' min. These training times exclude ranking and test evaluation. Other policy costs count training targets only.';
  el('miss').disabled=!s.menus.some(v=>v!==m && outcome(s,v,k,policy).regret>0);
  drawCurves();
}
el('series').onchange=updateSeries;
el('finish').onchange=updateBudget;
for(const id of ['menu','rank','base']) el(id).onchange=draw;
for(const id of ['model','initial']) el(id).onchange=drawCurves;
el('step').oninput=drawCurves;
el('next').onclick=()=>move(1);
el('back').onclick=()=>move(-1);
el('miss').onclick=()=>move(1,true);
updateSeries();
</script></body></html>
"""


if __name__ == "__main__":
    main()
