#!/usr/bin/env python3
"""Build one self-contained offline HTML replay from complete saved forecasts.

Uses the study evaluator to reject missing/duplicate runs, cells, methods or
queries. No fitting, remote assets, network calls, or outcome-based example choice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tdmodel.trajectory_metrics import METHODS, evaluate, _accuracy, _paired  # noqa: E402


def build_payload(plan_path, input_dir, predictions_path, residual=None):
    report = evaluate(plan_path, input_dir, predictions_path)
    provenance = report["provenance"]
    def checked_json(path, expected):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Input changed during rendering: {path}")
        return json.loads(raw)
    plan = checked_json(plan_path, provenance["plan_sha256"])
    rows = [checked_json(Path(input_dir)/f"{r['run_id']}.json", provenance["input_sha256_by_run"][r["run_id"]]) for r in plan]
    raw = Path(predictions_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != provenance["predictions_sha256"]:
        raise ValueError("Predictions changed during rendering")
    predictions = {r["run_id"]: {} for r in plan}
    for line in raw.decode().splitlines():
        if line.strip():
            prediction = json.loads(line)
            predictions[prediction["run_id"]][prediction["method"]] = prediction["prediction"]
    methods = list(METHODS)
    if residual is not None:
        from scripts.verify_trajectory_residual import verify
        root = Path(plan_path).parent
        if (Path(input_dir).resolve() != (root / "inputs").resolve() or
                Path(predictions_path).resolve() != (root / "forecast/predictions.jsonl").resolve()):
            raise ValueError("The correction verifier needs the original pilot directory layout")
        verify(root, residual)
        extra = (residual / "predictions.jsonl").read_bytes()
        provenance["corrections_sha256"] = hashlib.sha256(extra).hexdigest()
        for line in extra.splitlines():
            item = json.loads(line)
            if item["method"] != "lookup":
                predictions[item["run_id"]]["corrected_" + item["method"]] = item["prediction"]
        ix = {r["run_id"]: i for i, r in enumerate(rows)}
        lo, hi = np.array([[ix[p["lower_seed_run_id"]], ix[p["higher_seed_run_id"]]]
                           for p in report["cohort"]["seed_pairs_metadata"]]).T
        y = np.array([r["future"] for r in rows])
        for method in ("corrected_prefix", "corrected_loss", "corrected_full"):
            methods.append(method)
            x = np.array([predictions[r["run_id"]][method] for r in rows])
            report["methods"][method] = {**_accuracy(x, y), "paired_seed_delta": _paired(x[hi]-x[lo], y[hi]-y[lo])}
    for row in rows:
        row["predictions"] = predictions[row["run_id"]]
    rows.sort(key=lambda r: (r["recipe"], r["steps"], r["schedule"], r["seed"], r["run_id"]))
    return {"rows": rows, "methods": methods, "summary": report["methods"],
            "cohort": report["cohort"], "provenance": provenance,
            "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "example_rule": "The first recipe in alphabetical order uses 200 updates and cosine decay. Both seeds are shown, with the lower seed selected."}


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Training trajectory · fixed-prefix pilot</title>
<style>
:root{--ink:#172431;--muted:#5d6975;--line:#dce1e5;--paper:#f5f6f8;--accent:#6249c8;--soft:#eeeafa;--green:#176f65;--amber:#82521d}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}button,select,input{font:inherit}button,select{min-height:40px;border:1px solid var(--line);border-radius:9px;background:#fff;color:var(--ink);padding:8px 12px}button{cursor:pointer}button:hover{border-color:var(--accent)}button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #b6a6ed;outline-offset:3px}.primary{background:var(--accent);color:white;border-color:var(--accent)}button[disabled]{opacity:.5;cursor:default}
main{max-width:1250px;margin:auto;padding:36px 24px 50px}header{display:flex;justify-content:space-between;gap:24px;align-items:flex-start;margin-bottom:24px}.eyebrow{color:var(--accent);font-size:11px;letter-spacing:.13em;font-weight:750;text-transform:uppercase}h1{font-size:clamp(27px,4vw,43px);line-height:1.12;letter-spacing:-.04em;margin:9px 0 13px}h2{font-size:19px;letter-spacing:-.02em;margin:0}h3{font-size:14px;margin:0 0 12px}p{margin:8px 0}.lede{max-width:750px;color:var(--muted)}.badge{white-space:nowrap;border:1px solid #cddbd6;color:var(--green);background:#f4fbf8;border-radius:40px;padding:7px 13px;font-size:12px}.notice{background:#fff9ef;border:1px solid #e8dac4;border-radius:12px;padding:12px 16px;font-size:13px;color:#72542d;margin-bottom:24px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 24px}.stat,.panel{background:#fff;border:1px solid var(--line);border-radius:14px}.stat{padding:16px 20px}.stat strong{font-size:25px;letter-spacing:-.04em;display:block}.stat span,.small{font-size:12px;color:var(--muted)}.panel{padding:23px;margin-bottom:22px}.section-head{display:flex;justify-content:space-between;align-items:flex-start;gap:20px;margin-bottom:17px}.subtle{color:var(--muted);font-size:13px}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}th{font-size:11px;color:var(--muted);font-weight:650;text-transform:uppercase;letter-spacing:.04em;padding:10px 12px;border-bottom:1px solid var(--line)}td{padding:11px 12px;border-bottom:1px solid #edf0f2;font-size:13px}tbody tr:last-child td{border-bottom:0}.numeric{text-align:right}td.method{min-width:230px}.method button{border:0;padding:0;min-height:24px;background:transparent;text-align:left}.method-name{font-weight:650}.method-id{font-size:10px;color:var(--muted);display:block}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px}.bar-cell{width:30%}.bar-track{height:6px;background:#eef0f3;border-radius:6px;overflow:hidden;min-width:80px}.bar{height:100%;border-radius:6px}.selected-row{background:#f6f3fe}.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 12px}label.control{display:flex;flex-direction:column;gap:5px;font-size:12px;font-weight:650;color:var(--muted)}select{width:100%;min-width:0}.actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:14px 0}.actions .spacer{flex:1}.check{display:flex;align-items:center;gap:7px;font-size:13px}.check input{accent-color:var(--accent)}.run-meta{font:12px/1.65 ui-monospace,SFMono-Regular,monospace;color:var(--muted);overflow-wrap:anywhere;margin:12px 0 18px}
.replay-grid{display:grid;grid-template-columns:260px minmax(0,1fr);gap:22px}.prefix-box{background:#faf9fd;border:1px solid #e8e2f3;border-radius:12px;padding:16px}.cutoff{display:inline-flex;align-items:center;border-radius:20px;background:var(--soft);color:var(--accent);font-size:11px;font-weight:700;padding:4px 9px;margin-bottom:10px}.prefix-values td,.prefix-values th{font-size:11px;padding:6px 3px}.chart-box{min-width:0}.chart-controls{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:10px}svg{display:block;max-width:100%;width:100%;height:auto}svg text{font-family:inherit;fill:var(--muted);font-size:11px}.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin:5px 0 14px}.line-swatch{display:inline-block;width:22px;border-top:2px solid;vertical-align:middle;margin:0 5px 3px 0}.dashed{border-top-style:dashed}.reveal{display:grid;grid-template-columns:auto minmax(100px,1fr) auto;gap:12px;align-items:center;border-top:1px solid var(--line);padding-top:16px;margin-top:8px}input[type=range]{width:100%;accent-color:var(--accent)}.readout{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px}.readout div{padding:12px;border:1px solid var(--line);border-radius:9px}.readout strong{display:block;font-size:20px;font-variant-numeric:tabular-nums}.readout span{font-size:11px;color:var(--muted)}.note{font-size:12px;color:var(--muted);margin:12px 0 0}.hidden-value{color:#89939c}details{margin-top:20px;padding-top:17px;border-top:1px solid var(--line)}summary{cursor:pointer;font-size:13px;font-weight:650}.state-scroll{max-height:280px;overflow:auto;margin-top:12px}.state-scroll td:first-child{font-family:ui-monospace,SFMono-Regular,monospace;font-size:11px}.hashes{font:11px/1.75 ui-monospace,SFMono-Regular,monospace;overflow-wrap:anywhere}.footer{font-size:12px;color:var(--muted);padding:0 3px}.pill{display:inline-block;padding:2px 7px;background:#f0f2f5;border-radius:6px;font-size:11px}
@media(max-width:850px){.replay-grid{grid-template-columns:1fr}.prefix-box{display:grid;grid-template-columns:1fr 1fr;gap:14px}.prefix-box .prefix-copy{grid-column:1/-1}.bar-cell{display:none}.panel{padding:18px}.section-head{flex-direction:column;gap:7px}.stats{gap:8px}.stat{padding:13px}}
@media(max-width:540px){main{padding:22px 12px}header{display:block}.badge{display:inline-block;margin-top:8px}.stats{grid-template-columns:repeat(2,1fr)}.controls{grid-template-columns:repeat(2,1fr)}.chart-controls{grid-template-columns:1fr}.prefix-box{padding:12px;gap:8px;grid-template-columns:1fr}.prefix-box svg{max-width:300px;margin:auto}.reveal{grid-template-columns:1fr auto}.reveal button{grid-column:1/-1}.readout{gap:6px}.readout div{padding:9px}.readout strong{font-size:17px}.method-id{font-size:9px}td.method{min-width:180px}th,td{padding:9px}.numeric{min-width:90px}.prefix-values .numeric{min-width:0}.actions .spacer{display:none}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
</style></head><body><main>
<header><div><div class="eyebrow">Training dynamics · experimental replay</div><h1>Observe 5%. Forecast the rest.</h1><p class="lede">Explore saved forecasts of validation loss, from four early measurements to nineteen future queries. Compare learned progress, schedule information, and internal state on the same runs.</p></div><span class="badge">Offline · complete coverage checked</span></header>
<div class="notice"><strong>Retrospective pilot.</strong> Each forecast uses only the first 5% of a run and the known training plan. The file includes later measurements for replay. All runs use one small byte model and the same WikiText-2 validation sample.</div>
<div class="stats"><div class="stat"><strong id="runCount"></strong><span>measured trajectories</span></div><div class="stat"><strong id="recipeCount"></strong><span>recipe groups</span></div><div class="stat"><strong>4 at ≤5%</strong><span>fixed prefix measurements</span></div><div class="stat"><strong>19</strong><span>queries, 10% → 100%</span></div></div>
<section class="panel" aria-labelledby="aggregateTitle"><div class="section-head"><div><h2 id="aggregateTitle">How accurate were the forecasts?</h2><p class="subtle">Each run and each future measurement count equally. Lower mean absolute error (MAE) is better. Units are nats per byte.</p></div><span class="pill">Click a method to inspect it below</span></div>
<div class="table-wrap"><table><thead><tr><th>Saved method</th><th class="numeric">Trajectory MAE</th><th class="bar-cell">Trajectory error</th><th class="numeric">Endpoint MAE</th><th class="numeric">Seed-gap MAE</th></tr></thead><tbody id="overview"></tbody></table></div><p class="note">Seed-gap MAE measures error in the higher-seed minus lower-seed endpoint difference. The report links to the separate checks on data splits and model weights.</p></section>
<section class="panel" aria-labelledby="replayTitle"><div class="section-head"><div><h2 id="replayTitle">Replay a fixed-prefix forecast</h2><p class="subtle">The replay opens with the first run in recipe, budget, schedule and seed order.</p></div><button id="reset">Reset example</button></div>
<div class="controls"><label class="control">Recipe<select id="recipe"></select></label><label class="control">Training budget<select id="budget"></select></label><label class="control">Schedule<select id="schedule"></select></label><label class="control">Training seed<select id="seed"></select></label></div>
<div class="actions"><button id="nextRecipe">Next recipe →</button><button id="otherSeed">Other matched seed</button><button id="otherSchedule">Other schedule</button><span class="spacer"></span><label class="check"><input type="checkbox" id="paired" checked>Show matched seed pair</label></div>
<div id="runMeta" class="run-meta"></div>
<div class="replay-grid"><aside class="prefix-box"><div class="prefix-copy"><span class="cutoff">Visible context ends at 5%</span><h3>The actual observed prefix</h3><p class="small">The solid line shows your selected seed. The dashed line shows its pair. This context stays fixed when outcomes are revealed.</p></div><svg id="prefixChart" viewBox="0 0 250 190" role="img" aria-label="Four measured prefix losses for the selected seed pair"></svg><table class="prefix-values"><thead><tr><th>Progress</th><th class="numeric">Selected</th><th class="numeric">Paired</th></tr></thead><tbody id="prefixValues"></tbody></table></aside>
<div class="chart-box"><div class="chart-controls"><label class="control">Inspect forecast<select id="method"></select></label><label class="control">Compare against<select id="reference"></select></label></div><p id="methodDescription" class="small"></p><svg id="forecastChart" viewBox="0 0 820 350" role="img" aria-label="Saved future forecasts and revealed validation measurements"></svg><div id="legend" class="legend"></div>
<div class="reveal"><button class="primary" id="reveal">Reveal measured future</button><input id="timeline" type="range" min="0" max="19" step="1" value="0" aria-label="Number of future measurements revealed"><span id="revealLabel" class="small" aria-live="polite">0 / 19</span></div>
<div class="readout"><div><span>Forecast endpoint</span><strong id="forecastEnd"></strong></div><div><span>Measured endpoint</span><strong id="observedEnd" class="hidden-value">Hidden</strong></div><div><span>Absolute endpoint error</span><strong id="endpointError" class="hidden-value">Hidden</strong></div></div>
<p class="note">Lines connect the logged query points for readability. They do not create observations between queries. Revealing later measurements never updates a saved forecast.</p></div></div>
<details><summary>Inspect the state available at the 5% cutoff</summary><p class="small">Gradient summaries, Adam moments and token-loss distributions are the recorded cutoff inputs. The state-swap ablation supplies the other seed's state while preserving the target's configuration and scalar prefix.</p><div class="state-scroll"><table><thead><tr><th>Feature</th><th class="numeric">Selected seed</th><th class="numeric">Paired seed</th></tr></thead><tbody id="stateValues"></tbody></table></div></details>
<details><summary>Exact saved forecasts and revealed query values</summary><div class="table-wrap"><table><thead><tr><th>Progress</th><th class="numeric">Update</th><th class="numeric">Forecast</th><th class="numeric">Reference</th><th class="numeric">Measured</th></tr></thead><tbody id="queryValues"></tbody></table></div></details></section>
<section class="panel"><h2>What this replay can establish</h2><p class="subtle">Every method made 19 predictions per run. The paired examples show whether a method distinguishes training seeds. Performance on longer runs, other architectures and new datasets needs separate evaluation.</p><details><summary>Input integrity and reproducibility</summary><p id="exampleRule" class="small"></p><div id="provenance" class="hashes"></div></details></section>
<footer class="footer">Self-contained HTML · no external assets, analytics, or requests · all future values are locally embedded · this viewer performs no training.</footer>
</main><script id="payload" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id), NS='http://www.w3.org/2000/svg';
const METHODS={
 corrected_prefix:{name:'Correction · early losses',color:'#8c643d',description:'Follow-up on the same runs. Correct the historical curve using the difference between this run’s early losses and those of matched prior runs.'},
 corrected_loss:{name:'Correction · loss distribution',color:'#00857d',description:'Follow-up on the same runs. Include early losses and differences in token loss distributions.'},
 corrected_full:{name:'Correction · all summaries',color:'#125fad',description:'Follow-up on the same runs. Adjust the historical curve using early losses, token loss distributions, gradients and Adam statistics.'},
 lookup:{name:'Historical lookup',color:'#66727c',description:'Average of six training curves with the same learning rate, duration and schedule, drawn from three other weight decay settings.'},
 time:{name:'Raw progress',color:'#a45b2a',description:'The shared forecasting head uses raw normalized training progress, recipe inputs and the four scalar prefix values.'},
 lr_clock:{name:'Cumulative learning-rate clock',color:'#8b7423',description:'The same head uses the known remaining cumulative learning rate as its progress coordinate.'},
 progress:{name:'Learned progress',color:'#2575ab',description:'The model learns how quickly progress advances from the planned schedule, training settings and early losses.'},
 progress_loss:{name:'Progress + loss distribution',color:'#288675',description:'Learned progress also receives cutoff token-loss distribution summaries.'},
 progress_update:{name:'Progress + gradient / Adam',color:'#a2527e',description:'Learned progress also receives cutoff gradient and Adam-moment summaries.'},
 progress_full:{name:'Progress + all summaries',color:'#6249c8',description:'Learned progress receives all recorded cutoff loss, gradient and Adam-moment summaries.'},
 progress_swap:{name:'Full model · swapped state',color:'#bd614d',description:'The model receives the other seed’s state summaries while keeping the target recipe and early losses.'}
};
const recipes=[...new Set(DATA.rows.map(r=>r.recipe))].sort();
const state={recipe:recipes[0],budget:200,schedule:'cosine',seedSlot:0,method:DATA.methods.includes('corrected_full')?'corrected_full':'progress_full',reference:'lookup',paired:true,revealed:0};
const fmt=x=>Number.isFinite(x)?x.toFixed(4):'—';
function el(tag,attrs={},text){const node=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))node.setAttribute(k,String(v));if(text!==undefined)node.textContent=text;return node;}
function option(select,value,label){const o=document.createElement('option');o.value=String(value);o.textContent=label;select.append(o);}
function cell(row,text,cls=''){const td=document.createElement('td');td.textContent=text;td.className=cls;row.append(td);return td;}
function pair(){return DATA.rows.filter(r=>r.recipe===state.recipe&&r.steps===state.budget&&r.schedule===state.schedule).sort((a,b)=>a.seed-b.seed);}
function selected(){const rows=pair();return [rows[state.seedSlot],rows[1-state.seedSlot]];}
function syncControls(){
 $('recipe').value=state.recipe;$('budget').value=String(state.budget);$('schedule').value=state.schedule;
 $('seed').replaceChildren();pair().forEach((r,i)=>option($('seed'),i,String(r.seed)));$('seed').value=String(state.seedSlot);
 $('method').value=state.method;$('reference').value=state.reference;$('paired').checked=state.paired;$('timeline').value=state.revealed;
}
function overview(){
 const body=$('overview');body.replaceChildren();const max=Math.max(...DATA.methods.map(m=>DATA.summary[m].trajectory_mae),1e-12);
 DATA.methods.forEach(method=>{const m=METHODS[method],s=DATA.summary[method],tr=document.createElement('tr');
 if(method===state.method)tr.className='selected-row';const td=document.createElement('td');td.className='method';
 const button=document.createElement('button');button.title=m.description;const dot=document.createElement('span');dot.className='dot';dot.style.background=m.color;
 const name=document.createElement('span');name.className='method-name';name.textContent=m.name;const id=document.createElement('span');id.className='method-id';id.textContent=method;
 button.append(dot,name,id);button.onclick=()=>{state.method=method;if(state.reference===method)state.reference='';render();};td.append(button);tr.append(td);
 cell(tr,fmt(s.trajectory_mae),'numeric');const barCell=document.createElement('td');barCell.className='bar-cell';const track=document.createElement('div');track.className='bar-track';const bar=document.createElement('div');bar.className='bar';bar.style.width=(100*s.trajectory_mae/max)+'%';bar.style.background=m.color;track.append(bar);barCell.append(track);tr.append(barCell);
 cell(tr,fmt(s.endpoint_mae),'numeric');cell(tr,fmt(s.paired_seed_delta.endpoint_mae),'numeric');body.append(tr);});
}
function chart(svg,series,xmin,xmax,width,height,title){
 svg.replaceChildren();svg.append(el('title',{},title));const pad={l:52,r:18,t:22,b:39};
 const values=series.flatMap(s=>s.points.map(p=>p[1]));let ymin=Math.min(...values),ymax=Math.max(...values),range=Math.max(ymax-ymin,.03);ymin=Math.max(0,ymin-range*.13);ymax+=range*.13;
 const X=x=>pad.l+(x-xmin)/(xmax-xmin)*(width-pad.l-pad.r),Y=y=>height-pad.b-(y-ymin)/(ymax-ymin)*(height-pad.t-pad.b);
 for(let i=0;i<5;i++){const y=ymin+(ymax-ymin)*i/4,yy=Y(y);svg.append(el('line',{x1:pad.l,y1:yy,x2:width-pad.r,y2:yy,stroke:'#e8ebef'}),el('text',{x:pad.l-8,y:yy+4,'text-anchor':'end'},y.toFixed(2)));}
 const ticks=xmax===5?[0,1,2.5,5]:[5,25,50,75,100];ticks.forEach(x=>svg.append(el('text',{x:X(x),y:height-16,'text-anchor':'middle'},x+'%')));
 series.forEach(s=>{if(!s.points.length)return;svg.append(el('polyline',{points:s.points.map(([x,y])=>X(x)+','+Y(y)).join(' '),fill:'none',stroke:s.color,'stroke-width':s.truth?2.8:2,'stroke-dasharray':s.dash?'7 5':'','stroke-linecap':'round','stroke-linejoin':'round'}));
 s.points.forEach(([x,y])=>{const dot=el('circle',{cx:X(x),cy:Y(y),r:s.truth?3:2,fill:s.color,stroke:'#fff','stroke-width':.7});dot.append(el('title',{},`${s.label} · ${x}%: ${y.toFixed(6)}`));svg.append(dot);});});
 svg.append(el('text',{x:pad.l,y:12,'font-size':10},'Validation nats / byte'));
}
function legendItem(container,label,color,dash){const item=document.createElement('span'),line=document.createElement('i');line.className='line-swatch'+(dash?' dashed':'');line.style.borderColor=color;item.append(line,document.createTextNode(label));container.append(item);}
function replay(){
 const [run,other]=selected(),prefixX=[0,1,2.5,5],futureX=DATA.cohort.query_fractions.map(x=>100*x);
 $('runMeta').textContent=`${run.run_id} · LR ${run.lr} · weight decay ${run.wd} · cutoff ${run.steps*.05} / ${run.steps} updates`;
 const prefixes=[{points:prefixX.map((x,i)=>[x,run.prefix[i]]),color:'#344d69',label:'Seed '+run.seed}];
 if(state.paired)prefixes.push({points:prefixX.map((x,i)=>[x,other.prefix[i]]),color:'#344d69',label:'Seed '+other.seed,dash:true});
 chart($('prefixChart'),prefixes,0,5,250,190,'Actual prefix measurements through 5%');
 $('prefixValues').replaceChildren();prefixX.forEach((x,i)=>{const tr=document.createElement('tr');cell(tr,x+'%');cell(tr,fmt(run.prefix[i]),'numeric');cell(tr,state.paired?fmt(other.prefix[i]):'—','numeric');$('prefixValues').append(tr);});
 const methods=[state.method,...(state.reference&&state.reference!==state.method?[state.reference]:[])],series=[];
 methods.forEach(method=>{[run,...(state.paired?[other]:[])].forEach((r,i)=>series.push({points:futureX.map((x,j)=>[x,r.predictions[method][j]]),color:METHODS[method].color,label:METHODS[method].name+' · seed '+r.seed,dash:i===1}));});
 if(state.revealed){[run,...(state.paired?[other]:[])].forEach((r,i)=>series.push({points:futureX.slice(0,state.revealed).map((x,j)=>[x,r.future[j]]),color:'#172431',label:'Measured · seed '+r.seed,dash:i===1,truth:true}));}
 // The y-domain depends only on visible forecasts and already revealed outcomes.
 const chartWidth=Math.max(300,Math.round($('forecastChart').getBoundingClientRect().width||820)),chartHeight=chartWidth<500?300:350;
 $('forecastChart').setAttribute('viewBox',`0 0 ${chartWidth} ${chartHeight}`);
 chart($('forecastChart'),series,5,100,chartWidth,chartHeight,'Saved forecasts with a solid line for the selected seed and dashes for its pair.');
 $('legend').replaceChildren();methods.forEach(m=>legendItem($('legend'),METHODS[m].name,METHODS[m].color,false));
 legendItem($('legend'),'Selected seed '+run.seed,'#65717d',false);if(state.paired)legendItem($('legend'),'Paired seed '+other.seed,'#65717d',true);if(state.revealed)legendItem($('legend'),'Measured outcomes','#172431',false);
 $('methodDescription').textContent=METHODS[state.method].description;
 $('revealLabel').textContent=state.revealed+' / 19'+(state.revealed?' · '+Math.round(futureX[state.revealed-1])+'%':'');$('reveal').textContent=state.revealed===19?'Hide measured future':'Reveal measured future';
 const predicted=run.predictions[state.method][18];$('forecastEnd').textContent=fmt(predicted);$('observedEnd').textContent=state.revealed===19?fmt(run.future[18]):'Hidden';$('endpointError').textContent=state.revealed===19?fmt(Math.abs(predicted-run.future[18])):'Hidden';
 $('observedEnd').className=$('endpointError').className=state.revealed===19?'':'hidden-value';
 $('stateValues').replaceChildren();Object.keys(run.state).sort().forEach(key=>{const tr=document.createElement('tr');cell(tr,key);cell(tr,Number(run.state[key]).toPrecision(5),'numeric');cell(tr,state.paired&&other.state[key]!==undefined?Number(other.state[key]).toPrecision(5):'—','numeric');$('stateValues').append(tr);});
 $('queryValues').replaceChildren();futureX.forEach((x,i)=>{const tr=document.createElement('tr');cell(tr,Math.round(x)+'%');cell(tr,String(Math.round(run.steps*x/100)),'numeric');cell(tr,fmt(run.predictions[state.method][i]),'numeric');cell(tr,state.reference?fmt(run.predictions[state.reference][i]):'—','numeric');cell(tr,i<state.revealed?fmt(run.future[i]):'Hidden','numeric');$('queryValues').append(tr);});
}
function render(){syncControls();overview();replay();}
recipes.forEach(r=>option($('recipe'),r,r));[200,400].forEach(n=>option($('budget'),n,n+' updates'));['cosine','flat'].forEach(s=>option($('schedule'),s,s==='cosine'?'Cosine decay':'Flat after warmup'));
option($('reference'),'','No reference');DATA.methods.forEach(m=>{option($('method'),m,METHODS[m].name);option($('reference'),m,METHODS[m].name);});
$('recipe').onchange=e=>{state.recipe=e.target.value;state.revealed=0;render();};$('budget').onchange=e=>{state.budget=Number(e.target.value);state.revealed=0;render();};$('schedule').onchange=e=>{state.schedule=e.target.value;state.revealed=0;render();};$('seed').onchange=e=>{state.seedSlot=Number(e.target.value);state.revealed=0;render();};
$('method').onchange=e=>{state.method=e.target.value;if(state.reference===state.method)state.reference='';render();};$('reference').onchange=e=>{state.reference=e.target.value;render();};$('paired').onchange=e=>{state.paired=e.target.checked;render();};
$('nextRecipe').onclick=()=>{state.recipe=recipes[(recipes.indexOf(state.recipe)+1)%recipes.length];state.revealed=0;render();};$('otherSeed').onclick=()=>{state.seedSlot=1-state.seedSlot;state.revealed=0;render();};$('otherSchedule').onclick=()=>{state.schedule=state.schedule==='cosine'?'flat':'cosine';state.revealed=0;render();};
$('reveal').onclick=()=>{state.revealed=state.revealed===19?0:19;render();};$('timeline').oninput=e=>{state.revealed=Number(e.target.value);syncControls();replay();};$('reset').onclick=()=>{Object.assign(state,{recipe:recipes[0],budget:200,schedule:'cosine',seedSlot:0,method:DATA.methods.includes('corrected_full')?'corrected_full':'progress_full',reference:'lookup',paired:true,revealed:0});render();};
$('runCount').textContent=DATA.cohort.runs;$('recipeCount').textContent=DATA.cohort.recipes;$('exampleRule').textContent=DATA.example_rule;
[['Plan SHA256',DATA.provenance.plan_sha256],['Predictions SHA256',DATA.provenance.predictions_sha256],['Corrections SHA256',DATA.provenance.corrections_sha256||'No follow-up'],['Evaluator SHA256',DATA.provenance.evaluator_sha256],['Renderer SHA256',DATA.renderer_sha256],['Hashed input run files',Object.keys(DATA.provenance.input_sha256_by_run).length],['Cross-fit certification','Not established by this viewer']].forEach(([label,value])=>{const p=document.createElement('p');p.textContent=label+': '+value;$('provenance').append(p);});
render();
window.addEventListener('resize',replay);
</script></body></html>'''


def render(plan_path, input_dir, predictions_path, output, residual=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Output already exists; select a fresh HTML path")
    payload = build_payload(plan_path, input_dir, predictions_path, residual)
    # JSON is embedded as text; escaping angle brackets prevents script-tag injection.
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(HTML.replace("__PAYLOAD__", encoded))
    return {"output": str(output), "runs": payload["cohort"]["runs"], "recipes": payload["cohort"]["recipes"],
            "methods": len(payload["methods"]), "bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--residual", type=Path, help="Include independently checked post-hoc corrections")
    args = parser.parse_args(argv)
    try:
        result = render(args.plan, args.input, args.predictions, args.output, args.residual)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.exit(1, f"Replay rejected: {exc}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
