#!/usr/bin/env python3
"""Build an offline, retrospective Marin forecast replay from saved receipts.

Usage: python3 scripts/render_forecast_replay.py --output reports/replay.html
No model is fitted or queried. Only compact derived values enter the HTML.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

METHODS = ("extratrees_config", "extratrees_prefix", "progress_config", "progress_prefix")


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["partition"] == "test"]
    indexed = {row["run_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate test run IDs: {path}")
    return indexed


def collect(run, count):
    panel = next(p for p in json.loads((run / "summary.json").read_text())["panels"]
                 if p["cohort"] == "ncpl-marin" and p["prefix"] == 0.05)
    selected = panel["selected_by_development"]
    if selected not in METHODS:
        raise ValueError("Development-selected method is outside the four replay methods")
    folder = run / "ncpl-marin" / "prefix-0.05"
    truth = load_rows(folder / "truth.jsonl")
    predictions = {m: load_rows(folder / f"{m}-ensemble-test-predictions.jsonl") for m in METHODS}
    if len(truth) != count or any(set(p) != set(truth) for p in predictions.values()):
        raise ValueError("Expected the same complete test population in every file")
    cases, errors = [], {m: defaultdict(list) for m in METHODS}
    for rid in sorted(truth):
        actual = truth[rid]["truth"]
        reference = predictions[METHODS[0]][rid]
        horizon, steps = reference["query_horizon"], reference["query_steps"]
        if len(steps) != 5 or steps != truth[rid]["query_steps"] or steps[-1] != horizon:
            raise ValueError("Expected five matched queries including the observed endpoint")
        if horizon <= 0 or len(actual) != 5 or not all(math.isfinite(v) for v in actual):
            raise ValueError("Invalid endpoint or actual values")
        values = []
        for method in METHODS:
            receipt = predictions[method][rid]
            if (receipt["output_status"] != "ok" or receipt["prospective_sealing"]
                    or receipt["target_kind"] != "retrospective_observed_endpoint"
                    or receipt["query_steps"] != steps or receipt["query_horizon"] != horizon
                    or receipt["visible_prefix_sha256"] != reference["visible_prefix_sha256"]
                    or receipt["lineage_cluster_id"] != reference["lineage_cluster_id"]
                    or not 0 <= receipt["last_observed_step"] <= receipt["cutoff_step"] <= .05 * horizon):
                raise ValueError("Incompatible receipt context or observation cutoff")
            forecast = receipt["predictions"]
            if len(forecast) != 5 or not all(math.isfinite(v) for v in forecast):
                raise ValueError("Invalid forecast values")
            values.append([round(v, 6) for v in forecast])
            errors[method][receipt["lineage_cluster_id"]].append(forecast[-1] - actual[-1])
        cases.append({"x": [round(t / horizon, 6) for t in steps],
                      "y": [round(v, 6) for v in actual], "p": values,
                      "seen": round(reference["last_observed_step"] / horizon, 6),
                      "points": reference["prefix_points"]})
    aggregates = []
    for method in METHODS:
        groups = errors[method]
        flat = [v for group in groups.values() for v in group]
        aggregates.append({"mae": statistics.mean(statistics.mean(map(abs, g)) for g in groups.values()),
                           "hits": sum(abs(math.expm1(v)) <= .01 for v in flat), "groups": len(groups)})
    return {"cases": cases, "aggregates": aggregates, "selected": METHODS.index(selected)}


HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Early training forecast · retrospective replay</title>
<style>
:root{color-scheme:light;--ink:#142b36;--muted:#526875;--teal:#087f84;--orange:#bd5819;--line:#dce5e6}*{box-sizing:border-box}body{margin:0;background:#f1f5f4;color:var(--ink);font:16px/1.5 system-ui,-apple-system,sans-serif}main{max-width:1100px;margin:auto;padding:42px 24px 32px}h1{font-size:clamp(30px,5vw,48px);line-height:1.1;letter-spacing:-1.6px;margin:13px 0}h2{font-size:20px;margin:0 0 8px}p{margin:8px 0}.eyebrow{font-size:12px;letter-spacing:1.7px;font-weight:750;text-transform:uppercase;color:var(--teal)}.intro{max-width:760px;color:var(--muted)}.note{background:#e6eeee;border-left:3px solid var(--teal);padding:12px 16px;margin:22px 0;font-size:14px}.card{background:white;border:1px solid var(--line);border-radius:16px;padding:22px;margin-top:18px}.toolbar{display:grid;grid-template-columns:1fr 1.4fr auto;gap:18px;align-items:end}label{display:block;font-size:13px;font-weight:650;margin-bottom:6px}select,button{font:inherit;border:1px solid #b8c9cb;border-radius:8px;min-height:44px;padding:8px 12px;background:white;color:var(--ink)}select{width:100%}button{cursor:pointer}button:hover{background:#eaf2f2}button:disabled{opacity:.4;cursor:default}button:focus-visible,select:focus-visible{outline:3px solid #55b7b9;outline-offset:2px}.nav{display:flex;gap:7px}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:18px}.stat{border-top:1px solid var(--line);padding-top:13px}.number{font-size:28px;font-weight:720;letter-spacing:-.7px;font-variant-numeric:tabular-nums}.small{font-size:13px;color:var(--muted)}.plothead{display:flex;justify-content:space-between;gap:18px;align-items:center}.primary{background:var(--teal);border-color:var(--teal);color:white;font-weight:650}.primary:hover{background:#096b70}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:13px;margin-top:12px}.legend span:before{content:'';display:inline-block;width:18px;height:3px;background:var(--teal);margin-right:7px;vertical-align:middle}.legend .actual:before{background:var(--orange)}svg{width:100%;height:auto;display:block;margin-top:12px}.endpoints{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;padding:16px 0;border-top:1px solid var(--line)}.tablewrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:10px 8px;border-bottom:1px solid var(--line);white-space:nowrap}th:first-child,td:first-child{text-align:left}th{font-size:12px;color:var(--muted)}footer{font-size:13px;color:var(--muted);margin-top:22px}#caseContext{margin-bottom:12px}.aggregate-title{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}@media(max-width:650px){main{padding:25px 14px}.card{padding:16px}.toolbar{grid-template-columns:1fr}.nav button{flex:1}.plothead{align-items:start;flex-direction:column}.primary{width:100%}.stats,.endpoints{gap:10px}.number{font-size:23px}.small{font-size:12px}.stats .stat{padding-top:10px}}
@media(max-width:650px){.endpoints .number{font-size:18px}.stats{grid-template-columns:1fr}.stats .stat{display:flex;gap:18px;align-items:center}.stats .number{min-width:100px}}
.toolbar>*{min-width:0}select{min-width:0;max-width:100%}.switch{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}.switch label{margin:0}.switch select{width:auto;max-width:100%;background:#edf6f4}.switch .small{flex-basis:100%}.number{font-variant-numeric:tabular-nums}
@media(max-width:750px){.toolbar{grid-template-columns:minmax(0,1fr)}.number{font-size:clamp(17px,5vw,23px)}.endpoints{grid-template-columns:repeat(3,minmax(0,1fr))}.switch select{width:100%}.tablewrap th,.tablewrap td{font-size:12px;padding:9px 4px}}
</style>
<main><div class="eyebrow">Marin · C4 validation loss</div>
<h1>How close was the 5% forecast?</h1>
<p class="intro">Compare the forecast with five later measurements from the same run. Loss is measured in <strong>nats per token</strong>. Lower is better.</p>
<div class="note"><strong>Retrospective replay.</strong> This file contains historical forecasts and actual values. The endpoint is the last recorded measurement. We don’t know whether each run finished as planned.</div>
<section class="card"><div class="switch"><label for="panel">Evaluation</label><select id="panel"><option value="0">Familiar sizes · 194 runs</option><option value="1">Unseen 1.2B size · 38 runs</option></select><span class="small" id="scope"></span></div><div class="toolbar"><div><label for="case">Case</label><select id="case"></select></div><div><label for="method">Forecast method</label><select id="method"></select></div><div class="nav"><button id="prev" aria-label="Previous case">← Previous</button><button id="next" aria-label="Next case">Next →</button></div></div><p id="selectionNote" class="small"></p></section>
<section class="card"><div class="plothead"><div><h2 id="caseTitle"></h2><p class="small" id="caseContext"></p></div><button class="primary" id="reveal">Reveal actual</button></div>
<div class="legend"><span>Saved forecast</span><span class="actual" id="actualLegend" hidden>Recorded actual</span></div><div id="plot"></div>
<p class="small">The shaded region marks the first 5% of the recorded run. Lines connect the five forecast positions.</p>
<div class="endpoints" aria-live="polite"><div><div class="small">Predicted endpoint loss</div><div class="number" id="predEnd"></div></div><div><div class="small">Actual endpoint loss</div><div class="number" id="actualEnd">—</div></div><div><div class="small">Absolute endpoint error</div><div class="number" id="errorEnd">—</div></div></div>
<div class="tablewrap"><table><thead><tr><th>Query position</th><th>Forecast</th><th>Actual</th><th>Absolute error</th></tr></thead><tbody id="queryTable"></tbody></table></div></section>
<section class="card"><div class="aggregate-title"><h2>Selected method across this evaluation</h2><span class="small">All runs included</span></div><div class="stats"><div class="stat"><div class="number" id="mae"></div><div class="small">Endpoint MAE · nats/token<br>Equal weight per related-run group</div></div><div class="stat"><div class="number" id="hits"></div><div class="small">Endpoints within 1% perplexity<br>Equal weight per run</div></div><div class="stat"><div class="number" id="groups"></div><div class="small">Groups of related runs</div></div></div></section>
<footer><p>Methods use configuration and, where indicated, observations available by 5% of the supplied horizon. No later observations are supplied to these saved forecasts, and the observation window never advances between queries.</p><p>Cases are anonymously numbered in sorted source-ID order, without selection by prediction error. The default method was chosen using development endpoint MAE. This exposed retrospective comparison does not establish transfer to new datasets, larger scales, calibrated uncertainty, or training-compute savings. The viewer works entirely offline.</p></footer></main>
<script>
const panels=__DATA__;let DATA=panels[0];
const names=['Recipe only','Recipe + 5% history','Recipe + relative time','Recipe + relative time + 5% history'];
const $=id=>document.getElementById(id), fmt=n=>n.toFixed(5);let index=0,method=DATA.selected,revealed=false;
function choosePanel(){
 DATA=panels[Number($('panel').value)];index=0;method=DATA.selected;revealed=false;
 $('scope').textContent=$('panel').value==='0'?'All sizes appeared in training. Groups of related runs were held out.':'All 1.2B runs were held out together. The largest training size was 537M. Some runs also lasted longer.';
 $('case').innerHTML=DATA.cases.map((_,i)=>`<option value="${i}">Case ${String(i+1).padStart(3,'0')} of ${DATA.cases.length}</option>`).join('');
$('method').innerHTML=names.map((name,i)=>`<option value="${i}">${name}</option>`).join('');$('method').value=method;render();}
$('panel').onchange=choosePanel;
function chart(c,p){
 const all=revealed?p.concat(c.y):p,lo=Math.min(...all),hi=Math.max(...all),pad=Math.max((hi-lo)*.17,.025),min=lo-pad,max=hi+pad;
 const width=Math.max(260,$('plot').clientWidth),right=width-22,X=x=>48+x*(right-48),Y=y=>285-(y-min)/(max-min)*240;
 let s=`<svg viewBox="0 0 ${width} 340" role="img" aria-label="Forecast loss at five future query positions, with actual values when revealed"><text x="48" y="17" fill="#526875" font-size="12">C4 validation loss · nats/token</text>`;
 s+=`<rect x="48" y="37" width="${(right-48)*.05}" height="248" fill="#eaf3f2"/>`;
 for(let i=0;i<=4;i++){const y=min+(max-min)*i/4;s+=`<line x1="48" x2="${right}" y1="${Y(y)}" y2="${Y(y)}" stroke="#e4ebec"/><text x="40" y="${Y(y)+4}" text-anchor="end" fill="#526875" font-size="12">${y.toFixed(2)}</text>`;const x=i/4;s+=`<text x="${X(x)}" y="310" text-anchor="middle" fill="#526875" font-size="12">${x*100}%</text>`;}
 const series=(values,color,dashed)=>`<polyline points="${values.map((y,i)=>`${X(c.x[i])},${Y(y)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="3" ${dashed?'stroke-dasharray="7 5"':''}/>`+values.map((y,i)=>`<circle cx="${X(c.x[i])}" cy="${Y(y)}" r="4.5" fill="${color}"><title>${(100*c.x[i]).toFixed(2)}%: ${fmt(y)} nats/token</title></circle>`).join('');
 s+=series(p,'#087f84',false);if(revealed)s+=series(c.y,'#bd5819',true);return s+'</svg>';
}
function render(){
 const c=DATA.cases[index],p=c.p[method],a=DATA.aggregates[method];$('case').value=index;
 $('caseTitle').textContent=`Case ${String(index+1).padStart(3,'0')} · one fixed forecast`;
 $('caseContext').textContent=`${c.points} observations available, latest at ${(100*c.seen).toFixed(2)}% of the supplied horizon. Configuration-only methods do not use their loss values.`;
 $('selectionNote').textContent=`Relative time divides the requested step by the supplied run length. Each evaluation starts with the method chosen on development runs.`;
 $('predEnd').textContent=fmt(p[4]);$('actualEnd').textContent=revealed?fmt(c.y[4]):'—';$('errorEnd').textContent=revealed?fmt(Math.abs(p[4]-c.y[4])):'—';
 $('plot').innerHTML=chart(c,p);$('actualLegend').hidden=!revealed;$('reveal').textContent=revealed?'Hide actual':'Reveal actual';$('reveal').setAttribute('aria-pressed',revealed);
 $('queryTable').innerHTML=p.map((v,i)=>`<tr><td>${(100*c.x[i]).toFixed(2)}%</td><td>${fmt(v)}</td><td>${revealed?fmt(c.y[i]):'—'}</td><td>${revealed?fmt(Math.abs(v-c.y[i])):'—'}</td></tr>`).join('');
 $('mae').textContent=fmt(a.mae);$('hits').textContent=`${a.hits} / ${DATA.cases.length}`;$('groups').textContent=a.groups;$('prev').disabled=index===0;$('next').disabled=index===DATA.cases.length-1;
}
function move(n){index=n;revealed=false;render();}$('case').onchange=e=>move(Number(e.target.value));$('method').onchange=e=>{method=Number(e.target.value);revealed=false;render();};$('prev').onclick=()=>move(index-1);$('next').onclick=()=>move(index+1);$('reveal').onclick=()=>{revealed=!revealed;render();};window.addEventListener('resize',render);choosePanel();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/forecasting-progress-20261226"))
    parser.add_argument("--size-run", type=Path, default=Path("runs/forecasting-size-20261226"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = [collect(args.run, 194), collect(args.size_run, 38)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "cases": [len(p["cases"]) for p in data], "methods": len(METHODS),
                      "default_method": [METHODS[p["selected"]] for p in data], "bytes": args.output.stat().st_size,
                      "status": "offline retrospective replay; no new fitting or inference"}))


if __name__ == "__main__":
    main()
