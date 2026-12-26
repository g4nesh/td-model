#!/usr/bin/env python3
"""Render complete locked horizon forecasts as a self-contained offline explorer.

Usage: .venv/bin/python scripts/render_horizon_pilot.py ROOT FRESH_OUTPUT.html
No fitting or network access. Recomputes descriptive metrics from the saved data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdmodel.horizon_metrics import evaluate, read, loads, sha, check, FIELDS, score  # noqa: E402


def build_payload(root):
    root = Path(root)
    report = evaluate(root)  # Reject incomplete, duplicate, nonfinite or mismatched cells.
    prov = report["provenance"]

    def verified(path, expected):
        raw = path.read_bytes()
        check(hashlib.sha256(raw).hexdigest() == expected, f"Changed input: {path}")
        return loads(raw.decode())

    plan = verified(root/"plan.json", prov["plan_sha256"])
    manifest = verified(root/"forecasts/manifest.json", prov["forecast_manifest_sha256"])
    check(manifest.get("plan_sha256") == prov["plan_sha256"], "Manifest/plan hash mismatch")
    lock_path = root/"forecasts/lock.json"
    lock = read(lock_path)
    lock_hash = sha(lock_path)
    for name in ("manifest.json", "predictions.jsonl", "parameters.json"):
        check(sha(root/"forecasts"/name) == lock[name], f"Changed locked {name}")
    raw = (root/"forecasts/predictions.jsonl").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == prov["predictions_sha256"], "Predictions changed during rendering")
    predictions = {r["run_id"]: {} for r in plan}
    for line in raw.decode().splitlines():
        if line.strip():
            row = loads(line)
            predictions[row["run_id"]][row["method"]] = row["prediction"]
    rows = []
    for r in sorted(plan, key=lambda r: (r["recipe"], r["steps"], r["schedule"], r["seed"])):
        rid = r["run_id"]
        prefix = verified(root/"prefix"/(rid+".json"), manifest["prefix_sha256"][rid])
        outcome = verified(root/"outcomes"/(rid+".json"), prov["outcome_sha256_by_run"][rid])
        check(all(type(prefix[k]) is type(r[k]) and prefix[k] == r[k] for k in FIELDS), "Prefix/plan mismatch")
        check(prefix.get("status") == "completed", "Incomplete prefix")
        check(outcome.get("forecast_lock") == lock_hash, "Outcome references a different forecast lock")
        check(outcome.get("prefix") == prefix.get("prefix") and
              outcome.get("prefix_steps") == prefix.get("prefix_steps"), "Outcome/prefix mismatch")
        values, steps = prefix.get("prefix"), prefix.get("prefix_steps")
        check(isinstance(values, list) and len(values) == 4 and
              all(type(v) in (int, float) and np.isfinite(v) and v >= 0 for v in values), "Invalid visible prefix")
        expected = [0, r["steps"]//100, r["steps"]//40, r["steps"]//20]
        check(steps == expected, "Unexpected fixed-prefix query steps")
        future_steps = [r["steps"]*i//100 for i in range(10, 101, 5)]
        check(outcome.get("future_steps") == future_steps, "Unexpected future query steps")
        rows.append({**r, "prefix": values, "prefix_steps": steps, "future": outcome["future"],
                     "future_steps": future_steps, "predictions": predictions[rid]})
    scopes = {"all": list(range(len(rows)))}
    for steps in sorted({r["steps"] for r in rows}, reverse=True):
        scopes[f"budget:{steps}"] = [i for i, r in enumerate(rows) if r["steps"] == steps]
    for cohort in report["population"]["cohorts"]:
        scopes[f"cohort:{cohort}"] = [i for i, r in enumerate(rows) if r["cohort"] == cohort]
    summaries = {}
    for scope, indices in scopes.items():
        truth = np.array([rows[i]["future"] for i in indices])
        summaries[scope] = {m: score(np.array([rows[i]["predictions"][m] for i in indices]), truth)
                            for m in manifest["methods"]}
    return {"rows": rows, "methods": manifest["methods"], "summary": summaries,
            "population": report["population"], "comparisons": report["comparisons"],
            "provenance": {**prov, "lock_sha256": lock_hash,
                "prefix_sha256": manifest["prefix_sha256"], "renderer_sha256": sha(__file__),
                "rendered_utc": datetime.now(timezone.utc).isoformat()},
            "manifest": {"locked_utc": lock.get("locked_utc"),
                         "primary": manifest.get("primary", [manifest.get("primary_law"), "anchor"]),
                         "parent_lock": manifest.get("parent_lock")},
            "adaptation_rows": len(manifest.get("donor_sha256", {})),
            "longest": max(r["steps"] for r in rows),
            "history_runs": len(manifest.get("historical_sha256", {})),
            "calibration_runs": len(manifest.get("calibration_sha256", {})),
            "interpretation": report["interpretation"]}


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Beyond the prefix · horizon forecast explorer</title><style>
:root{--ink:#172b35;--muted:#60717a;--line:#dde4e5;--paper:#f4f6f4;--purple:#6851c7;--green:#14776b;--soft:#f1edfc}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.55 system-ui,-apple-system,sans-serif}main{max-width:1260px;margin:auto;padding:36px 26px 50px}h1{font-size:clamp(32px,5vw,52px);letter-spacing:-.05em;line-height:1.08;margin:10px 0 16px}h2{font-size:20px;letter-spacing:-.02em;margin:0}p{margin:8px 0}.eyebrow{font-size:11px;font-weight:750;letter-spacing:.13em;text-transform:uppercase;color:var(--green)}.lede{max-width:780px;color:var(--muted);font-size:16px}.badge{background:#e4f1ec;border:1px solid #c6dfd5;color:#276250;border-radius:20px;padding:5px 11px;font-size:11px;white-space:nowrap}header,.heading{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}.notice{border-left:3px solid #b99055;background:#fffaf1;padding:12px 16px;margin:22px 0;color:#775b34;font-size:13px}.panel{padding:24px;background:white;border:1px solid var(--line);border-radius:15px;margin:20px 0}.muted,.note{color:var(--muted)}.note{font-size:12px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.stat{border:1px solid var(--line);background:white;border-radius:12px;padding:15px 19px}.stat strong{display:block;font-size:26px;letter-spacing:-.04em}.stat span{font-size:12px;color:var(--muted)}select,button,input{font:inherit}select,button{border:1px solid var(--line);border-radius:8px;padding:8px 11px;background:white;color:var(--ink);min-height:38px}button{cursor:pointer}button:hover{border-color:var(--purple)}button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #baa9ef;outline-offset:2px}select{max-width:100%;width:100%}.controls{display:grid;grid-template-columns:2fr 2fr 1.5fr 1fr;gap:12px;margin:18px 0}label{display:flex;flex-direction:column;gap:5px;color:var(--muted);font-size:12px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th{text-align:right;color:var(--muted);font-size:10px;letter-spacing:.04em;text-transform:uppercase;border-bottom:1px solid var(--line);padding:10px;white-space:nowrap}td{text-align:right;padding:10px;border-bottom:1px solid #edf0f0;font-size:12px;white-space:nowrap}th:first-child,td:first-child{text-align:left}tbody tr:last-child td{border:0}.scroll{overflow:auto}.method-scroll{max-height:420px}.method{border:0;background:transparent;padding:0;text-align:left;font-size:12px;min-height:24px}.active{background:var(--soft)}.method.active{font-weight:750}.positive{color:var(--green)}.negative{color:#a65a49}.tag{background:#f0f3f3;padding:3px 7px;border-radius:5px;font-size:11px}.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);font-size:12px;margin:7px 0}.swatch{display:inline-block;width:22px;border-top:3px solid;margin-right:5px;vertical-align:middle}.dashed{border-top-style:dashed}.run-meta{font:11px/1.7 ui-monospace,monospace;overflow-wrap:anywhere;color:var(--muted)}svg{width:100%;height:auto;display:block}svg text{font-family:inherit;font-size:11px;fill:var(--muted)}.charts{display:grid;grid-template-columns:230px 1fr;gap:22px;margin-top:18px}.prefix{border-radius:10px;background:#f8f7fc;padding:16px}.actions{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0}.primary{background:var(--purple);color:white;border-color:var(--purple)}.reveal{display:grid;grid-template-columns:auto 1fr auto;gap:14px;align-items:center;border-top:1px solid var(--line);padding-top:13px}input[type=range]{width:100%;accent-color:var(--purple)}.readouts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:15px}.readouts div{border:1px solid var(--line);border-radius:9px;padding:12px}.readouts strong{display:block;font-size:22px}.readouts span{font-size:11px;color:var(--muted)}details{border-top:1px solid var(--line);padding-top:14px;margin-top:18px}summary{cursor:pointer;font-weight:650;font-size:12px}pre{font:11px/1.65 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto}.small-grid{display:grid;grid-template-columns:1fr 1fr;gap:25px}footer{font-size:12px;color:var(--muted)}@media(max-width:850px){.controls{grid-template-columns:1fr 1fr}.charts{grid-template-columns:1fr}.prefix{display:grid;grid-template-columns:1fr 1fr;gap:15px}.heading{flex-direction:column;gap:8px}.small-grid{grid-template-columns:1fr}.panel{padding:19px}}@media(max-width:540px){main{padding:22px 12px}header{display:block}.badge{display:inline-block;margin-top:12px}.stats{grid-template-columns:1fr 1fr;gap:8px}.stat{padding:12px}.stat strong{font-size:23px}.panel{padding:15px}.prefix{grid-template-columns:1fr}.reveal{grid-template-columns:1fr auto}.reveal button{grid-column:1/-1}.readouts{gap:5px}.readouts div{padding:8px}.readouts strong{font-size:18px}td,th{padding:8px}.controls{gap:8px}}
</style></head><body><main>
<header><div><div class="eyebrow">Training dynamics · locked forecast study</div><h1>Beyond the prefix.</h1><p class="lede">Four early observations. Nineteen future predictions. Explore how far the saved forecasts travel across training duration and learning-rate schedules.</p></div><span class="badge">Offline · complete grid verified</span></header>
<div class="notice"><strong>A small-model exploratory study.</strong> Forecasts use a fixed 5% prefix and the known training plan. The measured suffix is embedded for replay. These results do not establish near-exact prediction of large models, new datasets or unrestricted training recipes.</div>
<div class="stats"><div class="stat"><strong id="runs"></strong><span>real completed runs</span></div><div class="stat"><strong id="recipes"></strong><span>LR / weight-decay recipes</span></div><div class="stat"><strong id="methods"></strong><span>saved forecast methods</span></div><div class="stat"><strong>4 → 19</strong><span>prefix → future queries</span></div></div>
<section class="panel"><div class="heading"><div><h2>Does accuracy survive the longer horizon?</h2><p class="muted">Compare schedules using mean absolute error in validation loss, measured in nats per byte. Lower is better.</p></div><span id="contrast" class="tag"></span></div>
<div class="controls"><label>Selected method<select id="method"></select></label><label>Comparator<select id="reference"></select></label><label>Method table population<select id="scope"></select></label><label>Relative PPL tolerance<select id="tolerance"><option value="0.01">1%</option><option value="0.02" selected>2%</option><option value="0.05">5%</option></select></label></div>
<div class="scroll"><table><thead><tr><th>Duration / schedule</th><th>Runs</th><th>Selected all 19</th><th>Comparator all 19</th><th>Gain ↓ error</th><th>First (10%)</th><th>25–100%</th><th>Endpoint</th><th>PPL endpoint</th><th>PPL all 19</th></tr></thead><tbody id="cohorts"></tbody></table></div><p class="note">Positive gain = comparator MAE minus selected MAE. PPL hits mean |exp(predicted loss − observed loss) − 1| ≤ tolerance. “All 19” is the fraction of runs hitting the tolerance at every query, not average point accuracy.</p>
<details open><summary>All saved methods · click a row to compare</summary><div class="scroll method-scroll"><table><thead><tr><th>Method</th><th>All 19 MAE</th><th>First (10%)</th><th>25–100%</th><th>Endpoint</th><th>PPL endpoint</th><th>PPL all 19</th></tr></thead><tbody id="methodRows"></tbody></table></div><p class="note">Methods stay in manifest order, without selecting a winner from these outcomes. The first-query and 25–100% columns distinguish an early fit from sustained forecasting accuracy.</p></details><p id="interval" class="note"></p></section>
<section class="panel"><div class="heading"><div><h2>One run, one frozen forecast.</h2><p class="muted">The initial example is the alphabetically first recipe, longest cosine cohort and lower seed. It is selected without using forecast errors.</p></div><button id="reset">Reset example</button></div>
<div class="controls"><label>Recipe<select id="recipe"></select></label><label>Duration / schedule<select id="cohort"></select></label><label>Seed<select id="seed"></select></label><label>Chart window<select id="window"><option value="all">10–100%</option><option value="later">25–100%</option></select></label></div>
<div class="actions"><button id="nextRecipe">Next recipe →</button><button id="otherSeed">Other matched seed</button><button id="otherCohort">Next duration / schedule</button></div><div id="meta" class="run-meta"></div>
<div class="charts"><aside class="prefix"><div><span class="tag">Observed at ≤5%</span><p class="note">Only these four scalar measurements and the recorded cutoff state are available to the forecast methods. The context stays fixed as later outcomes are revealed.</p><svg id="prefixChart" viewBox="0 0 240 170" role="img" aria-label="Observed fixed prefix"></svg></div><table><thead><tr><th>Update</th><th>Loss</th></tr></thead><tbody id="prefixRows"></tbody></table></aside><div><svg id="chart" viewBox="0 0 820 350" role="img" aria-label="Selected forecast, comparator and measured future"></svg><div id="legend" class="legend"></div><div class="reveal"><button class="primary" id="reveal">Reveal measured future</button><input id="timeline" type="range" min="0" max="19" value="0" aria-label="Future points revealed"><span id="revealLabel" class="note" aria-live="polite"></span></div><div class="readouts"><div><span>Selected endpoint</span><strong id="predEnd"></strong></div><div><span>Measured endpoint</span><strong id="trueEnd"></strong></div><div><span>Endpoint PPL error</span><strong id="pplError"></strong></div></div></div></div>
<details><summary>Exact saved query values</summary><div class="scroll"><table><thead><tr><th>Progress</th><th>Update</th><th>Selected</th><th>Comparator</th><th>Measured</th></tr></thead><tbody id="queries"></tbody></table></div></details><p class="note">Connecting lines are visual guides between logged points. Revealing outcomes does not refit or update any forecast. All aggregate tables already use the complete outcomes.</p></section>
<section class="panel small-grid"><div><h2>What this can tell us</h2><p class="note">The test grid contains ten recipe combinations, two seeds per recipe/cohort, one small byte-level model and the same WikiText-2 training/validation setting. Seeds are repetitions, not independent recipe families. Duration, schedule, unseen intermediate learning rates and cutoff-state information are evaluated together.</p><p class="note" id="history"></p><p class="note">The local forecast lock and every prefix/outcome binding are checked. This verifies artifact consistency; it does not independently establish cross-fit independence or eliminate exploratory multiple comparisons. Any interval shown is descriptive, with recipe resampling.</p></div><div><h2>Inspect the receipts</h2><p class="note">This file contains all plotted numbers, runs and methods. It makes no external requests. Metrics were recomputed from complete saved outcomes during rendering.</p><details><summary>Hashes and provenance</summary><pre id="provenance"></pre></details><p class="note" id="interpretation"></p></div></section><footer>Fixed-prefix forecasting · outcomes are observations, methods are exploratory comparisons · no claim of general-purpose training simulation.</footer>
</main><script id="data" type="application/json">__PAYLOAD__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id), esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])), fmt=n=>Number(n).toFixed(4), pct=n=>(100*n).toFixed(1)+'%', options=(id,values,label=x=>x)=>{$(id).innerHTML=values.map(v=>`<option value="${esc(v)}">${esc(label(v))}</option>`).join('')};
const cohorts=[...new Set(D.rows.map(r=>r.cohort))].sort((a,b)=>{const x=D.rows.find(r=>r.cohort===a),y=D.rows.find(r=>r.cohort===b);return y.steps-x.steps||x.schedule.localeCompare(y.schedule)}), recipes=[...new Set(D.rows.map(r=>r.recipe))].sort();
const labelScope=k=>k==='all'?'All runs':k.startsWith('budget:')?k.split(':')[1]+' steps · all schedules':k.slice(7);
options('method',D.methods);options('reference',D.methods);options('scope',Object.keys(D.summary),labelScope);options('recipe',recipes);options('cohort',cohorts);
const [primary,baseline]=D.manifest.primary;
$('method').value=D.methods.includes(primary)?primary:D.methods[0];$('reference').value=baseline;$('scope').value='budget:'+D.longest;
$('contrast').textContent='Primary comparison · '+$('method').value+' vs '+baseline;
$('runs').textContent=D.rows.length;$('recipes').textContent=recipes.length;$('methods').textContent=D.methods.length;
$('history').textContent=D.manifest.parent_lock?
`The first 29 methods reuse a frozen model. Five additional methods draw on the previous 800-step results. The residual and bias corrections use ${D.adaptation_rows} completed runs. The routed method chooses by schedule. Models using the 600-step data have more history than the primary blend.`:
`The forecast manifest records ${D.history_runs} historical runs and ${D.calibration_runs} additional calibration runs. Methods with the “_600” suffix explicitly include the 600-step calibration data and use more history than their base versions.`;
$('provenance').textContent=JSON.stringify({manifest:D.manifest,...D.provenance},null,2);$('interpretation').textContent=D.interpretation;
function hit(s){const x=s.relative_perplexity_hits[$('tolerance').value];return [`${x.endpoint_count}/${s.runs} · ${pct(x.endpoint_fraction)}`,`${x.all_count}/${s.runs} · ${pct(x.all_fraction)}`]}
function tables(){const m=$('method').value,b=$('reference').value,scope=$('scope').value;const keys=[...Object.keys(D.summary).filter(k=>k.startsWith('budget:')),...cohorts.map(c=>'cohort:'+c)];$('cohorts').innerHTML=keys.map(k=>{const s=D.summary[k][m],r=D.summary[k][b],gain=r.trajectory_mae-s.trajectory_mae,h=hit(s);return `<tr><td>${esc(labelScope(k))}</td><td>${s.runs}</td><td>${fmt(s.trajectory_mae)}</td><td>${fmt(r.trajectory_mae)}</td><td class="${gain>=0?'positive':'negative'}">${gain>0?'+':''}${fmt(gain)}</td><td>${fmt(s.first_point_mae)}</td><td>${fmt(s.from_25pct_mae)}</td><td>${fmt(s.endpoint_mae)}</td><td>${h[0]}</td><td>${h[1]}</td></tr>`}).join('');$('methodRows').innerHTML=D.methods.map(name=>{const s=D.summary[scope][name],h=hit(s);return `<tr class="${name===m?'active':''}"><td><button class="method" data-method="${esc(name)}">${esc(name)}${name===b?' · comparator':''}</button></td><td>${fmt(s.trajectory_mae)}</td><td>${fmt(s.first_point_mae)}</td><td>${fmt(s.from_25pct_mae)}</td><td>${fmt(s.endpoint_mae)}</td><td>${h[0]}</td><td>${h[1]}</td></tr>`}).join('');document.querySelectorAll('[data-method]').forEach(el=>el.onclick=()=>{$('method').value=el.dataset.method;tables();replay()});let c=D.comparisons[m+'_vs_'+b];c=c&&(scope==='all'?c.overall:scope.startsWith('cohort:')?c.by_cohort[scope.slice(7)]:null);$('interval').textContent=c?`Descriptive recipe-bootstrap interval for all-query MAE gain in this table population: [${c.trajectory.descriptive_95_interval.map(fmt).join(', ')}] nats. Ten recipes; exploratory comparisons. No interval is shown for pooled duration groups.`:'Descriptive interval available when the table population is all runs or one cohort, and the comparator is anchor, lookup or time_interp.';}
function selectSeeds(){const previous=$('seed').value,rs=D.rows.filter(r=>r.recipe===$('recipe').value&&r.cohort===$('cohort').value).sort((a,b)=>a.seed-b.seed);options('seed',rs.map(r=>String(r.seed)));if(rs.some(r=>String(r.seed)===previous))$('seed').value=previous;replay()}
function run(){return D.rows.find(r=>r.recipe===$('recipe').value&&r.cohort===$('cohort').value&&String(r.seed)===$('seed').value)}
function plot(id,series,xmin,xmax,prefix=false){const node=$(id),w=Math.max(prefix?220:280,node.getBoundingClientRect().width||820),h=prefix?170:330,p={l:49,r:18,t:20,b:37},values=series.flatMap(s=>s.points.map(p=>p[1])),lo=Math.min(...values),hi=Math.max(...values),pad=Math.max(.02,(hi-lo)*.14),ymin=lo-pad,ymax=hi+pad,x=v=>p.l+(v-xmin)/(xmax-xmin)*(w-p.l-p.r),y=v=>h-p.b-(v-ymin)/(ymax-ymin)*(h-p.t-p.b);node.setAttribute('viewBox',`0 0 ${w} ${h}`);let text='';for(let i=0;i<5;i++){const v=ymin+(ymax-ymin)*i/4;text+=`<line x1="${p.l}" y1="${y(v)}" x2="${w-p.r}" y2="${y(v)}" stroke="#e8edee"/><text x="${p.l-8}" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`}for(let i=0;i<5;i++){const v=xmin+(xmax-xmin)*i/4;text+=`<text x="${x(v)}" y="${h-12}" text-anchor="middle">${Math.round(100*v)}%</text>`}for(const s of series){text+=`<polyline points="${s.points.map(v=>x(v[0])+','+y(v[1])).join(' ')}" fill="none" stroke="${s.color}" stroke-width="${s.color==='#172b35'?2.7:2}" ${s.dash?'stroke-dasharray="6 5"':''}/>`;if(s.dots)for(const v of s.points)text+=`<circle cx="${x(v[0])}" cy="${y(v[1])}" r="3" fill="${s.color}"/>`}node.innerHTML=text;}
function replay(){const r=run();if(!r)return;const m=$('method').value,b=$('reference').value,n=Number($('timeline').value),start=$('window').value==='later'?3:0,fs=D.population.query_fractions,points=(values,count=19)=>values.slice(start,count).map((v,i)=>[fs[start+i],v]);$('meta').textContent=`${r.run_id} · LR ${r.lr.toPrecision(6)} · weight decay ${r.wd} · ${r.steps} updates · ${r.schedule} · prefix ends at update ${r.prefix_steps[3]}`;plot('prefixChart',[{points:r.prefix.map((v,i)=>[r.prefix_steps[i]/r.steps,v]),color:'#6851c7',dots:true}],0,.05,true);$('prefixRows').innerHTML=r.prefix.map((v,i)=>`<tr><td>${r.prefix_steps[i]}</td><td>${fmt(v)}</td></tr>`).join('');plot('chart',[{points:points(r.predictions[b]),color:'#8b9ba4',dash:true},{points:points(r.predictions[m]),color:'#6851c7'},{points:points(r.future,Math.max(start,n)),color:'#172b35',dots:true}],fs[start],1);$('legend').innerHTML=`<span><i class="swatch" style="color:#6851c7"></i>${esc(m)}</span><span><i class="swatch dashed" style="color:#8b9ba4"></i>${esc(b)}</span><span><i class="swatch" style="color:#172b35"></i>Measured (revealed)</span>`;$('revealLabel').textContent=`${n} / 19`;$('reveal').textContent=n===19?'Hide measured future':'Reveal measured future';$('predEnd').textContent=fmt(r.predictions[m][18]);$('trueEnd').textContent=n===19?fmt(r.future[18]):'Hidden';const e=Math.abs(Math.expm1(r.predictions[m][18]-r.future[18]));$('pplError').textContent=n===19?(Number.isFinite(e)?pct(e):'Overflow'):'Hidden';$('queries').innerHTML=fs.map((f,i)=>`<tr><td>${Math.round(f*100)}%</td><td>${r.future_steps[i]}</td><td>${fmt(r.predictions[m][i])}</td><td>${fmt(r.predictions[b][i])}</td><td>${i<n?fmt(r.future[i]):'Hidden'}</td></tr>`).join('');}
function reset(){$('recipe').value=recipes[0];$('cohort').value=cohorts.includes(D.longest+'-cosine')?D.longest+'-cosine':cohorts[0];$('seed').value='';$('timeline').value=0;$('window').value='all';selectSeeds()}
for(const id of ['method','reference'])$(id).onchange=()=>{tables();replay()};for(const id of ['scope','tolerance'])$(id).onchange=tables;for(const id of ['recipe','cohort'])$(id).onchange=selectSeeds;for(const id of ['seed','window'])$(id).onchange=replay;$('timeline').oninput=replay;$('reveal').onclick=()=>{$('timeline').value=Number($('timeline').value)===19?0:19;replay()};$('reset').onclick=reset;$('nextRecipe').onclick=()=>{$('recipe').value=recipes[(recipes.indexOf($('recipe').value)+1)%recipes.length];selectSeeds()};$('otherCohort').onclick=()=>{$('cohort').value=cohorts[(cohorts.indexOf($('cohort').value)+1)%cohorts.length];selectSeeds()};$('otherSeed').onclick=()=>{$('seed').selectedIndex=1-$('seed').selectedIndex;replay()};window.addEventListener('resize',replay);tables();reset();
</script></body></html>'''


def render(root, output):
    output = Path(output)
    check(not output.exists(), "Output already exists; use a fresh HTML path")
    payload = build_payload(root)
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(HTML.replace("__PAYLOAD__", encoded))
    return {"output": str(output), "runs": len(payload["rows"]), "methods": len(payload["methods"]),
            "sha256": sha(output)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(render(args.root, args.output)))
    except (OSError, ValueError, TypeError, KeyError, FloatingPointError) as exc:
        parser.exit(1, f"Explorer rejected: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
