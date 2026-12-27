"""Offline replay of a four-panel, two-of-six training-run shortlist study.

    python -m scripts.simulation_replay REPORT

Reads replay-data.json and optionally recalibration.json. Creates replay.html exclusively.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from tdmodel.simulation_metrics import evaluate

DEFAULTS = ("adaptive", "gain_ridge", "qwen_raw", "qwen_assisted")
RESTRICTED = ("qwen_short", "qwen_short_assisted")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(data):
    """Validate the declared coverage, then derive metrics from supplied values."""
    require(isinstance(data, dict) and all(k in data for k in ("panels", "runs", "predictions", "shortlists")), "Missing replay inputs")
    panels, runs, predictions, shortlists = (data[k] for k in ("panels", "runs", "predictions", "shortlists"))
    require(isinstance(panels, dict) and len(panels) == 4 and all(isinstance(v, list) and len(v) == 6 for v in panels.values()),
            "Expected four panels of six runs")
    require(isinstance(runs, dict) and isinstance(predictions, dict) and isinstance(shortlists, dict), "Invalid replay mappings")
    require(set(DEFAULTS) <= set(predictions), "Missing default forecast methods")
    require("screen" in shortlists and set(shortlists["screen"]) == set(panels), "Screen shortlist must cover every panel")
    screen = []
    for panel, ids in panels.items():
        selected = shortlists["screen"][panel]
        require(isinstance(selected, list) and len(selected) == len(set(selected)) == 2 and set(selected) <= set(ids), "Screen requires two distinct panel members")
        screen.extend(selected)
    require(len(set(screen)) == 8, "Screen must select eight distinct runs")
    truth, clean_runs = {}, {}
    for rid, row in runs.items():
        require(isinstance(row, dict), "Invalid run metadata")
        for field in ("architecture", "schedule"):
            require(isinstance(row.get(field), str) and row[field].strip(), f"Missing {field} for {rid}")
        require(type(row.get("steps")) is int and row["steps"] > 0 and row["steps"] % 20 == 0, "Run budget must divide into 20 equal steps")
        require(type(row.get("lr")) in (int, float) and math.isfinite(row["lr"]) and row["lr"] > 0, "Invalid learning rate")
        loss = row.get("loss")
        require(isinstance(loss, list) and len(loss) == 21 and all(type(v) in (int, float) and math.isfinite(v) for v in loss),
                "Each run needs 21 finite loss values")
        truth[rid] = loss[5:]
        clean_runs[rid] = {k: row[k] for k in ("architecture", "schedule", "steps", "lr", "loss")}
    for method, forecasts in predictions.items():
        require(isinstance(forecasts, dict) and set(forecasts) == (set(screen) if method in RESTRICTED else set(runs)),
                f"Wrong forecast coverage for {method}")
        require(all(isinstance(v, list) and len(v) == 16 for v in forecasts.values()), "Replay needs full sixteen-query forecasts")
    metrics = evaluate(panels, truth, predictions, shortlists, k=2)
    return dict(panels=panels, runs=clean_runs, predictions=predictions, shortlists=shortlists,
                defaults=list(DEFAULTS), restricted=list(RESTRICTED), metrics=metrics)


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Training forecast and shortlist replay</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#1d2939;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}main{max-width:1320px;margin:auto;padding:38px 26px}h1{font-size:36px;letter-spacing:-1.2px;line-height:1.15;margin:12px 0}h2{font-size:20px;letter-spacing:-.3px;margin:0}p{margin:8px 0 16px;overflow-wrap:anywhere}.muted{color:#65758b}.eyebrow{color:#3a608e;font-size:12px;text-transform:uppercase;letter-spacing:1.3px;font-weight:650}.card{background:white;border:1px solid #dfe6ef;border-radius:16px;padding:22px;margin-top:20px}.controls{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,2fr);gap:16px}.control{min-width:0;font-size:12px;font-weight:650;color:#65758b}select,button{font:inherit;border:1px solid #ccd6e3;background:white;border-radius:8px;padding:9px 12px;color:#1d2939}select{display:block;width:100%;max-width:100%;min-width:0;margin-top:6px}button{cursor:pointer}button:hover{background:#eef3fa}.pills{display:flex;flex-wrap:wrap;gap:9px;margin-top:18px}.pill{display:inline-flex;align-items:center;gap:7px;border-radius:30px;padding:7px 11px;background:#f5f7fa;font-size:13px;cursor:pointer}.pill input{accent-color:#2e64cf}.pill input:checked+span{font-weight:650}.topline>div{min-width:0}.topline>.control{max-width:45%}.topline{display:flex;justify-content:space-between;gap:20px;align-items:center}.check{font-size:13px;display:flex;align-items:center;gap:6px;color:#65758b}.plot{display:block;width:100%;height:auto}.legend{display:flex;flex-wrap:wrap;gap:16px;margin:14px 0 8px;font-size:13px}.dot{display:inline-block;height:9px;width:9px;border-radius:50%;margin-right:6px}.note{background:#eef4fc;border-radius:9px;padding:10px 13px;font-size:13px;color:#47617f}.warning{background:#fff5e6;color:#845c20}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;text-align:left}th,td{padding:12px 10px;border-bottom:1px solid #e6ebf2;white-space:nowrap}th{color:#65758b;font-weight:500}td{font-variant-numeric:tabular-nums}.choose{border:0;background:none;padding:0;color:#315eaa;text-align:left}.active{background:#f0f5ff}.choices{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:18px 0}.choice{padding:12px;text-align:left;border:1px solid #dfe6ef;border-radius:10px;background:#fafbfd;min-width:0}.choice.selected{border:2px solid #4474c7;background:#f0f5ff;padding:11px}.choice strong,.choice small{display:block;overflow-wrap:anywhere}.choice small{color:#65758b;font-size:11px}.choice strong{font-size:17px;margin:6px 0}.badge{display:inline-block;border-radius:20px;padding:3px 8px;background:#eaf2ff;color:#365d96;font-size:11px}.oracle{color:#19735d}.columns{display:grid;grid-template-columns:1fr 1fr;gap:20px}.columns .card{margin-top:20px}footer{margin-top:20px;color:#65758b;font-size:12px}details{margin-top:12px}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}@media(max-width:800px){main{padding:24px 14px}h1{font-size:29px}.card{padding:16px}.controls{grid-template-columns:1fr 1fr}.controls>label:last-child{grid-column:1/-1}.columns{grid-template-columns:1fr;gap:0}.choices{grid-template-columns:repeat(3,1fr)}.topline{align-items:flex-start}.pill{font-size:12px}}
</style><main><div class="eyebrow">Fixed-prefix forecasting · two-of-six selection</div><h1>Forecast the curve. Retain the winner.</h1><p class="muted">Five observed points through 20% of training. Sixteen future queries issued together, with no updates from the revealed suffix.</p>
<section class="card"><div class="controls"><label class="control">Panel<select id="panel"></select></label><label class="control">View<select id="view"><option value="run">Individual run</option><option value="panel">Equal-weight panel mean</option></select></label><label class="control">Run<select id="run"></select></label></div><div id="methods" class="pills"></div><details><summary class="muted">Other forecast methods</summary><div id="otherMethods" class="pills"></div></details><details id="post" hidden><summary>Follow-ups designed after viewing results</summary><p class="muted">The blend averages adaptive and LR-area forecasts. Both schedule adjustments use the other architecture’s outcomes. These methods require fresh confirmation.</p><div id="postMethods" class="pills"></div></details><p class="muted" style="font-size:12px;margin-bottom:0">Qwen3-14B runs locally on the GPU pod. “Screened only” forecasts exist for the eight runs retained by the screen policy. The speed forecasts and schedule-restricted policies are exploratory.</p></section>
<section class="card"><div class="topline"><div><h2 id="plotTitle"></h2><p id="plotMeta" class="muted"></p></div><label class="check"><input id="focus" type="checkbox">Focus future</label></div><div id="legend" class="legend"></div><p id="support" class="note"></p><svg id="plot" class="plot" role="img" aria-label="Observed loss and fixed forecasts"></svg><p class="muted" style="font-size:12px">The shaded region is observed input. Forecast lines start at 25%. The dashed boundary is the single 20% cutoff. Hover over points to read exact values.</p><div class="scroll"><table><thead><tr><th>Forecast</th><th>Scored runs</th><th>Curve MAE</th><th>Endpoint MAE</th><th>Endpoint PPL ≤5%</th><th>All 16 PPL ≤5%</th></tr></thead><tbody id="viewScores"></tbody></table></div></section>
<section class="card"><div class="topline"><div><h2>Which runs make the shortlist?</h2><p class="muted">The ordered first choice and the best result among both retained runs answer different questions.</p></div><label class="control">Highlight policy<select id="policy"></select></label></div><div id="choices" class="choices"></div><div class="scroll"><table><thead><tr><th>Policy</th><th>Ordered shortlist</th><th>Best-of-two regret</th><th>Winner retained</th><th>First-choice regret</th></tr></thead><tbody id="shortlist"></tbody></table></div><p class="muted" style="font-size:12px">Regret uses actual final loss minus the best actual final loss in the six-run panel. A winner is retained if either selected run matches any exact tied best endpoint. Actual outcomes are used for evaluation only.</p></section>
<section class="card"><h2>Across all four panels</h2><p class="muted">Equal panel weights. Forecast accuracy and shortlist success are shown separately. A low curve error can still miss the winner.</p><div class="columns"><div class="scroll"><table><thead><tr><th>Forecast</th><th>Coverage</th><th>Curve MAE</th><th>Endpoint MAE</th></tr></thead><tbody id="globalForecasts"></tbody></table></div><div class="scroll"><table><thead><tr><th>Policy</th><th>Best-of-two regret</th><th>Winner retained</th><th>First-choice regret</th></tr></thead><tbody id="globalPolicies"></tbody></table></div></div><p class="note warning">Subset forecast scores apply only to their declared screened runs. They do not measure six-run panel accuracy and must not be ranked directly against full-coverage scores.</p></section>
<footer>Descriptive replay of supplied results. Curves are averaged equally by run. Uncertainty, causal effects and compute savings are not inferred. A uniform random shortlist is averaged exactly over all 15 possible pairs in each six-run panel. The viewer checks schema, finite values, coverage and metric arithmetic. It does not independently verify a prospective seal.<details><summary>Source and renderer hashes</summary><pre id="provenance"></pre></details></footer></main>
<script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const selected=new Set(D.defaults),labels={adaptive:'Adaptive',gain_ridge:'Gain ridge',qwen_raw:'Qwen3-14B raw',qwen_assisted:'Qwen3-14B assisted',qwen_short:'Qwen3-14B short · screened only',qwen_short_assisted:'Qwen3-14B short assisted · screened only',screen:'Screen',post_blend_half:'50/50 blend · post hoc',post_adaptive_schedule:'Adjusted adaptive · post hoc',post_schedule_mean:'Schedule mean · post hoc',prefix_power:'Power law',persistence:'Current loss',speed_area:'Speed × LR area · exploratory',speed_only:'Speed only · exploratory',speed_sqrt:'Speed × √LR · exploratory',speed_decay:'Speed + decay · exploratory',current_cosine:'Current cosine · exploratory',current_flat:'Current flat · exploratory'},palette=['#2864d4','#8954c8','#ce6d20','#13887c','#d04c70','#6b7d36','#79738a','#965339'],allMethods=[...D.defaults,...Object.keys(D.predictions).filter(m=>!D.defaults.includes(m))],name=m=>Object.hasOwn(labels,m)?labels[m]:m.replaceAll('_',' '),color=m=>m==='post_blend_half'?'#b22063':palette[allMethods.indexOf(m)%palette.length],f=x=>x===null||x===undefined?'—':x.toFixed(4),pct=x=>(100*x).toFixed(0)+'%',mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
function options(id,vals,label=x=>x){$(id).replaceChildren(...vals.map(v=>{const option=document.createElement('option');option.value=v;option.textContent=label(v);return option}))}
options('panel',Object.keys(D.panels));options('policy',Object.keys(D.shortlists),name);if(D.shortlists.adaptive)$('policy').value='adaptive';
function methodControls(container,methods){$(container).innerHTML=methods.map(m=>`<label class="pill"><input type="checkbox" data-method="${esc(m)}" ${selected.has(m)?'checked':''}><span style="color:${color(m)}">${esc(name(m))}</span></label>`).join('')}
methodControls('methods',D.defaults);methodControls('otherMethods',allMethods.filter(m=>!D.defaults.includes(m)&&!m.startsWith('post_')));const extra=allMethods.filter(m=>m.startsWith('post_'));if(extra.length){$('post').hidden=false;methodControls('postMethods',extra)}document.querySelectorAll('[data-method]').forEach(e=>e.onchange=()=>{e.checked?selected.add(e.dataset.method):selected.delete(e.dataset.method);update()});
function runs(){options('run',D.panels[$('panel').value],rid=>rid+' · '+D.runs[rid].architecture+' · '+D.runs[rid].schedule+' · LR '+D.runs[rid].lr)}
function score(ids,m){if(!ids.length)return null;const deltas=ids.map(r=>D.predictions[m][r].map((v,i)=>v-D.runs[r].loss[i+5])),hits=deltas.map(a=>a.map(v=>Math.abs(Math.expm1(v))<=.05));return{mae:mean(deltas.map(a=>mean(a.map(Math.abs)))),end:mean(deltas.map(a=>Math.abs(a[15]))),endpoint:hits.filter(a=>a[15]).length,all:hits.filter(a=>a.every(Boolean)).length,n:ids.length}}
function draw(ids,methods,individual){const W=Math.max(320,Math.round($('plot').clientWidth)),xmin=$('focus').checked?20:0,actual=Array.from({length:21},(_,i)=>mean(ids.map(r=>D.runs[r].loss[i]))),lines=methods.map(m=>({m,values:Array.from({length:16},(_,i)=>mean(ids.map(r=>D.predictions[m][r][i])))}));let vals=actual.slice(xmin?4:0).concat(...lines.map(l=>l.values)),lo=Math.min(...vals),hi=Math.max(...vals),pad=Math.max((hi-lo)*.1,.01);lo-=pad;hi+=pad;const X=v=>52+(v-xmin)/(100-xmin)*(W-74),Y=v=>352-(v-lo)/(hi-lo)*300;let h=`<rect width="${W}" height="405" fill="white"/>`;if(!xmin)h+=`<rect x="52" y="52" width="${X(20)-52}" height="300" fill="#edf2f8"/>`;for(let i=0;i<5;i++){let v=lo+(hi-lo)*i/4;h+=`<line x1="52" y1="${Y(v)}" x2="${W-22}" y2="${Y(v)}" stroke="#e7edf4"/><text x="43" y="${Y(v)+4}" text-anchor="end" font-size="12" fill="#65758b">${v.toFixed(2)}</text>`}for(const x of [0,20,40,60,80,100])if(x>=xmin)h+=`<text x="${X(x)}" y="377" text-anchor="middle" font-size="12" fill="#65758b">${individual?(D.runs[ids[0]].steps*x/100).toLocaleString():x+'%'}</text>`;h+=`<text x="52" y="18" font-size="12" fill="#65758b">Validation NLL</text><text x="${X(20)+7}" y="37" font-size="12" fill="#65758b">20% · forecast fixed</text><line x1="${X(20)}" y1="45" x2="${X(20)}" y2="352" stroke="#8496ae" stroke-dasharray="5 5"/><text x="${W-22}" y="401" text-anchor="end" font-size="12" fill="#65758b">${individual?'Training step':'Fraction of planned training'}</text>`;for(const l of [{m:null,values:actual},...lines]){const c=l.m?color(l.m):'#1d2939',start=l.m?25:0,points=l.values.map((v,i)=>[start+5*i,v]).filter(p=>p[0]>=xmin);h+=`<polyline points="${points.map(p=>X(p[0])+','+Y(p[1])).join(' ')}" fill="none" stroke="${c}" stroke-width="2.8" stroke-linejoin="round"/>`;h+=points.map(p=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3" fill="${c}"><title>${esc(l.m?name(l.m):'Observed')} · ${p[0]}%: ${f(p[1])}</title></circle>`).join('')}$('plot').setAttribute('viewBox',`0 0 ${W} 405`);$('plot').innerHTML=h}
function update(){const panel=$('panel').value,individual=$('view').value==='run',base=individual?[$('run').value]:D.panels[panel],methods=[...selected],available=methods.filter(m=>base.some(r=>D.predictions[m][r]));const ids=individual?base:base.filter(r=>available.every(m=>D.predictions[m][r]));$('run').disabled=!individual;const shown=available.filter(m=>ids.every(r=>D.predictions[m][r]));const r=D.runs[base[0]];$('plotTitle').textContent=individual?$('run').value:'Panel '+panel+' · equal-weight mean';$('plotMeta').textContent=individual?r.architecture+' · '+r.schedule+' · '+r.steps.toLocaleString()+' steps · LR '+r.lr:'Every displayed curve averages the same '+ids.length+' of '+base.length+' runs';$('support').textContent=individual?'One observed run. '+(methods.length-shown.length)+' selected method(s) have no issued forecast for this run.':'Common forecast support: '+ids.length+'/'+base.length+' runs. Selecting a screened-only method restricts every displayed mean and score to those same screened runs.';$('legend').innerHTML='<span><i class="dot" style="background:#1d2939"></i>Observed</span>'+shown.map(m=>`<span style="color:${color(m)}"><i class="dot" style="background:${color(m)}"></i>${esc(name(m))}</span>`).join('');draw(ids,shown,individual);$('viewScores').innerHTML=methods.map(m=>{let eligible=ids.filter(r=>D.predictions[m][r]),s=score(eligible,m);return `<tr><td>${esc(name(m))}</td><td>${s?s.n:0}/${base.length}</td><td>${f(s?.mae)}</td><td>${f(s?.end)}</td><td>${s?s.endpoint+'/'+s.n:'not issued'}</td><td>${s?s.all+'/'+s.n:'not issued'}</td></tr>`}).join('');shortlist(panel);globalTables()}
function shortlist(panel){const policy=$('policy').value,chosen=D.shortlists[policy][panel],ids=D.panels[panel],best=Math.min(...ids.map(r=>D.runs[r].loss[20]));$('choices').innerHTML=ids.map(r=>{const row=D.runs[r],rank=chosen.indexOf(r),win=row.loss[20]===best;return `<button class="choice ${rank>=0?'selected':''}" data-run="${esc(r)}"><small>${esc(r)} · LR ${row.lr}</small><strong>${f(row.loss[20])}</strong><small>Actual endpoint</small><span class="${win?'oracle':'muted'}" style="font-size:11px">${win?'Panel winner':' '}</span><br><span class="badge">${rank>=0?'Retained #'+(rank+1):'Not retained'}</span></button>`}).join('');document.querySelectorAll('[data-run]').forEach(e=>e.onclick=()=>{$('view').value='run';$('run').value=e.dataset.run;update()});$('shortlist').innerHTML=Object.entries(D.metrics.policies).map(([p,v])=>{const s=v.per_panel[panel];return `<tr class="${p===policy?'active':''}"><td><button class="choose" data-policy="${esc(p)}">${esc(name(p))}</button></td><td>${s.selected_run_ids.map(esc).join(' → ')}</td><td>${f(s.best_regret)}</td><td>${s.winner_recall?'yes':'no'}</td><td>${f(s.top1_regret)}</td></tr>`}).join('')+(()=>{const s=D.metrics.random_baseline.per_panel[panel];return `<tr><td>Uniform random · exact</td><td>All 15 pairs averaged</td><td>${f(s.best_regret)}</td><td>${pct(s.winner_recall)} expectation</td><td>${f(s.top1_regret)}</td></tr>`})();document.querySelectorAll('[data-policy]').forEach(e=>e.onclick=()=>{$('policy').value=e.dataset.policy;shortlist(panel)})}
function globalTables(){$('globalForecasts').innerHTML=[...selected].map(m=>{const x=D.metrics.methods[m],s=x.aggregate.macro_observed_panels,c=x.coverage;return `<tr><td>${esc(name(m))}</td><td>${c.forecast_runs}/${c.total_runs} ${c.status==='subset'?'· subset':''}</td><td>${f(s.suffix_mae)}</td><td>${f(s.endpoint_mae)}</td></tr>`}).join('');$('globalPolicies').innerHTML=Object.entries(D.metrics.policies).map(([p,x])=>`<tr><td>${esc(name(p))}</td><td>${f(x.macro.best_regret)}</td><td>${pct(x.macro.winner_recall)}</td><td>${f(x.macro.top1_regret)}</td></tr>`).join('')+(()=>{let s=D.metrics.random_baseline.macro;return `<tr><td>Uniform random · exact</td><td>${f(s.best_regret)}</td><td>${pct(s.winner_recall)}</td><td>${f(s.top1_regret)}</td></tr>`})()}
$('panel').onchange=()=>{runs();update()};for(const id of ['view','run','focus'])$(id).onchange=update;$('policy').onchange=()=>shortlist($('panel').value);window.addEventListener('resize',update);$('provenance').textContent=JSON.stringify(D.provenance,null,2);runs();update();
</script></html>'''


def run(report, *, followups=False):
    report = Path(report)
    output = report/"replay.html"
    require(not output.exists(), "replay.html already exists; preserve it before regenerating")
    raw = (report/"replay-data.json").read_bytes()
    payload = json.loads(raw)
    followup_hash = None
    if followups:
        extra = (report/"recalibration.json").read_bytes()
        followup_hash = hashlib.sha256(extra).hexdigest()
        post = json.loads(extra)
        require(post["input_sha256"] == hashlib.sha256(raw).hexdigest(),"Different replay inputs")
        result = post["results"]["other_architecture"]
        for method in ("blend_half","adaptive_schedule","schedule_mean"):
            label = "post_"+method
            require(label not in payload["predictions"] and label not in payload["shortlists"],"Duplicate method")
            payload["predictions"][label] = result["predictions"][method]
            payload["shortlists"][label] = result["shortlists"][method]
    data = prepare(payload)
    data["provenance"] = dict(replay_data_sha256=hashlib.sha256(raw).hexdigest(),
                               followup_sha256=followup_hash,
                               renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               metric_helper_sha256=hashlib.sha256(Path(__file__).resolve().parents[1].joinpath("tdmodel/simulation_metrics.py").read_bytes()).hexdigest(),
                               prospective_seal_independently_verified=False)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(HTML.replace("__DATA__", encoded))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--followups",action="store_true",help="Show clearly marked post-hoc diagnostics")
    args = parser.parse_args(argv)
    try:
        print(run(args.report,followups=args.followups))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        parser.exit(1, f"Cannot create simulation replay: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
