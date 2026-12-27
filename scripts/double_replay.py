"""Create an offline, receipt-bound replay: python -m scripts.double_replay LONG ANALYSIS REPORT.

No model fitting, checkpoints, network requests, or changes to prior artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re

GRID = list(range(0, 3201, 160))
QUERIES = GRID[5:]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def bound(path, expected=None):
    blob = Path(path).read_bytes()
    require(expected is None or digest(blob) == expected, f"Hash mismatch: {Path(path).name}")
    return json.loads(blob), digest(blob)


def vector(value, length):
    require(isinstance(value, list) and len(value) == length and
            all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in value), "Invalid loss vector")
    return value


def load_payload(long, analysis):
    long, analysis = Path(long), Path(analysis)
    summary, summary_sha = bound(analysis/"double.json")
    require(summary.get("status") == summary.get("audit", {}).get("status") == "passed", "Passed double audit required")
    population, provenance = summary["population"], summary["provenance"]
    require(population["horizon"] == 3200 and population["cutoff"] == 640 and population["query_steps"] == QUERIES,
            "Wrong forecast grid")
    plan, plan_sha = bound(long/"plan.json", provenance["long_plan_sha256"])
    live, few = population["live_methods"], population["exploratory_few_methods"]
    require(isinstance(live, list) and isinstance(few, list) and len(set(live+few)) == len(live+few)
            and all(isinstance(m, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", m) for m in live+few)
            and all(m.startswith("few_") for m in few), "Invalid method roles")
    require({"hybrid_primary", "doubled_lr_clock"} <= set(live) and set(plan["methods"]) == set(live), "Wrong live methods")
    require(plan["grid"] == GRID and plan["prefix_steps"] == GRID[:5] and plan["query_steps"] == QUERIES
            and plan["cutoff"] == 640 and plan["parent_lock"] == provenance["parent_lock_sha256"], "Plan binding mismatch")
    targets = plan["targets"]
    ids = [row["run_id"] for row in targets]
    require(len(ids) == len(set(ids)) == population["runs"] == 24 and all(re.fullmatch(r"[A-Za-z0-9_-]+", rid) for rid in ids),
            "Expected 24 unique safe target IDs")
    require(set(ids) == set(provenance["target_sha256"]) == set(provenance["prefix_sha256"]), "Incomplete audit bindings")
    require({p.stem for p in (long/"targets").glob("*.json")} == set(ids), "Target coverage differs")
    raw_predictions = (analysis/"double-predictions.jsonl").read_bytes()
    require(digest(raw_predictions) == provenance["double_predictions_sha256"], "Predictions hash mismatch")
    predictions = {}
    bindings = {row["run_id"]: row for row in targets}
    for line in raw_predictions.splitlines():
        record = json.loads(line)
        rid, method = record["run_id"], record["method"]
        key = rid, method
        require(rid in bindings and method in live+few and key not in predictions, "Unknown or duplicate prediction")
        require(record["cutoff"] == 640 and record["role"] == ("sealed_live" if method in live else "exploratory_few_shot"), "Forecast role differs")
        require(all(record[k] == bindings[rid][k] for k in ("architecture", "schedule", "lr", "seed")), "Prediction metadata differs")
        predictions[key] = vector(record["prediction"], 16)
    require(set(predictions) == {(rid, method) for rid in ids for method in live+few}, "Incomplete forecasts")
    rows = []
    for binding in targets:
        rid = binding["run_id"]
        row, _ = bound(long/"targets"/(rid+".json"), provenance["target_sha256"][rid])
        require(all(row.get(k) == v for k, v in binding.items()) and row["status"] == "completed", "Target binding differs")
        vector(row["loss"], 21)
        receipt, receipt_sha = bound(long/"locks"/(rid+"-640.json"), provenance["prefix_sha256"][rid])
        require(row["plan_sha256"] == plan_sha and row["model_lock"] == plan["parent_lock"] == receipt["model_lock"], "Model binding differs")
        require(receipt["run_id"] == rid and receipt["cutoff"] == 640 and row["seal"]["sha256"] == receipt_sha
                and receipt["checkpoint"] == row["checkpoints"]["640"], "Receipt binding differs")
        visible = {k: row[k][:5] if k == "loss" else row[k] for k in ("architecture", "lr", "schedule", "loss", "state")}
        require(receipt["visible"] == visible, "Visible prefix differs")
        dates = [datetime.fromisoformat(t) for t in (row["started_utc"], receipt["issued_utc"], row["seal"]["resume_utc"], row["completed_utc"])]
        require(all(d.tzinfo is not None for d in dates) and all(a < b for a, b in zip(dates, dates[1:])), "Forecast receipt ordering differs")
        require(set(receipt["forecasts"]) == set(live), "Receipt methods differ")
        require(all(predictions[rid, m] == receipt["forecasts"][m] for m in live), "Sealed prediction differs from receipt")
        rows.append({**binding, "loss": row["loss"], "predictions": {m: predictions[rid, m] for m in live+few}, "issued_utc": receipt["issued_utc"]})
    for architecture in ("gru", "lstm", "tcn"):
        group = [r for r in rows if r["architecture"] == architecture]
        require(len(group) == population["runs_per_architecture"] == 8, "Architecture coverage differs")
        rates = {r["lr"] for r in rows}
        require(len(rates) == 4 and {(r["lr"], r["schedule"]) for r in group} ==
                {(lr, schedule) for lr in rates for schedule in ("flat", "cosine")}, "Rate/schedule grid differs")
        for method in live+few:
            cell = summary["methods_by_scope"][architecture][method]["all"]
            errors = [[abs(a-b) for a, b in zip(r["predictions"][method], r["loss"][5:])] for r in group]
            for key, value in (("trajectory_mae", sum(map(sum, errors))/128), ("endpoint_mae", sum(e[-1] for e in errors)/8)):
                require(math.isclose(value, cell[key], rel_tol=1e-10, abs_tol=1e-12), "Aggregate MAE differs")
    rows.sort(key=lambda r: (("gru", "lstm", "tcn").index(r["architecture"]), r["lr"], r["schedule"], r["seed"]))
    return dict(rows=rows, live=live, few=few, grid=GRID, queries=QUERIES,
                provenance=dict(double_sha256=summary_sha, plan_sha256=plan_sha,
                                predictions_sha256=digest(raw_predictions), renderer_sha256=digest(Path(__file__).read_bytes()),
                                checkpoint_audit="Inherited from passed double.json; tensors not opened by replay renderer"))


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>3,200-step forecast replay</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f5f7fb;color:#182436;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}main{max-width:1280px;margin:auto;padding:34px 24px}h1{font-size:34px;letter-spacing:-1px;margin:0 0 4px}h2{font-size:20px;margin:0 0 12px}.muted{color:#617187}p{margin:6px 0 18px}.card{background:white;border:1px solid #dfe6ef;border-radius:16px;padding:22px;margin-top:18px}.filters{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}label{display:block;color:#617187;font-size:12px;font-weight:650}select,button{font:inherit;border:1px solid #ccd7e5;background:white;border-radius:8px;padding:9px 12px;color:#182436}select{display:block;width:100%;margin-top:6px}button{cursor:pointer}button:hover{background:#edf3ff}.compare{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:18px 0}.a{color:#2463db}.b{color:#c7631e}.switch{font-weight:400;font-size:13px;display:inline-flex;align-items:center;gap:7px}.topline{display:flex;justify-content:space-between;gap:15px;align-items:center}.nav{display:flex;gap:8px}.badge{font-size:12px;background:#ecf3ff;color:#315890;border-radius:20px;padding:5px 10px}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:13px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}.plot{width:100%;display:block;height:auto;min-height:250px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.stat{padding:18px;border-radius:12px;background:#f7f9fc}.stat strong{display:block;font-size:25px;font-variant-numeric:tabular-nums}.stat small{color:#617187}.warning{background:#fff6e8;color:#81521e;border-radius:8px;padding:12px;font-size:13px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px;text-align:left}th,td{padding:11px;border-bottom:1px solid #e6ebf2;white-space:nowrap}th{color:#617187;font-weight:500}td{font-variant-numeric:tabular-nums}footer{font-size:12px;color:#617187;margin-top:22px}details{margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}input{accent-color:#2463db}@media(max-width:650px){main{padding:22px 12px}h1{font-size:28px}.card{padding:16px}.filters{gap:8px}.compare,.cards{grid-template-columns:1fr}.topline{align-items:flex-start}.legend{gap:10px}.plot{min-height:190px}.stat strong{font-size:22px}}
</style><main><span class="badge">3,200 steps · fixed 20% observation</span><h1>See the forecast against the run</h1><p class="muted">24 fresh runs · GRU, LSTM and TCN · 16 future queries. Two methods, the same observed training run.</p>
<section class="card"><div class="filters"><label>Architecture<select id="arch"></select></label><label>Schedule<select id="schedule"></select></label><label>Learning rate<select id="rate"></select></label></div>
<div class="compare"><label class="a">Forecast A<select id="methodA"></select></label><label class="b">Forecast B<select id="methodB"></select></label></div>
<label class="switch"><input type="checkbox" id="few">Include retrospective few-shot methods (extra donor information)</label><p id="retro" class="warning" hidden>At least one selected forecast is retrospective. It uses same-architecture 1,600-step donors and was generated during analysis; it was not sealed before this target's continuation.</p></section>
<section class="card"><div class="topline"><div><h2 id="runTitle"></h2><p id="runMeta" class="muted"></p></div><div class="nav"><button id="previous" aria-label="Previous run">←</button><button id="next" aria-label="Next run">→</button></div></div>
<div class="topline"><div class="legend"><span><i class="dot" style="background:#182436"></i>Observed validation loss</span><span class="a"><i class="dot" style="background:#2463db"></i>Forecast A</span><span class="b"><i class="dot" style="background:#c7631e"></i>Forecast B</span></div><label class="switch"><input type="checkbox" id="focus">Focus future</label></div>
<svg id="plot" class="plot" viewBox="0 0 1160 440" role="img" aria-label="Observed validation loss and two forecasts over training steps"></svg><p class="muted" style="font-size:12px">Shading marks the visible prefix; the dashed line is the step-640 cutoff. Forecasts begin at step 800. Hover over points for values.</p>
<div class="cards" id="stats"></div></section>
<section class="card"><h2 id="groupTitle"></h2><p class="muted">Selected architecture and schedule, all four target learning rates. Descriptive averages; no method is selected by these outcomes.</p><div class="scroll"><table><thead><tr><th>Method</th><th>Trajectory MAE</th><th>Endpoint MAE</th><th>Endpoint PPL ≤5%</th><th>All 16 PPL ≤5%</th></tr></thead><tbody id="group"></tbody></table></div></section>
<footer>Errors are validation NLL in nats/byte. Relative perplexity error = |exp(predicted − observed) − 1|. “All 16” requires every forecast to be within 5%. The cutoff loss is observed, so no forecast error is assigned there. This replay verifies hashes, receipts and aggregate MAEs; checkpoint and source-code auditing is inherited from the passed analysis, not rerun here.<details><summary>Artifact provenance</summary><pre id="provenance"></pre></details></footer></main>
<script id="data" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f=x=>Number.isFinite(x)?x.toFixed(4):'∞',pct=x=>Number.isFinite(x)?(100*x).toFixed(1)+'%':'∞',name=m=>({'hybrid_primary':'Fixed hybrid','doubled_lr_clock':'Doubled LR clock','frozen_20':'Frozen 20%','recipe_1600':'1,600-step donor mean','pca':'PCA'}[m]||m.replaceAll('_',' ')),role=m=>D.live.includes(m)?'sealed':'retrospective';
function opts(id,values){$(id).innerHTML=values.map(v=>`<option value="${esc(v)}">${esc(v)}</option>`).join('')}
opts('arch',['gru','lstm','tcn']);opts('schedule',['flat','cosine']);opts('rate',[...new Set(D.rows.map(r=>r.lr))].sort((a,b)=>a-b));
function methods(){for(const [id,def] of [['methodA','hybrid_primary'],['methodB','doubled_lr_clock']]){const old=$(id).value;$(id).innerHTML='<optgroup label="Sealed before continuation">'+D.live.map(m=>`<option value="${m}">${esc(name(m))}</option>`).join('')+'</optgroup>'+($('few').checked?'<optgroup label="Retrospective · extra same-architecture donors">'+D.few.map(m=>`<option value="${m}">${esc(name(m))} [retrospective]</option>`).join('')+'</optgroup>':'');$(id).value=[...$(id).options].some(o=>o.value===old)?old:def}}
function row(){return D.rows.find(r=>r.architecture===$('arch').value&&r.schedule===$('schedule').value&&r.lr===+$('rate').value)}
function score(r,m){const p=r.predictions[m],y=r.loss.slice(5),e=p.map((v,i)=>Math.abs(v-y[i])),rel=p.map((v,i)=>Math.abs(Math.expm1(v-y[i])));return {mae:e.reduce((a,b)=>a+b,0)/16,end:e[15],ppl:rel[15],hit:rel[15]<=.05,all:rel.every(v=>v<=.05)}}
function draw(r,a,b){const W=Math.max(320,Math.round($('plot').clientWidth));$('plot').setAttribute('viewBox','0 0 '+W+' 440');const focus=$('focus').checked,xmin=focus?640:0,ys=(focus?r.loss.slice(4):r.loss).concat(r.predictions[a],r.predictions[b]);let low=Math.min(...ys),high=Math.max(...ys),pad=Math.max((high-low)*.1,.02);low=Math.max(0,low-pad);high+=pad;const X=s=>50+(s-xmin)/(3200-xmin)*(W-70),Y=v=>380-(v-low)/(high-low)*325;let h=`<rect width="${W}" height="440" fill="white"/>`;if(!focus)h+=`<rect x="50" y="55" width="${X(640)-50}" height="325" fill="#edf2f8"/>`;for(let i=0;i<5;i++){let v=low+(high-low)*i/4;h+=`<line x1="50" y1="${Y(v)}" x2="${W-20}" y2="${Y(v)}" stroke="#e5ebf2"/><text x="40" y="${Y(v)+5}" text-anchor="end" font-size="13" fill="#617187">${v.toFixed(2)}</text>`}for(const s of [0,640,1280,1920,2560,3200])if(s>=xmin)h+=`<text x="${X(s)}" y="408" text-anchor="middle" font-size="13" fill="#617187">${s.toLocaleString()}</text>`;h+=`<line x1="${X(640)}" y1="50" x2="${X(640)}" y2="380" stroke="#8696ac" stroke-dasharray="5 5"/><text x="${X(640)+9}" y="36" font-size="13" fill="#617187">640 · forecast locked</text><text x="50" y="20" font-size="13" fill="#617187">Validation loss · nats/byte</text><text x="${W-20}" y="433" text-anchor="end" font-size="13" fill="#617187">Training step</text>`;
for(const [steps,vals,color,label] of [[D.grid,r.loss,'#182436','Observed'],[D.queries,r.predictions[a],'#2463db',name(a)],[D.queries,r.predictions[b],'#c7631e',name(b)]]){const points=steps.map((s,i)=>[s,vals[i]]).filter(p=>p[0]>=xmin);h+=`<polyline points="${points.map(([s,v])=>X(s)+','+Y(v)).join(' ')}" fill="none" stroke="${color}" stroke-width="3" stroke-linejoin="round"/>`;h+=points.map(([s,v])=>`<circle cx="${X(s)}" cy="${Y(v)}" r="3.5" fill="${color}"><title>${esc(label)} · step ${s}: ${f(v)} nats/byte</title></circle>`).join('')} $('plot').innerHTML=h}
function update(){const r=row(),a=$('methodA').value,b=$('methodB').value;$('runTitle').textContent=r.architecture.toUpperCase()+' · '+r.schedule+' · LR '+r.lr;$('runMeta').textContent=r.run_id+' · seed '+r.seed+' · receipt '+r.issued_utc;$('retro').hidden=![a,b].some(m=>D.few.includes(m));draw(r,a,b);$('stats').innerHTML=`<div class="stat"><small>Observed at cutoff · step 640</small><strong>${f(r.loss[4])}</strong><small>PPL ${f(Math.exp(r.loss[4]))}<br>Observed endpoint: ${f(r.loss[20])} · PPL ${f(Math.exp(r.loss[20]))}</small></div>`+[a,b].map((m,i)=>{let s=score(r,m);return `<div class="stat ${i?'b':'a'}"><small>${esc(name(m))} · ${role(m)}</small><strong>${f(s.mae)} <span style="font-size:13px">trajectory MAE</span></strong><small>Endpoint MAE ${f(s.end)} · relative PPL ${pct(s.ppl)}<br>Within 5% PPL: endpoint ${s.hit?'yes':'no'} · all 16 ${s.all?'yes':'no'}</small></div>`}).join('');const group=D.rows.filter(t=>t.architecture===r.architecture&&t.schedule===r.schedule);$('groupTitle').textContent=r.architecture.toUpperCase()+' · '+r.schedule+' — '+group.length+' runs';$('group').innerHTML=[...new Set([a,b])].map(m=>{let s=group.map(t=>score(t,m));return `<tr><td>${esc(name(m))} <span class="muted">(${role(m)})</span></td><td>${f(s.reduce((v,t)=>v+t.mae,0)/s.length)}</td><td>${f(s.reduce((v,t)=>v+t.end,0)/s.length)}</td><td>${s.filter(t=>t.hit).length}/${s.length}</td><td>${s.filter(t=>t.all).length}/${s.length}</td></tr>`}).join('')}
for(const id of ['arch','schedule','rate','methodA','methodB','focus'])$(id).onchange=update;$('few').onchange=()=>{methods();update()};function move(d){const r=D.rows[(D.rows.indexOf(row())+d+D.rows.length)%D.rows.length];$('arch').value=r.architecture;$('schedule').value=r.schedule;$('rate').value=r.lr;update()}$('previous').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('provenance').textContent=JSON.stringify(D.provenance,null,2);methods();update();window.addEventListener('resize',update);
</script></html>'''


def run(long, analysis, report):
    output = Path(report)/"double-replay.html"
    require(not output.exists(), "double-replay.html already exists")
    payload = load_payload(long, analysis)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    html = HTML.replace("__PAYLOAD__", data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(html)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("long", "analysis", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        print(run(args.long, args.analysis, args.report))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot create replay: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
