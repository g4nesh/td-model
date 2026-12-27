"""Self-contained offline explorer of supplied, complete gap-study results.

render(data) returns HTML without reading files, making network requests, or
verifying experimental seals. CLI: python -m scripts.gap_dashboard INPUT OUTPUT.
The original 32-group grid and separate 16-group high-reuse grid are validated
independently. All metrics are descriptive. Dense audits retain the run deployed
using fixed-window validation, including when two runs are finished.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from itertools import product
import json
import math
from pathlib import Path


FIELDS = {"panels", "rows", "rankings", "train", "validation", "dense", "forecasts", "raw", "usage"}
CELL = ("architecture", "dataset", "width", "steps")
REUSE_CELL = ("architecture", "dataset", "train_bytes")
REUSE_RATES = {.00167, .00260, .00410, .00640}


def check(value, message):
    if not value:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def prepare(data):
    """Validate either the complete primary grid or separate high-reuse grid."""
    check(isinstance(data, dict) and set(data) == FIELDS, "Expected the nine dashboard fields")
    d = copy.deepcopy(data)
    check(all(isinstance(d[k], dict) and d[k] for k in FIELDS), "Every field must be a nonempty mapping")
    panels = d["panels"]
    check(len(panels) in (16, 32), "Expected 32 primary or 16 high-reuse seed groups")
    reuse = len(panels) == 16
    fields = REUSE_CELL if reuse else CELL
    expected_cells, expected_runs = (8, 64) if reuse else (16, 128)
    members = []
    groups = defaultdict(list)
    recipe_menu = None
    for panel, ids in panels.items():
        check(isinstance(panel, str) and panel and isinstance(ids, list) and len(ids) == 4
              and all(isinstance(i, str) and i for i in ids) and len(set(ids)) == 4, "Each group needs four distinct run IDs")
        members.extend(ids)
        check(all(i in d["rows"] for i in ids), "Missing row metadata")
        rows = [d["rows"][i] for i in ids]
        for rid, row in zip(ids, rows):
            check(isinstance(row, dict) and row.get("run_id") == rid, "Row identity mismatch")
            check(all(isinstance(row.get(k), str) and row[k] for k in ("architecture", "dataset", "schedule")), "Invalid row labels")
            check(all(type(row.get(k)) is int and row[k] > 0 for k in ("width", "steps", "parameters", "train_bytes")), "Invalid row dimensions")
            check(type(row.get("seed")) is int and row["seed"] >= 0 and number(row.get("lr")) and row["lr"] > 0, "Invalid seed or learning rate")
        key = tuple(rows[0][k] for k in fields)
        check(all(tuple(r[k] for k in fields) == key and r["seed"] == rows[0]["seed"] for r in rows), "Group mixes cells or seeds")
        menu = {(r["lr"], r["schedule"]) for r in rows}
        if reuse:
            check(all(r["steps"] == 3200 and r["width"] == 128 and r["train_bytes"] in (65536, 524288)
                      for r in rows) and menu == set(product(REUSE_RATES, ("cosine",))), "Invalid high-reuse recipe or dimensions")
        else:
            rates = {r["lr"] for r in rows}
            check(len(rates) == 2 and menu == set(product(rates, ("flat", "cosine"))), "Primary menu must cross two rates and two schedules")
        if recipe_menu is None:
            recipe_menu = menu
        check(menu == recipe_menu, "Recipe menus differ across groups")
        groups[key].append(panel)
    ids = set(members)
    check(len(ids) == len(members) == expected_runs, "Expected complete disjoint runs")
    for field in ("rows", "train", "validation", "dense", "raw"):
        check(set(d[field]) == ids, field+" coverage mismatch")
    cells = []
    check(len(groups) == expected_cells and all(len(p) == 2 for p in groups.values()), "Expected complete cells with two seeds each")
    levels = [{key[i] for key in groups} for i in range(len(fields))]
    check(all(len(v) == 2 for v in levels) and set(groups) == set(product(*levels)), "Expected the full two-level factorial grid")
    for key, pair in sorted(groups.items()):
        pair.sort(key=lambda p: d["rows"][panels[p][0]]["seed"])
        first, second = (d["rows"][panels[p][0]] for p in pair)
        check(first["seed"] != second["seed"], "Cell needs distinct seeds")
        recipes = [{(d["rows"][i]["lr"], d["rows"][i]["schedule"]) for i in panels[p]} for p in pair]
        check(recipes[0] == recipes[1], "Matched seeds need the same recipe menu")
        cells.append(dict(zip(fields, key), panels=pair, **({"width": 128, "steps": 3200} if reuse else {})))
    for rid in ids:
        for field in ("train", "validation"):
            values = d[field][rid]
            check(isinstance(values, list) and len(values) == 21 and all(number(v) and v >= 0 for v in values), "Expected 21 finite nonnegative losses")
        check(number(d["dense"][rid]) and d["dense"][rid] >= 0, "Invalid dense endpoint")
        check(number(d["raw"][rid]) and 0 <= d["raw"][rid] <= 1, "Invalid raw Qwen probability")
    check({"primary", "llm"} <= set(d["rankings"]), "Missing primary/raw Qwen comparison")
    for name, ranking in d["rankings"].items():
        check(isinstance(name, str) and name and isinstance(ranking, dict) and set(ranking) == set(panels), "Ranking coverage mismatch")
        for p, order in ranking.items():
            check(isinstance(order, list) and all(isinstance(i, str) for i in order)
                  and len(order) == len(set(order)) == 4 and set(order) == set(panels[p]), "Ranking must order all four candidates")
    for name, predictions in d["forecasts"].items():
        check(isinstance(name, str) and name and isinstance(predictions, dict) and set(predictions) == ids, "Forecast coverage mismatch")
        for value in predictions.values():
            check(isinstance(value, dict) and set(value) == {"validation", "train", "gap"}, "Malformed endpoint forecast")
            check(number(value["validation"]) and value["validation"] >= 0, "Invalid validation forecast")
            check(value["train"] is None or number(value["train"]) and value["train"] >= 0, "Invalid train forecast")
            check(value["gap"] is None or number(value["gap"]), "Invalid gap forecast")
            check((value["train"] is None) == (value["gap"] is None), "Train/gap forecast availability differs")
            if value["gap"] is not None:
                check(math.isclose(value["validation"]-value["train"], value["gap"], rel_tol=1e-9, abs_tol=1e-9), "Forecast gap must equal validation minus train")
    check(set(d["usage"]) == set(panels), "Usage coverage mismatch")
    for panel, arms in d["usage"].items():
        check(isinstance(arms, dict) and "raw" in arms, "Raw Qwen usage is required")
        check(abs(math.fsum(d["raw"][rid] for rid in panels[panel])-1) <= 1e-5, "Raw probabilities must sum to one within group")
        for arm, u in arms.items():
            check(isinstance(arm, str) and isinstance(u, dict) and set(u) == {"gpu_s", "input_tokens", "output_tokens"}, "Malformed usage")
            check(number(u["gpu_s"]) and u["gpu_s"] >= 0 and all(type(u[k]) is int and u[k] >= 0 for k in ("input_tokens", "output_tokens")), "Invalid usage counters")
    d["cells"] = cells
    d["study"] = dict(secondary=reuse, kind="high_reuse" if reuse else "primary", runs=expected_runs,
                      panels=len(panels), cells=expected_cells, cell_fields=list(fields))
    return d


def comparison(data, a="primary", b="llm", k=1, metric="validation"):
    """Independent arithmetic reference for the browser's descriptive comparison."""
    check(a in data["rankings"] and b in data["rankings"] and type(k) is int and k in (1, 2)
          and metric in ("validation", "dense"), "Invalid comparison")
    def selected(method, panel):
        finalists = data["rankings"][method][panel][:k]
        # Stable min preserves the locked ranking order on exact loss ties.
        return min(finalists, key=lambda rid: data["validation"][rid][-1])
    rows = []
    for cell in data["cells"]:
        deltas, changed = [], []
        for panel in cell["panels"]:
            x, y = selected(a, panel), selected(b, panel)
            value = lambda rid: data["dense"][rid] if metric == "dense" else data["validation"][rid][-1]
            deltas.append(value(x)-value(y)); changed.append(x != y)
        rows.append(dict(cell=cell, deltas=deltas, mean=math.fsum(deltas)/2, changed=changed))
    return dict(cells=rows, mean=math.fsum(r["mean"]/len(rows) for r in rows),
                cell_wins=sum(r["mean"] < 0 for r in rows), cell_ties=sum(r["mean"] == 0 for r in rows),
                choices_differ=sum(sum(r["changed"]) for r in rows))


CORE_JS = r'''
const mean=a=>a.reduce((s,v)=>s+v/a.length,0), end=(rid,metric)=>metric==='dense'?D.dense[rid]:D.validation[rid][20];
function deployed(method,panel,k){return D.rankings[method][panel].slice(0,k).reduce((best,rid)=>D.validation[rid][20]<D.validation[best][20]?rid:best)}
function paired(a,b,k,metric){const cells=D.cells.map(cell=>{const changed=[],deltas=cell.panels.map(p=>{const x=deployed(a,p,k),y=deployed(b,p,k);changed.push(x!==y);return end(x,metric)-end(y,metric)});return{cell,deltas,mean:mean(deltas),changed}});return{cells,mean:mean(cells.map(c=>c.mean)),cell_wins:cells.filter(c=>c.mean<0).length,cell_ties:cells.filter(c=>c.mean===0).length,choices_differ:cells.reduce((s,c)=>s+c.changed.filter(Boolean).length,0)}}
'''


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; font-src 'none'"><title>Gap study · experiment explorer</title>
<style>
:root{--ink:#152f36;--muted:#597077;--line:#dce5e5;--blue:#177d91;--orange:#c87535;--purple:#7962a5;--paper:#f2f6f5}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1280px;margin:auto;padding:32px 24px 44px}h1{font-size:clamp(26px,4vw,39px);letter-spacing:-1.3px;line-height:1.15;margin:8px 0 12px}h2{font-size:19px;line-height:1.25;margin:0 0 8px}h3{font-size:14px;margin:0 0 6px}p{margin:6px 0 12px}.muted,small{color:var(--muted)}.eyebrow{font-size:11px;letter-spacing:1.7px;text-transform:uppercase;font-weight:700;color:var(--blue)}.top{display:flex;align-items:flex-start;justify-content:space-between;gap:20px}.tag{background:#e0efea;color:#286b58;border-radius:20px;padding:6px 11px;font-size:11px;font-weight:650;white-space:nowrap}.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:22px;margin-top:20px;min-width:0}.lead{border-top:3px solid var(--blue)}.controls{display:grid;grid-template-columns:2fr 2fr 1fr 1.5fr;gap:12px;margin:20px 0}label{display:block;color:var(--muted);font-size:11px;font-weight:650;min-width:0}select{display:block;width:100%;min-width:0;margin-top:5px;font:13px system-ui;color:var(--ink);border:1px solid #bdcdcf;border-radius:8px;background:white;padding:10px 28px 10px 10px;text-overflow:ellipsis}button{font:inherit;cursor:pointer}select:focus-visible,button:focus-visible{outline:3px solid #7ec7d3;outline-offset:2px}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.stat{padding:15px;border:1px solid var(--line);border-radius:11px}.stat strong{display:block;font-size:28px;font-weight:600;letter-spacing:-.7px;line-height:1.3;font-variant-numeric:tabular-nums}.stat span{font-size:11px;color:var(--muted)}.sectionhead{display:flex;align-items:start;justify-content:space-between;gap:12px}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin:12px 0}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}.note{background:#f2f7f7;color:#4f686f;padding:11px 13px;border-radius:9px;font-size:12px}.secondary{background:#fbf2e8;color:#865a30}.plot{width:100%;display:block;overflow:visible}.twocol{display:grid;grid-template-columns:1.25fr 1fr;gap:20px}.twocol>.card{margin-top:20px}.runcontrols{display:grid;grid-template-columns:2fr 2fr 1fr;gap:12px;margin:15px 0}.candidates{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-bottom:18px}.candidate{display:block;min-width:0;border:1px solid var(--line);border-radius:10px;background:white;padding:10px;text-align:left;color:var(--ink)}.candidate.active{background:#edf7f8;border:2px solid var(--blue);padding:9px}.candidate strong,.candidate span{display:block;overflow-wrap:anywhere}.candidate strong{font-size:13px}.candidate span{font-size:10px;color:var(--muted);margin-top:4px}.candidate .marks{color:var(--blue);min-height:15px}.numbers{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;font-size:11px}.numbers>div{border-top:1px solid var(--line);padding-top:9px}.numbers strong{display:block;font-size:17px;font-variant-numeric:tabular-nums}.bookgrid{display:flex;gap:10px;flex-wrap:wrap;margin:9px 0}.bookgrid span{font-size:11px;padding:5px 10px;border:1px solid var(--line);border-radius:6px}details{font-size:12px;margin-top:14px}summary{cursor:pointer;font-weight:600}.usage{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:14px}.usage strong{display:block;font-size:20px}.foot{font-size:11px;color:var(--muted);margin-top:20px;max-width:1000px}.bookgrid,.note,.foot,.sectionhead p{overflow-wrap:anywhere}.empty{fill:var(--muted);font-size:12px}.divider{height:1px;background:var(--line);margin:16px 0}.mini{font-size:11px;font-variant-numeric:tabular-nums}.nojs{padding:15px;background:#fff1dc}.hint{font-size:11px;color:var(--muted)}
@media(max-width:850px){.twocol{grid-template-columns:1fr}.controls{grid-template-columns:1fr 1fr}.runcontrols{grid-template-columns:1fr 1fr}.runcontrols label:last-child{grid-column:1/-1}.top{display:block}.top>.tag{display:inline-block;margin-bottom:8px}.stats{grid-template-columns:1fr 1fr}}
@media(max-width:480px){.controls,.runcontrols{grid-template-columns:1fr}main{padding:20px 12px 30px}.card{padding:16px 12px;border-radius:12px}.candidates{grid-template-columns:1fr 1fr}.stat{padding:12px}.stat strong{font-size:24px}.sectionhead{display:block}.tag{white-space:normal}.numbers{gap:6px}.numbers strong{font-size:15px}.usage{grid-template-columns:1fr}.controls{gap:9px}h2{font-size:18px}}
</style></head><body><main><noscript><p class="nojs">Enable JavaScript to explore this local report. No network connection is used.</p></noscript>
<header class="top"><div><div class="eyebrow">__STUDY_EYEBROW__</div><h1>Does the generalization gap help Qwen pick a better run?</h1><p class="muted">__RUN_COUNT__ runs · __PANEL_COUNT__ seed groups · __CELL_COUNT__ matched cells. All candidates were completed for audit.</p></div><span class="tag">20% observed · 80% forecast</span></header>
<section class="card lead" aria-labelledby="pairedTitle"><div class="sectionhead"><div><h2 id="pairedTitle">Paired policy comparison</h2><p class="muted">Final selected validation loss, policy A minus policy B. Negative favors A.</p></div><span class="tag" id="comparisonKind">__DEFAULT_KIND__</span></div>
<div class="controls"><label>Policy A<select id="policyA"></select></label><label>Policy B<select id="policyB"></select></label><label>Finish per group<select id="finishers"><option value="1">__ONE_LABEL__</option><option value="2">2 · secondary</option></select></label><label>Validation measurement<select id="metric"><option value="validation">__FIXED_LABEL__</option><option value="dense">Dense audit · secondary</option></select></label></div>
<div class="stats" aria-live="polite"><div class="stat"><strong id="meanDelta">—</strong><span>Mean paired difference · nats/byte</span></div><div class="stat"><strong id="cellWins">—</strong><span>Cells favoring A · ties shown below</span></div><div class="stat"><strong id="different">—</strong><span>Groups deploying different runs</span></div><div class="stat"><strong id="equivalents">1.6×</strong><span>Full-run update equivalents / policy / group</span></div></div>
<div class="legend"><span><i class="dot" style="background:var(--blue)"></i>Negative favors A</span><span><i class="dot" style="background:var(--orange)"></i>Positive favors B</span><span>● Two seed differences &nbsp; ━ Cell mean</span></div>
<svg id="pairedPlot" class="plot" role="img" aria-label="Paired differences for __CELL_COUNT__ cells and both seeds"></svg><div class="bookgrid" id="bookDirections"></div>
<p class="note" id="comparisonNote"></p><details><summary>How to read the comparison</summary><p>__CELL_DESCRIPTION__ We average the two seed differences in each cell and give all __CELL_COUNT__ cell means equal weight. Zeros and matching choices remain in the display. The cells share books and recipe menus. See the written report for intervals and interpretation.</p><p>For two finishers, deployment uses the better fixed-window validation endpoint among the two frozen finalists. Exact loss ties preserve their frozen ranking order. Dense validation scores that same deployed run. Dense labels never rerank the finalists.</p></details></section>
<section class="card" aria-labelledby="runTitle"><h2 id="runTitle">Inspect a candidate</h2><p class="muted">Observed trajectories and the endpoint forecast issued at the 20% cutoff.</p><div class="runcontrols"><label>Seed group<select id="panel"></select></label><label>Numerical endpoint forecaster<select id="forecast"></select></label><label>Trajectory view<select id="curveMode"><option value="loss">Train + validation NLL</option><option value="gap">Validation − train gap</option></select></label></div><div id="candidates" class="candidates"></div><p class="mini muted" id="runMeta"></p><svg id="trajectory" class="plot" role="img" aria-label="Observed training and validation trajectories with forecast endpoint"></svg><div class="legend"><span><i class="dot" style="background:var(--blue)"></i>Validation / gap</span><span><i class="dot" style="background:var(--orange)"></i>Training</span><span>◇ Issued endpoint forecast · no forecast trajectory implied</span></div><div class="numbers" id="endpointNumbers"></div></section>
<div class="twocol"><section class="card"><h2>Gap forecast versus observed gap</h2><p class="muted">All __RUN_COUNT__ endpoints for the selected numerical forecaster. Click a dot to inspect its run.</p><svg id="gapScatter" class="plot" role="img" aria-label="Forecast gap versus observed validation minus training gap"></svg><div id="gapSummary" class="note"></div><p class="hint">The diagonal is exact prediction. The gap uses the same fixed-window train and validation evaluators. The test split remains reserved.</p></section>
<section class="card"><h2>Same Qwen calls, different ranking</h2><p>The locked comparison reuses <strong>the same raw Qwen3-14B option probabilities</strong>. The 50/50 hybrid combines standardized probability with standardized negative gap-ensemble validation NLL.</p><p class="note">50/50 describes the ranking weight given to each score. The hybrid ranks candidates after observing 20% of training. Only the underlying numerical model gives a loss forecast.</p><div class="usage" id="sharedUsage"></div><div class="divider"></div><h3>What the controls add</h3><p class="muted">__CONTROL_DESCRIPTION__</p><details><summary>Recorded Qwen usage by prompt arm</summary><div id="usageArms"></div></details><p class="hint">Each policy pays for the shared queries once. See the report for CPU timing. All four candidates actually finished so we could measure the savings each policy would have offered.</p></section></div>
<footer class="foot">Offline descriptive explorer of supplied complete results. No external requests, test outcomes, fitting, policy changes or retrospective forecast interpolation. The viewer checks coverage, paired cells and metric arithmetic. The viewer does not independently authenticate the decisions or checkpoints. See the audit for those checks.</footer>
</main><script id="study-data" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('study-data').textContent);
__CORE__
const $=id=>document.getElementById(id),esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),f=(x,n=4)=>x===null?'not issued':Number(x).toFixed(n),signed=x=>(x>0?'+':'')+f(x),pct=x=>(100*x).toFixed(1)+'%',blue='#177d91',orange='#c87535',purple='#7962a5';
const labels={primary:D.study.secondary?'50/50 hybrid · secondary challenge':'50/50 hybrid · locked primary',llm:'Raw Qwen · shared calls',gap_ensemble:'Gap ensemble · numerical',gap_masked:'Validation-only masked control',fusion50_gap_masked:'50/50 hybrid · gap masked',previous_blend:'Previous validation-only blend',llm_design:'Qwen recipe-only · extra prompt',llm_advice:'Qwen with advice · extra prompt',llm_endpoint:'Qwen endpoint estimate · extra prompt',current_cosine:'Cosine + latest validation heuristic'};
const label=m=>Object.hasOwn(labels,m)?labels[m]:m.replaceAll('_',' '),book=x=>x==='war'?'War and Peace':x==='lesmis'?'Les Misérables':x,arch=x=>x==='causal_mixer'?'Mixer':x==='ema_ssm'?'EMA SSM':x;
let activeRun=null;
function options(id,items,format){$(id).replaceChildren(...items.map(v=>{const o=document.createElement('option');o.value=v;o.textContent=format(v);return o}))}
const methods=Object.keys(D.rankings),preferred=['primary','llm','gap_ensemble','fusion50_gap_masked','gap_masked'];methods.sort((a,b)=>(preferred.indexOf(a)<0?999:preferred.indexOf(a))-(preferred.indexOf(b)<0?999:preferred.indexOf(b))||a.localeCompare(b));
options('policyA',methods,label);options('policyB',methods,label);$('policyA').value='primary';$('policyB').value='llm';
options('forecast',Object.keys(D.forecasts),label);if(Object.hasOwn(D.forecasts,'gap_ensemble'))$('forecast').value='gap_ensemble';
const panelList=D.cells.flatMap(c=>c.panels);options('panel',panelList,p=>{const r=D.rows[D.panels[p][0]];return `${p} · ${arch(r.architecture)} ${r.width} · ${book(r.dataset)} · ${r.steps.toLocaleString()} steps · ${r.train_bytes.toLocaleString()} training bytes · seed ${r.seed}`});
function svg(id,w,h,content){$(id).setAttribute('viewBox',`0 0 ${w} ${h}`);$(id).style.height=h+'px';$(id).innerHTML=content}
function text(x,y,value,extra=''){return `<text x="${x}" y="${y}" font-size="11" fill="#597077" ${extra}>${esc(value)}</text>`}
function pairedView(){const a=$('policyA').value,b=$('policyB').value,k=Number($('finishers').value),metric=$('metric').value,s=paired(a,b,k,metric),locked=!D.study.secondary&&a==='primary'&&b==='llm'&&k===1&&metric==='validation';$('meanDelta').textContent=signed(s.mean);$('meanDelta').style.color=s.mean<0?blue:s.mean>0?orange:'';$('cellWins').textContent=s.cell_wins+'/'+D.study.cells;$('different').textContent=s.choices_differ+'/'+D.study.panels;$('equivalents').textContent=(.8+.8*k).toFixed(1)+'×';$('comparisonKind').textContent=locked?'Locked primary comparison':D.study.secondary?'Secondary high-reuse challenge':'Secondary exploration';$('comparisonKind').className='tag'+(locked?'':' secondary');
const w=Math.max(300,$('pairedPlot').clientWidth),left=w<600?126:210,right=38,top=34,dy=D.study.secondary?48:36,h=top+dy*s.cells.length+40,extent=Math.max(.002,...s.cells.flatMap(c=>c.deltas.map(Math.abs)))*1.12,mid=left+(w-left-right)/2,scale=(w-left-right)/(2*extent),X=x=>mid+x*scale;let out='';for(const t of [-extent,0,extent]){out+=`<line x1="${X(t)}" y1="${top-15}" x2="${X(t)}" y2="${h-31}" stroke="${t===0?'#a2b9be':'#e5ecec'}" ${t===0?'':'stroke-dasharray="3 4"'}/>`+text(X(t),h-13,signed(t),'text-anchor="middle"')}s.cells.forEach((c,i)=>{const y=top+i*dy+10,color=c.mean<0?blue:c.mean>0?orange:'#829296',cell=c.cell;const shortBook=cell.dataset==='lesmis'?'Les Mis.':cell.dataset==='war'?'War & Peace':cell.dataset;if(D.study.secondary){out+=text(0,y-7,`${arch(cell.architecture)} ${cell.width}`)+text(0,y+6,shortBook)+text(0,y+19,cell.train_bytes/1024+' KiB train')}else{out+=text(0,y-3,`${arch(cell.architecture)} ${cell.width}`)+text(0,y+10,`${shortBook} · ${cell.steps/1000}k steps`)};out+=`<line x1="${mid}" y1="${y}" x2="${X(c.mean)}" y2="${y}" stroke="${color}" stroke-width="5" stroke-linecap="round"/>`;c.deltas.forEach((d,j)=>{const p=cell.panels[j],r=D.rows[D.panels[p][0]];out+=`<circle data-panel="${esc(p)}" tabindex="0" role="button" aria-label="Inspect ${esc(p)}" cx="${X(d)}" cy="${y+(j?5:-5)}" r="4" fill="white" stroke="${d<0?blue:d>0?orange:'#829296'}" stroke-width="1.6"><title>${esc(p)} · seed ${r.seed} · A − B ${signed(d)} nats/byte</title></circle>`})});svg('pairedPlot',w,h,out);$('pairedPlot').querySelectorAll('[data-panel]').forEach(el=>{const activate=()=>{$('panel').value=el.dataset.panel;activeRun=null;runView();scatter()};el.onclick=activate;el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate()}}});
const books=[...new Set(s.cells.map(c=>c.cell.dataset))];$('bookDirections').innerHTML=books.map(name=>`<span>${esc(book(name))}: <strong>${signed(mean(s.cells.filter(c=>c.cell.dataset===name).map(c=>c.mean)))}</strong></span>`).join('')+`<span>${s.cell_ties} cell mean ties · all groups included</span>`;$('comparisonNote').textContent=D.study.secondary?'The secondary challenge uses four cosine learning rates at width 128 for 3,200 updates. Cells vary architecture, book and training-data size. This does not replace or extend the original primary test. '+(metric==='dense'?'Dense audit scores the run deployed by fixed-window validation.':'The default 50/50-versus-raw comparison shares Qwen calls. All displayed policies use the same replay update budget.'):locked?'The locked 50/50 hybrid and raw Qwen share the same calls and equal update budgets. Each policy observes four 20% prefixes and finishes one candidate.':'Secondary view. The original primary remains the 50/50 hybrid versus raw Qwen, one finisher, fixed-window validation. '+(metric==='dense'?'Dense audit scores the candidate deployed using fixed-window validation.':'Two finishers, alternative methods and reversed contrasts are diagnostic.');}
function runView(){const panel=$('panel').value,ids=D.panels[panel],a=$('policyA').value,b=$('policyB').value,k=Number($('finishers').value),forecast=$('forecast').value;if(!ids.includes(activeRun))activeRun=ids[0];const selectedA=D.rankings[a][panel].slice(0,k),selectedB=D.rankings[b][panel].slice(0,k);$('candidates').innerHTML=ids.map(rid=>{const r=D.rows[rid],marks=[selectedA.includes(rid)?'A finalist':'',selectedB.includes(rid)?'B finalist':''].filter(Boolean).join(' · ');return `<button class="candidate ${rid===activeRun?'active':''}" data-run="${esc(rid)}" aria-pressed="${rid===activeRun}"><strong>${esc(rid)} · ${esc(r.schedule)}</strong><span>LR ${r.lr} · raw Qwen ${pct(D.raw[rid])}</span><span class="marks">${esc(marks||'Audit candidate')}</span></button>`}).join('');$('candidates').querySelectorAll('button').forEach(el=>el.onclick=()=>{activeRun=el.dataset.run;runView();scatter()});const r=D.rows[activeRun],pred=D.forecasts[forecast][activeRun];$('runMeta').textContent=`${book(r.dataset)} · ${arch(r.architecture)} width ${r.width} · ${(r.parameters/1e6).toFixed(3)}M parameters · ${r.steps.toLocaleString()} updates · ${r.train_bytes.toLocaleString()} training bytes · seed ${r.seed}`;
const gap=$('curveMode').value==='gap',v=D.validation[activeRun],t=D.train[activeRun],actualGap=v.map((x,i)=>x-t[i]),lines=gap?[{values:actualGap,color:blue}]:[{values:v,color:blue},{values:t,color:orange}],marks=gap?[{value:pred.gap,color:purple}]:[{value:pred.validation,color:blue},{value:pred.train,color:orange}],vals=lines.flatMap(l=>l.values).concat(marks.filter(m=>m.value!==null).map(m=>m.value));let lo=Math.min(...vals),hi=Math.max(...vals),pad=Math.max((hi-lo)*.12,.015);lo-=pad;hi+=pad;const w=Math.max(300,$('trajectory').clientWidth),h=305,left=52,right=24,top=28,bottom=42,X=x=>left+x/100*(w-left-right),Y=y=>h-bottom-(y-lo)/(hi-lo)*(h-bottom-top);let out=`<rect x="${left}" y="${top}" width="${X(20)-left}" height="${h-bottom-top}" fill="#eaf4f2"/>`;for(let i=0;i<5;i++){const value=lo+(hi-lo)*i/4;out+=`<line x1="${left}" y1="${Y(value)}" x2="${w-right}" y2="${Y(value)}" stroke="#e5ecec"/>`+text(left-7,Y(value)+4,f(value,2),'text-anchor="end"')}for(const q of [0,20,40,60,80,100])out+=text(X(q),h-22,q+'%','text-anchor="middle"');out+=text(left,14,gap?'Validation − train · nats/byte':'NLL · nats/byte')+text(X(20)+5,top+14,'20% cutoff · '+r.steps*.2+' steps')+text((left+w-right)/2,h-5,'% of '+r.steps.toLocaleString()+' planned updates','text-anchor="middle"');out+=`<line x1="${X(20)}" y1="${top}" x2="${X(20)}" y2="${h-bottom}" stroke="#86aeb4" stroke-dasharray="4 4"/>`;lines.forEach(l=>{out+=`<polyline points="${l.values.map((y,i)=>`${X(i*5)},${Y(y)}`).join(' ')}" fill="none" stroke="${l.color}" stroke-width="2.4"/>`});marks.filter(m=>m.value!==null).forEach(m=>{const x=X(100),y=Y(m.value);out+=`<path d="M ${x} ${y-6} L ${x+6} ${y} L ${x} ${y+6} L ${x-6} ${y} Z" fill="white" stroke="${m.color}" stroke-width="2"><title>Issued endpoint ${f(m.value)}</title></path>`});if(gap&&pred.gap===null)out+=text(left+10,top+25,'This forecaster did not issue a gap.');svg('trajectory',w,h,out);$('endpointNumbers').innerHTML=[['Validation',v[20],pred.validation],['Training',t[20],pred.train],['Gap',actualGap[20],pred.gap]].map(([name,actual,issued])=>`<div>${name} endpoint<strong>${f(actual)}</strong><span class="muted">Forecast ${issued===null?'not issued':f(issued)}<br>${issued===null?'':`Error ${signed(issued-actual)}`}</span></div>`).join('');}
function scatter(){const m=$('forecast').value,points=Object.keys(D.rows).filter(i=>D.forecasts[m][i].gap!==null).map(i=>({id:i,x:D.validation[i][20]-D.train[i][20],y:D.forecasts[m][i].gap})),w=Math.max(300,$('gapScatter').clientWidth),h=310,L=54,R=18,T=20,B=48;if(!points.length){svg('gapScatter',w,h,text(w/2,h/2,'No gap forecast issued by this method.','text-anchor="middle"'));$('gapSummary').textContent=`Coverage 0/${D.study.runs}. Missing forecasts are not treated as zero.`;return}let lo=Math.min(...points.flatMap(p=>[p.x,p.y])),hi=Math.max(...points.flatMap(p=>[p.x,p.y])),pad=Math.max((hi-lo)*.1,.01);lo-=pad;hi+=pad;const X=x=>L+(x-lo)/(hi-lo)*(w-L-R),Y=y=>h-B-(y-lo)/(hi-lo)*(h-B-T);let out=`<line x1="${X(lo)}" y1="${Y(lo)}" x2="${X(hi)}" y2="${Y(hi)}" stroke="#93abad" stroke-dasharray="4 4"/>`;for(let i=0;i<4;i++){const x=lo+(hi-lo)*i/3;out+=text(X(x),h-B+18,f(x,2),'text-anchor="middle"')+text(L-7,Y(x)+4,f(x,2),'text-anchor="end"')}out+=text((w+L-R)/2,h-8,'Observed gap','text-anchor="middle"')+text(L,T-7,'Forecast gap');points.sort((a,b)=>(a.id===activeRun?1:0)-(b.id===activeRun?1:0));points.forEach(p=>{const active=p.id===activeRun;out+=`<circle data-run="${esc(p.id)}" tabindex="0" role="button" aria-label="Inspect ${esc(p.id)}" cx="${X(p.x)}" cy="${Y(p.y)}" r="${active?6:3.5}" fill="${active?orange:blue}" fill-opacity="${active?1:.4}" stroke="${active?'white':'none'}"><title>${esc(p.id)} · observed ${f(p.x)} · forecast ${f(p.y)}</title></circle>`});svg('gapScatter',w,h,out);$('gapScatter').querySelectorAll('[data-run]').forEach(el=>{const activate=()=>{activeRun=el.dataset.run;$('panel').value=panelList.find(p=>D.panels[p].includes(activeRun));runView();scatter()};el.onclick=activate;el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate()}}});$('gapSummary').textContent=`Gap MAE ${f(mean(points.map(p=>Math.abs(p.y-p.x))))} · signed bias ${signed(mean(points.map(p=>p.y-p.x)))} nats/byte · ${points.length}/${D.study.runs} forecasts. Selected run ${activeRun}.`;}
function usage(){const arms=[...new Set(Object.values(D.usage).flatMap(v=>Object.keys(v)))],sum=arm=>Object.values(D.usage).reduce((s,v)=>({gpu_s:s.gpu_s+(v[arm]?.gpu_s||0),input_tokens:s.input_tokens+(v[arm]?.input_tokens||0),output_tokens:s.output_tokens+(v[arm]?.output_tokens||0)}),{gpu_s:0,input_tokens:0,output_tokens:0}),raw=sum('raw');$('sharedUsage').innerHTML=`<div><strong>${raw.input_tokens.toLocaleString()}</strong><span class="muted">shared input tokens</span></div><div><strong>${raw.output_tokens.toLocaleString()}</strong><span class="muted">shared output tokens</span></div><div><strong>${raw.gpu_s.toFixed(1)} s</strong><span class="muted">recorded raw inference</span></div>`;$('usageArms').innerHTML=arms.map(a=>{const s=sum(a);return `<p><strong>${esc(a)}</strong> · ${s.input_tokens.toLocaleString()} input + ${s.output_tokens.toLocaleString()} output tokens · ${s.gpu_s.toFixed(1)} GPU seconds</p>`}).join('');}
function update(){pairedView();runView();scatter()}
for(const id of ['policyA','policyB','finishers','metric'])$(id).onchange=update;$('panel').onchange=()=>{activeRun=null;runView();scatter()};$('forecast').onchange=()=>{runView();scatter()};$('curveMode').onchange=runView;window.addEventListener('resize',update);usage();update();
</script></body></html>'''


def render(data):
    prepared = prepare(data)
    study = prepared["study"]
    secondary = study["secondary"]
    replacements = {
        "__STUDY_EYEBROW__": "Secondary high-reuse challenge · offline explorer" if secondary else "Prospective gap study · offline explorer",
        "__RUN_COUNT__": str(study["runs"]), "__PANEL_COUNT__": str(study["panels"]), "__CELL_COUNT__": str(study["cells"]),
        "__DEFAULT_KIND__": "Secondary high-reuse challenge" if secondary else "Locked primary comparison",
        "__ONE_LABEL__": "1 · standard replay" if secondary else "1 · primary",
        "__FIXED_LABEL__": "Fixed windows · deployment" if secondary else "Fixed windows · primary",
        "__CELL_DESCRIPTION__": ("Each secondary cell crosses architecture, book and training-data size (64 or 512 KiB). Width 128 and duration 3,200 updates are fixed. All four learning rates use cosine decay."
                                 if secondary else "Each cell crosses architecture, book, width and duration."),
        "__CONTROL_DESCRIPTION__": ("This entire high-reuse challenge is secondary. Numerical models, masked-input fusion, alternate weights, extra Qwen prompts and two-finisher policies remain descriptive comparisons. None replaces the original primary study."
                                    if secondary else "Numerical models, masked-input fusion, alternate fusion weights, extra Qwen prompts and two-finisher policies are secondary comparisons. They do not replace the locked primary."),
    }
    html = HTML
    for token, value in replacements.items():
        html = html.replace(token, value)
    encoded = json.dumps(prepared, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return html.replace("__CORE__", CORE_JS).replace("__DATA__", encoded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    html = render(json.loads(args.input.read_text()))
    with args.output.open("x", encoding="utf-8") as output:
        output.write(html)


if __name__ == "__main__":
    main()
