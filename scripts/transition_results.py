"""Score a complete GRU transition-forecast pilot on a shared future grid.

Usage: python -m scripts.transition_results ROOT DEST
Reads saved targets/forecasts only; writes fresh metrics.json, scores.csv and
replay.html. Artifact sealing and model-fitting provenance are audited separately.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import re

import numpy as np
from tdmodel.horizon_metrics import check, loads, number

STEPS = np.arange(200, 801, 40)
CUTOFFS = (40, 120, 160)
METHODS = ("recipe_mean", "timing_loss", "timing_grad", "timing_adam", "timing_full", "residual_loss", "residual_full")
CONTRASTS = ((120,"timing_loss",120,"recipe_mean"), (120,"timing_loss",40,"timing_loss"),
             (160,"timing_loss",120,"timing_loss"), (120,"timing_full",120,"timing_loss"))


def vector(value, length, name, nonnegative=False):
    check(isinstance(value,list) and len(value)==length and all(number(x) for x in value), f"{name} needs {length} finite values")
    out=np.array(value,dtype=float)
    check(not nonnegative or (out>=0).all(), f"Negative observed {name}")
    return out


def timing(curves):
    drops=-np.diff(curves,axis=1)
    return STEPS[1:][np.argmax(drops,axis=1)], drops.max(axis=1), (drops==drops.max(axis=1)[:,None]).sum(axis=1)


def ranking(prediction,truth,rows):
    """Unordered seed pairs within the same LR and schedule; no across-recipe pairs."""
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['lr'],r['schedule']].append(i)
    credit=np.zeros(16);eligible=np.zeros(16,dtype=int);ties=np.zeros(16,dtype=int);pred_ties=np.zeros(16,dtype=int)
    for indices in groups.values():
        for i,j in itertools.combinations(indices,2):
            actual=truth[i]-truth[j];pred=prediction[i]-prediction[j]
            valid=actual!=0
            credit+=np.where(valid,np.where(pred==0,.5,(np.sign(pred)==np.sign(actual)).astype(float)),0.)
            eligible+=valid;ties+=~valid;pred_ties+=valid&(pred==0)
    def entry(c,n,t,p):
        return {'credit':float(c),'eligible':int(n),'actual_ties_excluded':int(t),'prediction_ties_half_credit':int(p),
                'accuracy':float(c/n) if n else None}
    points=[entry(*values) for values in zip(credit,eligible,ties,pred_ties)]
    return {'all_queries':entry(credit.sum(),eligible.sum(),ties.sum(),pred_ties.sum()),
            'at_280':points[2],'endpoint':points[-1],'per_query':points}


def score(prediction,truth,rows):
    delta=prediction-truth
    check(np.isfinite(delta).all(),'Nonfinite forecast errors')
    actual_drop,actual_size,actual_ties=timing(truth)
    predicted_drop,predicted_size,predicted_ties=timing(prediction)
    hits=(delta>=np.log1p(-.05))&(delta<=np.log1p(.05))
    return {'runs':len(rows),'trajectory_mae':float(abs(delta).mean()),'endpoint_mae':float(abs(delta[:,-1]).mean()),
            'per_query_mae':abs(delta).mean(axis=0).tolist(),'per_query_bias':delta.mean(axis=0).tolist(),
            'actual_endpoint_mean':float(truth[:,-1].mean()),'predicted_endpoint_mean':float(prediction[:,-1].mean()),
            'negative_prediction_count':int((prediction<0).sum()),
            'timing':{'mae_steps':float(abs(predicted_drop-actual_drop).mean()),
                'signed_bias_steps':float((predicted_drop-actual_drop).mean()),
                'actual_mean_step':float(actual_drop.mean()),'predicted_mean_step':float(predicted_drop.mean()),
                'exact_count':int((predicted_drop==actual_drop).sum()),'within_40_count':int((abs(predicted_drop-actual_drop)<=40).sum()),
                'actual_positive_drop_runs':int((actual_size>0).sum()),'predicted_positive_drop_runs':int((predicted_size>0).sum()),
                'actual_tied_maximum_runs':int((actual_ties>1).sum()),'predicted_tied_maximum_runs':int((predicted_ties>1).sum())},
            'relative_perplexity_5pct':{'endpoint_count':int(hits[:,-1].sum()),'endpoint_fraction':float(hits[:,-1].mean()),
                'trajectory_count':int(hits.all(axis=1).sum()),'trajectory_fraction':float(hits.all(axis=1).mean()),
                'point_count':int(hits.sum()),'point_denominator':int(hits.size),'point_fraction':float(hits.mean())},
            'seed_discrimination':ranking(prediction,truth,rows)}


def load(root):
    root=Path(root);hashes={}
    def text(path):
        raw=path.read_bytes();hashes[str(path.relative_to(root))]=hashlib.sha256(raw).hexdigest();return raw.decode()
    paths=sorted((root/'targets').glob('*.json'))
    check(len(paths)==48,'Expected exactly 48 target JSON files; incomplete/failed attempts cannot be dropped')
    rows=[];seen=set();groups=defaultdict(list)
    for path in paths:
        r=loads(text(path))
        check(isinstance(r,dict) and {'run_id','cell','lr','schedule','seed','loss'}<=set(r),'Missing target fields')
        rid=r['run_id']
        check(isinstance(rid,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',rid) and rid not in seen
              and path.stem==rid,'Unsafe, duplicate or filename-mismatched run ID')
        seen.add(rid)
        check(r['cell']=='gru_large' and r['schedule'] in ('flat','cosine'),'Unexpected target cell or schedule')
        check(number(r['lr']) and r['lr']>0 and type(r['seed']) is int and r['seed']>=0,'Invalid LR or seed')
        check('status' not in r or r['status']=='completed','Noncompleted target')
        vector(r['loss'],21,'target loss',True)
        groups[r['lr'],r['schedule']].append(r)
        rows.append(r)
    rates=sorted({r['lr'] for r in rows})
    check(len(rates)==6 and set(groups)==set(itertools.product(rates,('flat','cosine'))),'Expected six rates and two schedules')
    check(all(len(g)==4 and len({r['seed'] for r in g})==4 for g in groups.values()),'Each LR/schedule needs four distinct seeds')
    rows.sort(key=lambda r:(r['lr'],r['schedule'],r['seed'],r['run_id']))
    supplied={}
    for line in text(root/'predictions.jsonl').splitlines():
        if not line.strip():continue
        p=loads(line)
        check(isinstance(p,dict) and set(p)=={'run_id','cutoff','method','prediction'},'Unexpected prediction fields')
        check(p['run_id'] in seen and type(p['cutoff']) is int and p['cutoff'] in CUTOFFS and p['method'] in METHODS,
              'Unknown prediction binding')
        key=p['run_id'],p['cutoff'],p['method']
        check(key not in supplied,'Duplicate prediction')
        supplied[key]=vector(p['prediction'],16,'prediction')
    check(set(supplied)==set(itertools.product(seen,CUTOFFS,METHODS)),'Incomplete run/cutoff/method grid')
    return rows,rates,supplied,hashes


def evaluate(root):
    rows,rates,supplied,hashes=load(root)
    truth=np.array([r['loss'][5:] for r in rows])
    forecasts={(c,m):np.array([supplied[r['run_id'],c,m] for r in rows]) for c in CUTOFFS for m in METHODS}
    scopes={'all':np.arange(48),**{s:np.array([i for i,r in enumerate(rows) if r['schedule']==s]) for s in ('flat','cosine')}}
    summary={str(c):{m:{s:score(forecasts[c,m][ix],truth[ix],[rows[i] for i in ix]) for s,ix in scopes.items()}
                     for m in METHODS} for c in CUTOFFS}
    samples=np.array(list(itertools.product(range(6),repeat=6)),dtype=np.int8)
    def interval(values):
        if any(v is None for v in values):
            return {'per_recipe_gain':values,'identified_recipe_groups':sum(v is not None for v in values),
                    'mean_gain':None,'descriptive_95_interval':None,'status':'undefined because a recipe has no non-tied actual seed pairs'}
        x=np.array(values)
        return {'per_recipe_gain':values,'identified_recipe_groups':6,'mean_gain':float(x.mean()),
                'descriptive_95_interval':np.quantile(x[samples].mean(axis=1),[.025,.975]).tolist(),
                'recipe_wins':int((x>0).sum()),'recipe_ties':int((x==0).sum()),'recipe_losses':int((x<0).sum())}
    comparisons={}
    for cc,cm,rc,rm in CONTRASTS:
        identifier=f'{cc}:{cm}_vs_{rc}:{rm}'
        comparisons[identifier]={'candidate':{'cutoff':cc,'method':cm},'reference':{'cutoff':rc,'method':rm},'by_scope':{}}
        for scope,scope_ix in scopes.items():
            differences=defaultdict(list)
            for rate in rates:
                ix=np.array([i for i in scope_ix if rows[i]['lr']==rate])
                a=score(forecasts[cc,cm][ix],truth[ix],[rows[i] for i in ix])
                b=score(forecasts[rc,rm][ix],truth[ix],[rows[i] for i in ix])
                for metric in ('trajectory_mae','endpoint_mae'):differences[metric].append(b[metric]-a[metric])
                differences['timing_mae_steps'].append(b['timing']['mae_steps']-a['timing']['mae_steps'])
                for where in ('all_queries','at_280','endpoint'):
                    av,bv=a['seed_discrimination'][where]['accuracy'],b['seed_discrimination'][where]['accuracy']
                    differences['seed_'+where+'_accuracy'].append(av-bv if av is not None and bv is not None else None)
                for where in ('endpoint','trajectory'):
                    differences[where+'_ppl_5pct_fraction'].append(a['relative_perplexity_5pct'][where+'_fraction']-b['relative_perplexity_5pct'][where+'_fraction'])
            comparisons[identifier]['by_scope'][scope]={k:interval(v) for k,v in differences.items()}
    csv_rows=[]
    actual_timing,actual_drop,_=timing(truth)
    for (cutoff,method),prediction in forecasts.items():
        pred_timing,pred_drop,_=timing(prediction);delta=prediction-truth
        hits=(delta>=np.log1p(-.05))&(delta<=np.log1p(.05))
        for i,r in enumerate(rows):
            csv_rows.append({'run_id':r['run_id'],'lr':r['lr'],'schedule':r['schedule'],'seed':r['seed'],
                'cutoff':cutoff,'method':method,'trajectory_mae':float(abs(delta[i]).mean()),'endpoint_mae':float(abs(delta[i,-1])),
                'actual_drop_step':int(actual_timing[i]),'predicted_drop_step':int(pred_timing[i]),
                'drop_step_absolute_error':int(abs(pred_timing[i]-actual_timing[i])),
                'actual_max_drop':float(actual_drop[i]),'predicted_max_drop':float(pred_drop[i]),
                'endpoint_ppl_5pct_hit':int(hits[i,-1]),'trajectory_ppl_5pct_hit':int(hits[i].all()),
                'predicted_endpoint':float(prediction[i,-1]),'actual_endpoint':float(truth[i,-1])})
    report={'schema_version':1,'population':{'runs':48,'cell':'gru_large','recipe_groups':6,'recipe_rates':rates,
        'schedules':['flat','cosine'],'seeds_per_recipe_schedule':4,'cutoffs':list(CUTOFFS),'methods':list(METHODS),
        'target_steps':list(range(0,801,40)),'scored_steps':STEPS.tolist(),'timing_ending_steps':STEPS[1:].tolist()},
        'definitions':{'timing':'Largest adjacent observed/predicted loss decrease within the common 200–800 grid; earliest ending step wins exact ties. Nonpositive maximum drops are counted explicitly and are not evidence of a transition.',
            'seed_discrimination':'All unordered seed pairs within LR/schedule at identical query steps. Actual ties are excluded; exact predicted ties earn half credit. Accuracy is pooled credit divided by eligible pair comparisons.',
            'ppl':'Literal |exp(predicted NLL - observed NLL)-1| <= 0.05; trajectory hit requires all sixteen future points.',
            'weighting':'Equal runs and query points on the complete balanced grid; uncertainty groups all schedules/seeds at each LR.',
            'gains':'Reference minus candidate error for MAE/timing; candidate minus reference accuracy/hit fraction otherwise. Contrasts average these gains equally over the six LR recipes.',
            'seed_uncertainty':'Compute eligible-pair accuracy within each LR recipe first. All six recipes must have eligible actual seed pairs; otherwise the interval is left undefined.'},
        'uncertainty':{'method':'Exact enumeration of all 6^6 with-replacement paired recipe bootstrap resamples',
            'resamples':len(samples),'groups':6,'interval':'Descriptive 2.5 and 97.5 percentiles; six fixed recipes do not establish population calibration.'},
        'scores':summary,'comparisons':comparisons,'provenance':{'input_sha256':hashes,'evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'artifact_seal_verified':False,'model_refit_performed':False},
        'limitations':['Complete saved curves are used for retrospective scoring. This tool does not verify when predictions were sealed or their training/data provenance.',
            'Cutoffs have different information budgets, but all scores use the same future timestamps. More prefix access is not a matched-information method effect.',
            'The steepest observed drop is a discrete timing statistic, not independent identification of a latent phase transition.',
            'Seed pairs, timestamps and schedules are dependent; uncertainty is grouped at the six target LRs.']}
    visible=[{k:r[k] for k in ('run_id','lr','schedule','seed','loss')} for r in rows]
    for r in visible:r['forecasts']={str(c):{m:supplied[r['run_id'],c,m].tolist() for m in METHODS} for c in CUTOFFS}
    return report,csv_rows,visible


HTML=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'"><title>Transition forecasting · shared horizon</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#19313b;font:14px/1.55 system-ui,sans-serif}main{max-width:1160px;margin:auto;padding:32px 22px}h1{font-size:clamp(30px,5vw,46px);line-height:1.15;letter-spacing:-.04em;margin:8px 0 14px}h2{font-size:20px;margin:0}p{margin:9px 0}.eyebrow{font-size:11px;letter-spacing:.12em;color:#14766b;font-weight:750;text-transform:uppercase}.note{font-size:12px;color:#61747b}.notice{border-left:3px solid #b78a4a;background:#fff9ed;padding:12px 16px;margin:20px 0;color:#765833}.panel{border:1px solid #dce5e3;background:white;border-radius:14px;padding:23px;margin:20px 0}.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#61747b;min-width:0}select,button{font:inherit;background:white;border:1px solid #dce5e3;color:inherit;padding:8px;border-radius:8px;min-height:38px;min-width:0;max-width:100%}select{width:100%}button{cursor:pointer}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #b5a5e9;outline-offset:2px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:10px;text-align:right;border-bottom:1px solid #edf1ef;white-space:nowrap}td{font-size:12px}th{font-size:10px;text-transform:uppercase;color:#61747b}td:first-child,th:first-child{text-align:left}.active{background:#f0edfa}.method{border:0;background:transparent;padding:0;min-height:24px;text-align:left}.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}.card{background:#f6f8f7;border-radius:9px;padding:15px}.card strong{font-size:23px;display:block}.positive{color:#14766b}.negative{color:#9b5040}svg{width:100%;height:auto;display:block}svg text{font-family:inherit;font-size:11px;fill:#61747b}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px}.swatch{display:inline-block;width:22px;border-top:3px solid;vertical-align:middle;margin-right:5px}.dashed{border-top-style:dashed}.meta{font:11px/1.7 ui-monospace,monospace;color:#61747b;overflow-wrap:anywhere}details{margin-top:18px;border-top:1px solid #dce5e3;padding-top:14px}summary{cursor:pointer;font-weight:650;font-size:12px}pre{font:11px/1.65 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:280px;overflow:auto}@media(max-width:700px){.controls{grid-template-columns:1fr 1fr}.panel{padding:17px}.cards{grid-template-columns:1fr}}@media(max-width:400px){main{padding:22px 12px}.panel{padding:13px}td,th{padding:8px}}
</style></head><body><main><div class="eyebrow">GRU · transition forecast pilot</div><h1>When does the loss drop?</h1><p>48 runs · 6 target learning rates · 2 schedules · 4 seeds. Every cutoff is evaluated at the same sixteen future steps, 200–800.</p><div class="notice"><strong>Exploratory comparisons.</strong> Later cutoffs reveal more training. Timing here means the largest logged loss decrease, not proof of a latent phase transition. Six recipe groups support descriptive uncertainty.</div><section class="panel"><h2>Accuracy on the shared future</h2><div class="controls"><label>Visible cutoff<select id="cutoff"></select></label><label>Schedule population<select id="schedule"></select></label><label>Selected method<select id="method"></select></label><label>Comparator<select id="reference"></select></label></div><div class="scroll"><table><thead><tr><th>Method</th><th>NLL MAE</th><th>Endpoint MAE</th><th>Drop timing MAE</th><th>Seed order at 280</th><th>Seed order all</th><th>PPL endpoint ≤5%</th><th>PPL all 16 ≤5%</th></tr></thead><tbody id="scores"></tbody></table></div><p class="note">PPL columns show exact hit counts. All sixteen points must pass for a trajectory hit. Seed ordering compares only seeds at the same learning rate and schedule; predicted ties earn ½, actual ties are excluded.</p><h2 style="margin-top:22px">Prechosen contrasts</h2><div id="contrasts" class="cards" style="margin-top:15px"></div><p class="note">Positive gain means lower trajectory MAE. Intervals enumerate all 46,656 paired recipe-bootstrap resamples. Cutoff gains are evaluated on exactly the same future window.</p></section><section class="panel"><h2>Inspect a run</h2><label style="margin:15px 0">Run in the selected schedule<select id="run"></select></label><div class="meta" id="meta"></div><svg id="chart" viewBox="0 0 1000 350" role="img" aria-label="Shared-grid actual and forecast losses"></svg><div id="legend" class="legend"></div><p class="note" id="timing"></p><details><summary>Visible prefix and exact future values</summary><p class="note" id="prefix"></p><div class="scroll"><table><thead><tr><th>Step</th><th>Selected</th><th>Comparator</th><th>Actual</th></tr></thead><tbody id="queries"></tbody></table></div></details></section><section class="panel"><h2>Evidence boundaries</h2><p class="note">The chart starts at step 200. Drop timing therefore uses intervals ending at 240–800; transitions before this window are not assessed. Actual and predicted ties select the earliest ending step. Nonpositive maximum drops are counted in the JSON report.</p><p class="note">These files score already saved predictions. Forecast sealing, donor separation and input provenance require their separate audit. None of the models is refitted here.</p><details><summary>Definitions and provenance</summary><pre id="receipt"></pre></details></section></main><script id="data" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),M=D.metrics,P=M.population,$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),f=n=>Number(n).toFixed(4),pct=x=>x===null?'No eligible pairs':(100*x).toFixed(1)+'%',options=(id,v,label=x=>x)=>{$(id).innerHTML=v.map(x=>`<option value="${esc(x)}">${esc(label(x))}</option>`).join('')};options('cutoff',P.cutoffs,c=>`${c} steps (${100*c/800}%)`);options('schedule',['all',...P.schedules]);options('method',P.methods);options('reference',P.methods);$('cutoff').value='120';$('method').value='timing_loss';$('reference').value='recipe_mean';$('receipt').textContent=JSON.stringify({definitions:M.definitions,uncertainty:M.uncertainty,provenance:M.provenance,limitations:M.limitations},null,2);
function table(){const c=$('cutoff').value,s=$('schedule').value;$('scores').innerHTML=P.methods.map(m=>{const x=M.scores[c][m][s],h=x.relative_perplexity_5pct;return `<tr class="${m===$('method').value?'active':''}"><td><button class="method" data-method="${esc(m)}">${esc(m)}</button></td><td>${f(x.trajectory_mae)}</td><td>${f(x.endpoint_mae)}</td><td>${x.timing.mae_steps.toFixed(1)} steps</td><td>${pct(x.seed_discrimination.at_280.accuracy)}</td><td>${pct(x.seed_discrimination.all_queries.accuracy)}</td><td>${h.endpoint_count}/${x.runs}</td><td>${h.trajectory_count}/${x.runs}</td></tr>`}).join('');document.querySelectorAll('[data-method]').forEach(e=>e.onclick=()=>{$('method').value=e.dataset.method;table();plot()});$('contrasts').innerHTML=Object.values(M.comparisons).map(c=>{const g=c.by_scope[s].trajectory_mae;return `<div class="card"><span class="note">${esc(c.candidate.method)} @ ${c.candidate.cutoff} vs ${esc(c.reference.method)} @ ${c.reference.cutoff}</span><strong class="${g.mean_gain>=0?'positive':'negative'}">${g.mean_gain>0?'+':''}${f(g.mean_gain)}</strong><span class="note">NLL MAE gain · [${g.descriptive_95_interval.map(f).join(', ')}]</span></div>`}).join('')}
function runs(){const old=$('run').value,rows=D.rows.filter(r=>$('schedule').value==='all'||r.schedule===$('schedule').value);options('run',rows.map(r=>r.run_id),id=>{const r=rows.find(r=>r.run_id===id);return `LR ${r.lr.toPrecision(5)} · ${r.schedule} · seed ${r.seed}`});if(rows.some(r=>r.run_id===old))$('run').value=old;plot()}
function peak(v){const d=v.slice(1).map((x,i)=>v[i]-x);return P.timing_ending_steps[d.indexOf(Math.max(...d))]}
function plot(){const r=D.rows.find(r=>r.run_id===$('run').value);if(!r)return;const c=$('cutoff').value,m=$('method').value,b=$('reference').value,actual=r.loss.slice(5),selected=r.forecasts[c][m],ref=r.forecasts[c][b],series=[{v:ref,color:'#8a9aa4',dash:true},{v:selected,color:'#6b51c9'},{v:actual,color:'#19313b'}],values=series.flatMap(s=>s.v),lo=Math.min(...values),hi=Math.max(...values),pad=Math.max(.03,(hi-lo)*.15),w=Math.max(280,$('chart').getBoundingClientRect().width||1000),h=340,x=t=>48+(t-200)/600*(w-66),y=v=>h-35-(v-lo+pad)/(hi-lo+2*pad)*(h-55);$('chart').setAttribute('viewBox',`0 0 ${w} ${h}`);let svg='';for(let i=0;i<5;i++){const v=lo-pad+(hi-lo+2*pad)*i/4;svg+=`<line x1="48" x2="${w-18}" y1="${y(v)}" y2="${y(v)}" stroke="#e7ecea"/><text x="40" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`}for(const t of [200,400,600,800])svg+=`<text x="${x(t)}" y="${h-10}" text-anchor="middle">${t}</text>`;for(const s of series)svg+=`<polyline fill="none" stroke="${s.color}" stroke-width="2.2" ${s.dash?'stroke-dasharray="6 5"':''} points="${s.v.map((v,i)=>x(P.scored_steps[i])+','+y(v)).join(' ')}"/>`;$('chart').innerHTML=svg;$('legend').innerHTML=`<span><i class="swatch" style="color:#6b51c9"></i>${esc(m)}</span><span><i class="swatch dashed" style="color:#8a9aa4"></i>${esc(b)}</span><span><i class="swatch" style="color:#19313b"></i>Actual</span>`;$('meta').textContent=`${r.run_id} · LR ${r.lr.toPrecision(7)} · ${r.schedule} · seed ${r.seed} · visible through ${c}`;$('timing').textContent=`Largest logged drop ends at step ${peak(actual)} in the actual curve, ${peak(selected)} in the selected forecast and ${peak(ref)} in the comparator.`;$('prefix').textContent=r.loss.slice(0,Number(c)/40+1).map((v,i)=>`Step ${40*i}: ${f(v)}`).join(' · ');$('queries').innerHTML=P.scored_steps.map((t,i)=>`<tr><td>${t}</td><td>${f(selected[i])}</td><td>${f(ref[i])}</td><td>${f(actual[i])}</td></tr>`).join('')}
for(const id of ['cutoff','method'])$(id).onchange=()=>{table();plot()};$('schedule').onchange=()=>{table();runs()};for(const id of ['run','reference'])$(id).onchange=plot;window.addEventListener('resize',plot);table();runs();
</script></body></html>'''


def write_results(root,dest):
    dest=Path(dest);paths=[dest/name for name in ('metrics.json','scores.csv','replay.html')]
    check(not any(p.exists() for p in paths),'Output already exists; use a fresh destination')
    report,csv_rows,rows=evaluate(root)
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(csv_rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(csv_rows)
    payload=json.dumps({'metrics':report,'rows':rows},separators=(',',':'),allow_nan=False)
    payload=payload.replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    contents=[json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',stream.getvalue(),HTML.replace('__DATA__',payload)]
    dest.mkdir(parents=True,exist_ok=True)
    for path,content in zip(paths,contents):
        with path.open('x',encoding='utf-8',newline='') as output:output.write(content)
    return {'status':'passed','runs':48,'scored_forecasts':len(csv_rows),'recipe_groups':6,'outputs':{p.name:str(p) for p in paths}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('dest',type=Path)
    args=parser.parse_args(argv)
    try:print(json.dumps(write_results(args.root,args.dest),allow_nan=False))
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as error:
        print(json.dumps({'status':'failed','error':str(error)}));return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
