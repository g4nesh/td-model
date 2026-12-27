"""Screen one challenger, then report a reserved-rate meta-model comparison.

First: python -m scripts.meta_results ROOT DEST --stage select
Then:  python -m scripts.meta_results ROOT DEST
Selection reads only screening target files and writes immutable selection.json.
Reporting verifies that receipt before opening any confirmation target file.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
from functools import lru_cache
import hashlib
import io
import itertools
import json
from pathlib import Path
import re

import numpy as np
from tdmodel.horizon_metrics import check, loads, number
from scripts import transition_results as shared

CONTROLS=("frozen_20","recipe_mean")
SCREEN_INDICES=(0,3,4,7,8,11)
CONFIRM_INDICES=(1,2,5,6,9,10)
BOOTSTRAP_DRAWS,BOOTSTRAP_SEED=20000,20261226


def digest(raw):return hashlib.sha256(raw).hexdigest()

def read(path):return loads(Path(path).read_bytes().decode())


def load_contract(root):
    root=Path(root);raw=(root/'plan.json').read_bytes();plan=loads(raw.decode())
    check(isinstance(plan,dict) and {'methods','screen_lrs','confirm_lrs','targets'}<=set(plan),'Plan needs methods, split rates and target metadata')
    methods=plan['methods']
    check(isinstance(methods,list) and len(methods)>=3 and all(isinstance(m,str) and m for m in methods)
          and len(methods)==len(set(methods)) and set(CONTROLS)<=set(methods),'Invalid methods or missing controls')
    rates=[]
    for split in ('screen','confirm'):
        v=plan[split+'_lrs']
        check(isinstance(v,list) and len(v)==6 and all(number(x) and x>0 for x in v) and len(set(v))==6,'Each split needs six distinct positive rates')
        rates+=v
    check(len(set(rates))==12,'Screen and confirmation rates overlap')
    ordered=sorted(rates)
    check(set(plan['screen_lrs'])=={ordered[i] for i in SCREEN_INDICES}
          and set(plan['confirm_lrs'])=={ordered[i] for i in CONFIRM_INDICES},'Changed preassigned rate split')
    targets=plan['targets'];check(isinstance(targets,list) and len(targets)==96,'Expected 96 planned targets')
    ids=set();groups=defaultdict(list)
    for r in targets:
        check(isinstance(r,dict) and {'run_id','lr','schedule','cell','seed'}<=set(r)
              and not {'loss','future','prediction'}.intersection(r),'Target metadata must identify runs without outcomes')
        rid=r['run_id']
        check(isinstance(rid,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',rid) and rid not in ids,'Unsafe or duplicate target ID')
        ids.add(rid)
        check(r['lr'] in rates and r['schedule'] in ('flat','cosine') and isinstance(r['cell'],str)
              and r['cell'] and type(r['seed']) is int and r['seed']>=0,'Invalid target metadata')
        groups[r['lr'],r['schedule']].append(r)
    check(len({r['cell'] for r in targets})==1,'This pilot must use one declared model cell')
    check(set(groups)==set(itertools.product(rates,('flat','cosine'))) and all(len(g)==4 and len({r['seed'] for r in g})==4 for g in groups.values()),'Incomplete 12-rate/two-schedule/four-seed grid')
    targets=sorted(targets,key=lambda r:(r['lr'],r['schedule'],r['seed'],r['run_id']))
    raw_predictions=(root/'predictions.jsonl').read_bytes();supplied={}
    for line in raw_predictions.decode().splitlines():
        if not line.strip():continue
        p=loads(line)
        check(isinstance(p,dict) and set(p)=={'run_id','method','cutoff','prediction'} and p['run_id'] in ids
              and p['method'] in methods and type(p['cutoff']) is int and p['cutoff']==160,'Invalid prediction binding')
        key=p['run_id'],p['method'];check(key not in supplied,'Duplicate prediction')
        supplied[key]=shared.vector(p['prediction'],16,'prediction')
    check(set(supplied)==set(itertools.product(ids,methods)),'Incomplete target/method prediction grid')
    return plan,targets,supplied,{'plan_sha256':digest(raw),'predictions_sha256':digest(raw_predictions)}


def target_rows(root,bindings):
    rows=[];hashes={}
    for binding in bindings:
        path=Path(root)/'targets'/(binding['run_id']+'.json');raw=path.read_bytes();r=loads(raw.decode())
        check(isinstance(r,dict) and all(k in r and type(r[k]) is type(v) and r[k]==v for k,v in binding.items()),'Target/plan metadata mismatch')
        check('status' not in r or r['status']=='completed','Incomplete target outcome')
        shared.vector(r.get('loss'),21,'target loss',True)
        hashes[binding['run_id']]=digest(raw);rows.append(r)
    return rows,hashes


def summarize(rows,supplied,methods):
    truth=np.array([r['loss'][5:] for r in rows]);result={}
    scopes={'all':np.arange(len(rows)),**{s:np.array([i for i,r in enumerate(rows) if r['schedule']==s]) for s in ('flat','cosine')}}
    for method in methods:
        pred=np.array([supplied[r['run_id'],method] for r in rows])
        result[method]={name:shared.score(pred[ix],truth[ix],[rows[i] for i in ix]) for name,ix in scopes.items()}
    return result


def selection_payload(root):
    plan,targets,supplied,hashes=load_contract(root)
    bindings=[r for r in targets if r['lr'] in plan['screen_lrs']]
    rows,screen_hashes=target_rows(root,bindings)  # Confirmation paths are never opened here.
    scores=summarize(rows,supplied,plan['methods'])
    challengers=sorted(set(plan['methods'])-set(CONTROLS))
    selected=min(challengers,key=lambda m:(scores[m]['all']['trajectory_mae'],m))
    return {'schema_version':1,'selected_challenger':selected,'selection_metric':'screen trajectory MAE on steps 200:800:40',
            'tie_break':'Exact numeric MAE, then lexicographic method name','excluded_controls':list(CONTROLS),
            'eligible_challengers':challengers,'screen_lrs':sorted(plan['screen_lrs']),'confirm_lrs':sorted(plan['confirm_lrs']),
            'screen_runs':48,'screen_scores':scores,**hashes,'screen_target_sha256':screen_hashes,
            'evaluator_sha256':digest(Path(__file__).read_bytes()),'shared_metric_helper_sha256':digest(Path(shared.__file__).read_bytes())}


def select(root,dest):
    path=Path(dest)/'selection.json';check(not path.exists(),'Selection already exists; it cannot be overwritten')
    selection=selection_payload(root)
    selection['saved_utc']=datetime.now(timezone.utc).isoformat()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as stream:json.dump(selection,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    return {'status':'selected','selected_challenger':selection['selected_challenger'],'selection':str(path),
            'screen_runs_opened':48,'confirmation_targets_opened':0}


@lru_cache(maxsize=4)
def resamples(n):
    if n<=6:return np.array(list(itertools.product(range(n),repeat=n)),dtype=np.int16)
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0,n,(BOOTSTRAP_DRAWS,n))


def uncertainty(gains):
    n=len(gains)
    if any(g is None for g in gains):
        return {'per_recipe_gain':gains,'identified_groups':sum(g is not None for g in gains),'mean_gain':None,
                'descriptive_95_interval':None,'sign_flip':None,'status':'Undefined because a recipe lacks eligible actual seed pairs'}
    d=np.array(gains,dtype=float);check(np.isfinite(d).all(),'Nonfinite recipe gain')
    observed=float(d.mean());samples=resamples(n)
    signs=np.array(list(itertools.product((-1.,1.),repeat=n)))
    null=(signs*d).mean(axis=1)
    tolerance=float(32*np.finfo(float).eps*max(float(abs(d).max()),np.finfo(float).tiny))
    upper=int((null>=observed-tolerance).sum());two=int((abs(null)>=abs(observed)-tolerance).sum())
    return {'per_recipe_gain':gains,'identified_groups':n,'mean_gain':observed,
            'descriptive_95_interval':np.quantile(d[samples].mean(axis=1),[.025,.975]).tolist(),
            'recipe_wins':int((d>0).sum()),'recipe_ties':int((d==0).sum()),'recipe_losses':int((d<0).sum()),
            'bootstrap_draws':len(samples),'bootstrap_exact_enumeration':n<=6,
            'sign_flip':{'assignments':len(signs),'candidate_better_tail_count':upper,'two_sided_tail_count':two,
                'candidate_better_p':upper/len(signs),'two_sided_p':two/len(signs),'comparison_tolerance':tolerance}}


def compare(rows,supplied,candidate,reference):
    rates=sorted({r['lr'] for r in rows});out={}
    for schedule in ('all','flat','cosine'):
        differences=defaultdict(list)
        for rate in rates:
            group=[r for r in rows if r['lr']==rate and (schedule=='all' or r['schedule']==schedule)]
            y=np.array([r['loss'][5:] for r in group])
            a=shared.score(np.array([supplied[r['run_id'],candidate] for r in group]),y,group)
            b=shared.score(np.array([supplied[r['run_id'],reference] for r in group]),y,group)
            for metric in ('trajectory_mae','endpoint_mae'):differences[metric].append(b[metric]-a[metric])
            differences['timing_mae_steps'].append(b['timing']['mae_steps']-a['timing']['mae_steps'])
            for where in ('all_queries','at_280','endpoint'):
                av,bv=a['seed_discrimination'][where]['accuracy'],b['seed_discrimination'][where]['accuracy']
                differences['seed_'+where+'_accuracy'].append(av-bv if av is not None and bv is not None else None)
            for where in ('endpoint','trajectory'):
                differences[where+'_ppl_5pct_fraction'].append(a['relative_perplexity_5pct'][where+'_fraction']-b['relative_perplexity_5pct'][where+'_fraction'])
        out[schedule]={k:uncertainty(v) for k,v in differences.items()}
    return {'candidate':candidate,'reference':reference,'recipe_rates':rates,'by_schedule':out}


def evaluate(root,dest):
    root,dest=Path(root),Path(dest);receipt_path=dest/'selection.json'
    check(receipt_path.is_file(),'Run --stage select first; confirmation requires a saved screening choice')
    raw_receipt=receipt_path.read_bytes();receipt=loads(raw_receipt.decode())
    expected=selection_payload(root)  # Rechecks only screening outcomes and the forecast/plan bytes.
    check(set(receipt)==set(expected)|{'saved_utc'} and {k:v for k,v in receipt.items() if k!='saved_utc'}==expected,
          'Selection receipt, screen inputs or code changed')
    when=datetime.fromisoformat(receipt['saved_utc'].replace('Z','+00:00'))
    check(when.utcoffset() is not None,'Selection timestamp lacks timezone')
    plan,targets,supplied,hashes=load_contract(root)
    check(all(receipt[k]==v for k,v in hashes.items()),'Plan or forecasts changed after selection verification')
    check({p.stem for p in (root/'targets').glob('*.json')}=={r['run_id'] for r in targets},'Incomplete or unexpected target files')
    # No confirmation file is opened until the persisted selection is verified above.
    screen,screen_hashes=target_rows(root,[r for r in targets if r['lr'] in plan['screen_lrs']])
    check(screen_hashes==receipt['screen_target_sha256'],'Screen outcomes changed after selection verification')
    confirm,confirm_hashes=target_rows(root,[r for r in targets if r['lr'] in plan['confirm_lrs']])
    target_hashes={**screen_hashes,**confirm_hashes}
    rows=sorted(screen+confirm,key=lambda r:(r['lr'],r['schedule'],r['seed'],r['run_id']))
    selected=receipt['selected_challenger']
    prespecified={
        'primary_frozen_vs_recipe_mean':compare(rows,supplied,'frozen_20','recipe_mean'),
        'confirmation_selected_vs_frozen':compare(confirm,supplied,selected,'frozen_20'),
        'confirmation_selected_vs_recipe_mean':compare(confirm,supplied,selected,'recipe_mean')}
    # All-method confirmation/all-rate summaries are produced only after selection.
    descriptive={name:summarize(group,supplied,plan['methods']) for name,group in (('all',rows),('screen',screen),('confirm',confirm))}
    csv_rows=[]
    for r in rows:
        y=np.array([r['loss'][5:]]);actual_time,actual_drop,_=shared.timing(y)
        split='screen' if r['lr'] in plan['screen_lrs'] else 'confirm'
        for method in plan['methods']:
            pred=supplied[r['run_id'],method];delta=pred-y[0];pt,pd,_=shared.timing(pred[None,:])
            hits=(delta>=np.log1p(-.05))&(delta<=np.log1p(.05))
            csv_rows.append({'run_id':r['run_id'],'lr':r['lr'],'schedule':r['schedule'],'seed':r['seed'],
                'split':split,'cutoff':160,'method':method,
                'analysis_role':'screen_development' if split=='screen' else 'selected_confirmation_or_control' if method in (*CONTROLS,selected) else 'secondary_prespecified_control' if method=='last_alignment' else 'post_selection_descriptive',
                'trajectory_mae':float(abs(delta).mean()),'endpoint_mae':float(abs(delta[-1])),
                'actual_drop_step':int(actual_time[0]),'predicted_drop_step':int(pt[0]),'drop_step_absolute_error':int(abs(pt[0]-actual_time[0])),
                'actual_max_drop':float(actual_drop[0]),'predicted_max_drop':float(pd[0]),
                'endpoint_ppl_5pct_hit':int(hits[-1]),'trajectory_ppl_5pct_hit':int(hits.all()),
                'actual_endpoint':float(y[0,-1]),'predicted_endpoint':float(pred[-1])})
    report={'schema_version':1,'population':{'runs':96,'recipe_groups':12,'screen_groups':6,'confirm_groups':6,
        'screen_lrs':sorted(plan['screen_lrs']),'confirm_lrs':sorted(plan['confirm_lrs']),'cell':rows[0]['cell'],
        'methods':plan['methods'],'secondary_prespecified_controls':['last_alignment'] if 'last_alignment' in plan['methods'] else [],'schedules':['flat','cosine'],'seeds_per_rate_schedule':4,'cutoff':160,
        'scored_steps':shared.STEPS.tolist(),'timing_ending_steps':shared.STEPS[1:].tolist()},
        'selection':{'selected_challenger':selected,'saved_utc':receipt['saved_utc'],'receipt_sha256':digest(raw_receipt),
            'metric':receipt['selection_metric'],'tie_break':receipt['tie_break'],'eligible_challengers':receipt['eligible_challengers'],
            'screen_trajectory_mae':{m:receipt['screen_scores'][m]['all']['trajectory_mae'] for m in plan['methods']},
            'confirmation_files_read_only_after_saved_receipt_validation':True},
        'prespecified_comparisons':prespecified,'descriptive_scores':descriptive,
        'descriptive_table_warning':'All-method tables over all 12 rates or confirmation rates are post-selection descriptive. They cannot replace the challenger selected on screen rates.',
        'uncertainty':{'unit':'LR recipe, keeping both schedules and all seeds together',
            'bootstrap':'Exact 6^6 enumeration for confirmation; deterministic 20,000 paired resamples for 12-rate primary',
            'bootstrap_seed':BOOTSTRAP_SEED,'sign_flip':'All 2^G signs of the recipe-level paired gains, including identity; no Monte Carlo or plus-one correction',
            'conditions':'Sign-flip p-values require independent sign exchangeability/symmetry of recipe gains under the null. A fixed LR grid does not establish that assumption.',
            'multiplicity':'Secondary metrics, schedule summaries and post-selection all-method tables are descriptive; no multiplicity correction or global success declaration is made.'},
        'definitions':{'gain':'Reference minus candidate MAE/timing error, or candidate minus reference accuracy/hit fraction; average equally across LR groups.',
            'ppl':'Literal abs(exp(predicted NLL-observed NLL)-1) <= .05; trajectory hit requires all 16 shared points.',
            'timing':'Largest adjacent loss decrease within steps 200–800; earliest ending step wins ties. Positive-drop and tie counts distinguish undefined transition interpretation.',
            'seed_ranking':'All unordered pairs within LR/schedule at the same query; true ties excluded and forecast ties earn half credit. Includes step 280 and endpoint. Recipe intervals are undefined if any group has no eligible pairs.'},
        'provenance':{**hashes,'target_sha256':target_hashes,'evaluator_sha256':digest(Path(__file__).read_bytes()),
            'shared_metric_helper_sha256':digest(Path(shared.__file__).read_bytes()),'model_refit_performed':False,'external_seal_or_prior_human_access_verified':False},
        'limitations':['The two-stage reader enforces its own data-access order; it cannot certify that confirmation labels were never accessed elsewhere.',
            'Selecting on screening data makes screening scores development results. The reserved six-rate comparison concerns one selected challenger, not the best confirmation result.',
            'Observed prefix ends at step 160 (20%); all methods are scored on the same 200–800-step grid. This is not a 5%-prefix claim.',
            'Forecast-fit provenance and external immutable sealing are separate audits. No model fitting or GPU operation is performed here.']}
    visual=[]
    for r in rows:
        visual.append({**{k:r[k] for k in ('run_id','lr','schedule','seed','loss')},
            'split':'screen' if r['lr'] in plan['screen_lrs'] else 'confirm',
            'predictions':{m:supplied[r['run_id'],m].tolist() for m in plan['methods']}})
    return report,csv_rows,visual


HTML=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'"><title>Meta-model screen and confirmation</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#19313b;font:14px/1.55 system-ui,sans-serif}main{max-width:1160px;margin:auto;padding:32px 24px}h1{font-size:clamp(30px,5vw,46px);line-height:1.13;letter-spacing:-.04em;margin:9px 0 15px}h2{font-size:20px;margin:0}.eyebrow{font-size:11px;letter-spacing:.12em;font-weight:750;color:#16756b;text-transform:uppercase}p{margin:9px 0}.note{color:#61747b;font-size:12px}.notice{border-left:3px solid #b58c51;background:#fff9ed;padding:13px 16px;color:#775b33;margin:20px 0}.panel{background:white;border:1px solid #dce5e2;border-radius:14px;padding:23px;margin:20px 0}.cards{display:grid;grid-template-columns:1fr 1fr;gap:13px;margin-top:15px}.card{background:#f6f8f7;border-radius:9px;padding:15px}.card strong{font-size:24px;display:block}.positive{color:#15766b}.negative{color:#9f5240}.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:17px 0}label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#61747b;min-width:0}select,button{font:inherit;padding:8px;min-height:38px;min-width:0;max-width:100%;border:1px solid #dce5e2;background:white;color:inherit;border-radius:8px}select{width:100%}button{cursor:pointer}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #b5a6e9;outline-offset:2px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:10px;border-bottom:1px solid #edf0ef;text-align:right;white-space:nowrap}th{font-size:10px;text-transform:uppercase;color:#61747b}td{font-size:12px}th:first-child,td:first-child{text-align:left}.method{border:0;background:transparent;padding:0;min-height:24px;text-align:left}.active{background:#f2eefb}svg{width:100%;height:auto;display:block}svg text{font-family:inherit;font-size:11px;fill:#61747b}.meta{font:11px/1.7 ui-monospace,monospace;overflow-wrap:anywhere;color:#61747b}.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12px}.swatch{display:inline-block;border-top:3px solid;width:22px;margin-right:5px;vertical-align:middle}.dashed{border-top-style:dashed}details{border-top:1px solid #dce5e2;padding-top:14px;margin-top:18px}summary{cursor:pointer;font-size:12px;font-weight:650}pre{font:11px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:260px;overflow:auto}@media(max-width:720px){.controls{grid-template-columns:1fr 1fr}.cards{grid-template-columns:1fr}.panel{padding:17px}}@media(max-width:400px){main{padding:20px 12px}.panel{padding:13px}td,th{padding:8px}}
</style></head><body><main><div class="eyebrow">Meta-model pilot · screen then confirm</div><h1>A choice made before confirmation.</h1><p>96 target runs · 12 fresh learning rates · 2 schedules · 4 seeds. Observe step 160, then forecast the same sixteen future measurements through step 800.</p><div class="notice"><strong>Two-stage analysis.</strong> The challenger is chosen using six screening rates and saved before this tool reads confirmation outcomes. All-method views after that choice remain descriptive; they cannot select a new winner.</div><section class="panel"><h2>Preselected comparisons</h2><p class="note" id="selection"></p><div class="cards" id="primary"></div><p class="note">Positive gain means lower trajectory MAE. Paired intervals group by LR. Exact sign-flip p-values rely on sign exchangeability under the null, an assumption this fixed recipe grid does not establish.</p></section><section class="panel"><h2>Descriptive method table</h2><p class="note">Screen scores are development results. All-rate and all-method confirmation tables are shown only after selection and are not an additional model-selection stage.</p><div class="controls"><label>Population<select id="split"><option value="all">All 12 rates · descriptive</option><option value="screen">Screen · 6 rates</option><option value="confirm">Confirmation · descriptive table</option></select></label><label>Schedule<select id="schedule"><option value="all">Both schedules</option><option value="flat">Flat</option><option value="cosine">Cosine</option></select></label><label>Selected forecast<select id="method"></select></label><label>Comparator<select id="reference"></select></label></div><div class="scroll"><table><thead><tr><th>Method</th><th>NLL MAE</th><th>Endpoint MAE</th><th>Drop timing MAE</th><th>Seed order @280</th><th>Seed order all</th><th>PPL endpoint ≤5%</th><th>PPL all 16 ≤5%</th></tr></thead><tbody id="scores"></tbody></table></div><p class="note">Exact hit counts use |exp(predicted loss − actual loss) − 1| ≤ 5%. A trajectory passes only if every shared future point passes. Seed ties in forecasts receive half credit; actual ties are excluded.</p></section><section class="panel"><h2>Inspect one saved forecast</h2><label style="margin:16px 0">Run within the selected population<select id="run"></select></label><div id="meta" class="meta"></div><svg id="chart" viewBox="0 0 1000 340" role="img" aria-label="Selected and reference forecasts versus actual losses"></svg><div class="legend" id="legend"></div><p id="prefix" class="note"></p><details><summary>Exact future values</summary><div class="scroll"><table><thead><tr><th>Step</th><th>Selected</th><th>Comparator</th><th>Actual</th></tr></thead><tbody id="queries"></tbody></table></div></details></section><section class="panel"><h2>Boundaries and provenance</h2><p class="note">No predictor is fitted here. The reader enforces selection before its own confirmation-file access; it does not establish that nobody viewed those outcomes elsewhere. More seeds or query points do not increase the number of independent recipe groups.</p><details><summary>Selection receipt, definitions and hashes</summary><pre id="receipt"></pre></details></section></main><script id="data" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),M=D.metrics,P=M.population,$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),f=n=>Number(n).toFixed(4),pct=x=>x===null?'Undefined':(100*x).toFixed(1)+'%',options=(id,v,label=x=>x)=>{$(id).innerHTML=v.map(x=>`<option value="${esc(x)}">${esc(label(x))}</option>`).join('')};options('method',P.methods);options('reference',P.methods);$('method').value=M.selection.selected_challenger;$('reference').value='frozen_20';$('selection').textContent=`Saved challenger: ${M.selection.selected_challenger}. Selection used screen trajectory MAE, with lexicographic ties. Receipt time: ${M.selection.saved_utc}.`;$('receipt').textContent=JSON.stringify({selection:M.selection,definitions:M.definitions,uncertainty:M.uncertainty,provenance:M.provenance,limitations:M.limitations},null,2);$('primary').innerHTML=Object.entries(M.prespecified_comparisons).map(([name,c])=>{const x=c.by_schedule.all.trajectory_mae;return `<div class="card"><span class="note">${name.startsWith('primary')?'Primary · 12 rates':'Reserved confirmation · 6 rates'}<br>${esc(c.candidate)} vs ${esc(c.reference)}</span><strong class="${x.mean_gain>=0?'positive':'negative'}">${x.mean_gain>0?'+':''}${f(x.mean_gain)} nats</strong><span class="note">Interval [${x.descriptive_95_interval.map(f).join(', ')}]<br>Exact two-sided sign-flip p = ${x.sign_flip.two_sided_p.toPrecision(4)}</span></div>`}).join('');
function table(){const scope=M.descriptive_scores[$('split').value],schedule=$('schedule').value;$('scores').innerHTML=P.methods.map(m=>{const s=scope[m][schedule],p=s.relative_perplexity_5pct;return `<tr class="${m===$('method').value?'active':''}"><td><button class="method" data-method="${esc(m)}">${esc(m)}${m===M.selection.selected_challenger?' · selected':''}</button></td><td>${f(s.trajectory_mae)}</td><td>${f(s.endpoint_mae)}</td><td>${s.timing.mae_steps.toFixed(1)} steps</td><td>${pct(s.seed_discrimination.at_280.accuracy)}</td><td>${pct(s.seed_discrimination.all_queries.accuracy)}</td><td>${p.endpoint_count}/${s.runs}</td><td>${p.trajectory_count}/${s.runs}</td></tr>`}).join('');document.querySelectorAll('[data-method]').forEach(e=>e.onclick=()=>{$('method').value=e.dataset.method;table();plot()})}
function runs(){const old=$('run').value,rows=D.rows.filter(r=>($('split').value==='all'||r.split===$('split').value)&&($('schedule').value==='all'||r.schedule===$('schedule').value));options('run',rows.map(r=>r.run_id),id=>{const r=rows.find(r=>r.run_id===id);return `${r.split} · LR ${r.lr.toPrecision(5)} · ${r.schedule} · seed ${r.seed}`});if(rows.some(r=>r.run_id===old))$('run').value=old;plot()}
function plot(){const r=D.rows.find(r=>r.run_id===$('run').value);if(!r)return;const m=$('method').value,b=$('reference').value,y=r.loss.slice(5),series=[{v:r.predictions[b],c:'#8c9ca5',dash:true},{v:r.predictions[m],c:'#6b51c9'},{v:y,c:'#19313b'}],values=series.flatMap(s=>s.v),lo=Math.min(...values),hi=Math.max(...values),pad=Math.max(.03,(hi-lo)*.15),w=Math.max(280,$('chart').getBoundingClientRect().width||1000),h=340,x=t=>48+(t-200)/600*(w-66),scale=v=>h-35-(v-lo+pad)/(hi-lo+2*pad)*(h-55);$('chart').setAttribute('viewBox',`0 0 ${w} ${h}`);let svg='';for(let i=0;i<5;i++){const v=lo-pad+(hi-lo+2*pad)*i/4;svg+=`<line x1="48" x2="${w-18}" y1="${scale(v)}" y2="${scale(v)}" stroke="#e7ecea"/><text x="40" y="${scale(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`}for(const t of [200,400,600,800])svg+=`<text x="${x(t)}" y="${h-10}" text-anchor="middle">${t}</text>`;for(const s of series)svg+=`<polyline fill="none" stroke="${s.c}" stroke-width="2.2" ${s.dash?'stroke-dasharray="6 5"':''} points="${s.v.map((v,i)=>x(P.scored_steps[i])+','+scale(v)).join(' ')}"/>`;$('chart').innerHTML=svg;$('legend').innerHTML=`<span><i class="swatch" style="color:#6b51c9"></i>${esc(m)}</span><span><i class="swatch dashed" style="color:#8c9ca5"></i>${esc(b)}</span><span><i class="swatch" style="color:#19313b"></i>Actual</span>`;$('meta').textContent=`${r.run_id} · ${r.split} · cutoff 160 (20%) · ${r.schedule} · seed ${r.seed}`;$('prefix').textContent='Visible scalar prefix: '+r.loss.slice(0,5).map((v,i)=>`${i*40}: ${f(v)}`).join(' · ');$('queries').innerHTML=P.scored_steps.map((t,i)=>`<tr><td>${t}</td><td>${f(r.predictions[m][i])}</td><td>${f(r.predictions[b][i])}</td><td>${f(y[i])}</td></tr>`).join('')}
for(const id of ['split','schedule'])$(id).onchange=()=>{table();runs()};$('method').onchange=()=>{table();plot()};for(const id of ['run','reference'])$(id).onchange=plot;window.addEventListener('resize',plot);table();runs();
</script></body></html>'''


def report(root,dest):
    dest=Path(dest);paths=[dest/name for name in ('metrics.json','scores.csv','replay.html')]
    check(not any(p.exists() for p in paths),'Reports already exist; use a fresh destination')
    metrics,scores,rows=evaluate(root,dest)
    csv_stream=io.StringIO(newline='');writer=csv.DictWriter(csv_stream,fieldnames=list(scores[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(scores)
    encoded=json.dumps({'metrics':metrics,'rows':rows},separators=(',',':'),allow_nan=False)
    encoded=encoded.replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    contents=[json.dumps(metrics,indent=2,sort_keys=True,allow_nan=False)+'\n',csv_stream.getvalue(),HTML.replace('__DATA__',encoded)]
    for path,content in zip(paths,contents):
        with path.open('x',encoding='utf-8',newline='\n') as stream:stream.write(content)
    return {'status':'reported','selected_challenger':metrics['selection']['selected_challenger'],'runs':96,
            'outputs':{p.name:str(p) for p in paths}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('dest',type=Path)
    parser.add_argument('--stage',choices=('select','report'),default='report');args=parser.parse_args(argv)
    try:print(json.dumps(select(args.root,args.dest) if args.stage=='select' else report(args.root,args.dest),allow_nan=False))
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
        print(json.dumps({'status':'failed','error':str(exc)}));return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
