"""Fixed-primary and GRU-selected hybrid forecasts on a 1,600-step transfer panel.

Select: python -m scripts.hybrid_results ROOT DEST --stage select
Report: python -m scripts.hybrid_results ROOT DEST [--stage report]
Selection opens only GRU outcome files and saves an immutable selection.json.
Reporting verifies that receipt before reading any LSTM or TCN outcome.
No fitting, checkpoint loading, GPU work or external requests are performed.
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

RATES=(.000373,.000513,.000769,.001093,.001617,.002243)
ARCHITECTURES=('gru','lstm','tcn')
BASELINES=('recipe_1600','frozen_20','pca')
PRIMARY='hybrid_primary'
STEPS=np.arange(400,1601,80)
LATE=STEPS>800
SCOPES=('gru','lstm','tcn','unseen','all')
META_FIELDS={'architecture','cell','steps','lr','wd','seed','schedule','run_id'}


def digest(raw):return hashlib.sha256(raw).hexdigest()


def vector(value,n,name,nonnegative=False):
    check(isinstance(value,list) and len(value)==n and all(number(v) for v in value),f'{name} requires {n} finite values')
    result=np.array(value,dtype=float)
    check(not nonnegative or (result>=0).all(),f'Negative observed {name}')
    return result


def load_contract(root):
    root=Path(root);plan_bytes=(root/'plan.json').read_bytes();plan=loads(plan_bytes.decode())
    check(isinstance(plan,dict) and {'methods','targets'}<=set(plan),'Plan requires methods and target metadata')
    methods=plan['methods']
    check(isinstance(methods,list) and methods and all(isinstance(m,str) and m for m in methods)
          and len(methods)==len(set(methods)) and {PRIMARY,'recipe_800',*BASELINES}<=set(methods),'Invalid methods or missing fixed baselines')
    targets=plan['targets'];check(isinstance(targets,list) and len(targets)==72,'Expected 72 planned targets')
    seen=set();groups=defaultdict(list)
    for r in targets:
        check(isinstance(r,dict) and META_FIELDS<=set(r) and not {'loss','future','prediction'}.intersection(r),'Plan metadata must not contain outcomes')
        rid=r['run_id']
        check(isinstance(rid,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',rid) and rid not in seen,'Unsafe or duplicate target ID')
        seen.add(rid)
        check(r['architecture'] in ARCHITECTURES and r['cell']==r['architecture'] and r['schedule'] in ('flat','cosine'),'Invalid architecture/cell/schedule')
        check(type(r['steps']) is int and r['steps']==1600 and number(r['lr']) and r['lr'] in RATES
              and number(r['wd']) and r['wd']==.075 and type(r['seed']) is int and r['seed']>=0,'Changed horizon, LR, WD or seed contract')
        groups[r['lr'],r['architecture'],r['schedule']].append(r)
    check(set(groups)==set(itertools.product(RATES,ARCHITECTURES,('flat','cosine'))),'Incomplete target grid')
    for rate in RATES:
        seed_set=None
        for architecture,schedule in itertools.product(ARCHITECTURES,('flat','cosine')):
            group=groups[rate,architecture,schedule];seeds={r['seed'] for r in group}
            check(len(group)==2 and len(seeds)==2,'Each LR/architecture/schedule needs two distinct seeds')
            check(seed_set is None or seeds==seed_set,'Matched seeds differ across architectures or schedules')
            seed_set=seeds
    targets=sorted(targets,key=lambda r:(ARCHITECTURES.index(r['architecture']),r['lr'],r['schedule'],r['seed'],r['run_id']))
    prediction_bytes=(root/'predictions.jsonl').read_bytes();supplied={}
    for line in prediction_bytes.decode().splitlines():
        if not line.strip():continue
        p=loads(line)
        check(isinstance(p,dict) and set(p)=={'run_id','method','cutoff','prediction'} and p['run_id'] in seen
              and p['method'] in methods and type(p['cutoff']) is int and p['cutoff']==320,'Invalid prediction binding or cutoff')
        key=p['run_id'],p['method'];check(key not in supplied,'Duplicate prediction')
        supplied[key]=vector(p['prediction'],16,'prediction')
    check(set(supplied)==set(itertools.product(seen,methods)),'Incomplete run/method prediction grid')
    return plan,targets,supplied,{'plan_sha256':digest(plan_bytes),'predictions_sha256':digest(prediction_bytes)}


def read_targets(root,bindings):
    rows=[];hashes={}
    for binding in bindings:
        path=Path(root)/'targets'/(binding['run_id']+'.json');raw=path.read_bytes();r=loads(raw.decode())
        check(isinstance(r,dict) and all(k in r and type(r[k]) is type(v) and r[k]==v for k,v in binding.items()),'Target metadata differs from plan')
        check(r.get('status')=='completed','Noncompleted target cannot be silently excluded')
        vector(r.get('loss'),21,'target loss',True)
        rows.append(r);hashes[binding['run_id']]=digest(raw)
    return rows,hashes


def score(prediction,truth):
    prediction,truth=np.asarray(prediction,dtype=float),np.asarray(truth,dtype=float)
    check(truth.ndim==2 and truth.shape[0]>0 and truth.shape[1]==16 and prediction.shape==truth.shape,'Scores require aligned nonempty sixteen-query arrays')
    delta=prediction-truth;check(np.isfinite(delta).all(),'Invalid forecast error array')
    hits=(delta>=np.log1p(-.05))&(delta<=np.log1p(.05))
    return {'runs':len(truth),'trajectory_mae':float(abs(delta).mean()),'late_mae':float(abs(delta[:,LATE]).mean()),
        'endpoint_mae':float(abs(delta[:,-1]).mean()),'per_query_mae':abs(delta).mean(axis=0).tolist(),
        'per_query_bias':delta.mean(axis=0).tolist(),'actual_endpoint_mean':float(truth[:,-1].mean()),
        'predicted_endpoint_mean':float(prediction[:,-1].mean()),'negative_prediction_count':int((prediction<0).sum()),
        'relative_perplexity_5pct':{'endpoint_count':int(hits[:,-1].sum()),'endpoint_fraction':float(hits[:,-1].mean()),
            'trajectory_count':int(hits.all(axis=1).sum()),'trajectory_fraction':float(hits.all(axis=1).mean()),
            'late_count':int(hits[:,LATE].all(axis=1).sum()),'late_fraction':float(hits[:,LATE].all(axis=1).mean()),
            'point_count':int(hits.sum()),'point_denominator':int(hits.size),'point_fraction':float(hits.mean())}}


def in_scope(row,scope):
    return scope=='all' or (row['architecture'] in ('lstm','tcn') if scope=='unseen' else row['architecture']==scope)


def summarize(rows,supplied,methods):
    result={}
    for method in methods:
        result[method]={}
        for schedule in ('all','flat','cosine'):
            group=[r for r in rows if schedule=='all' or r['schedule']==schedule]
            y=np.array([r['loss'][5:] for r in group]);pred=np.array([supplied[r['run_id'],method] for r in group])
            result[method][schedule]=score(pred,y)
    return result


def selection_payload(root):
    plan,targets,supplied,hashes=load_contract(root)
    gru=[r for r in targets if r['architecture']=='gru']
    rows,gru_hashes=read_targets(root,gru)  # Never opens an LSTM or TCN outcome.
    scores=summarize(rows,supplied,plan['methods'])
    eligible=sorted(m for m in plan['methods'] if m.startswith('hybrid_'))
    selected=min(eligible,key=lambda m:(scores[m]['all']['trajectory_mae'],m))
    return {'schema_version':1,'fixed_primary':PRIMARY,'selected_hybrid':selected,'selected_equals_primary':selected==PRIMARY,
        'eligible_hybrids':eligible,'selection_runs':24,'selection_rate_groups':6,
        'selection_rule':'Lowest target-GRU trajectory MAE on steps 400:1600:80; exact numeric ties resolved lexicographically.',
        'gru_scores':scores,**hashes,'gru_target_sha256':gru_hashes,'evaluator_sha256':digest(Path(__file__).read_bytes())}


def select(root,dest):
    path=Path(dest)/'selection.json';check(not path.exists(),'Selection already exists; immutable receipt cannot be overwritten')
    receipt=selection_payload(root);receipt['saved_utc']=datetime.now(timezone.utc).isoformat()
    encoded=json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as stream:stream.write(encoded)
    return {'status':'selected','fixed_primary':PRIMARY,'selected_hybrid':receipt['selected_hybrid'],
            'selection':str(path),'gru_targets_opened':24,'lstm_or_tcn_targets_opened':0}


@lru_cache(maxsize=1)
def bootstrap_indices():return np.array(list(itertools.product(range(6),repeat=6)),dtype=np.int8)


def paired_interval(gains):
    values=np.asarray(gains,dtype=float);check(values.shape==(6,) and np.isfinite(values).all(),'Expected six finite paired rate gains')
    samples=bootstrap_indices()
    return {'mean_gain':float(values.mean()),'per_rate_gain':values.tolist(),
            'descriptive_95_interval':np.quantile(values[samples].mean(axis=1),[.025,.975]).tolist(),
            'rate_wins':int((values>0).sum()),'rate_ties':int((values==0).sum()),'rate_losses':int((values<0).sum()),
            'recipe_groups':6,'bootstrap_resamples':len(samples)}


def compare(rows,supplied,candidate,reference,scopes):
    result={'candidate':candidate,'reference':reference,'rates':list(RATES),'by_scope':{}}
    for scope in scopes:
        by_schedule={}
        for schedule in ('all','flat','cosine'):
            gains=defaultdict(list)
            for rate in RATES:
                group=[r for r in rows if r['lr']==rate and in_scope(r,scope) and (schedule=='all' or r['schedule']==schedule)]
                truth=np.array([r['loss'][5:] for r in group])
                a=score(np.array([supplied[r['run_id'],candidate] for r in group]),truth)
                b=score(np.array([supplied[r['run_id'],reference] for r in group]),truth)
                for metric in ('trajectory_mae','late_mae','endpoint_mae'):gains[metric].append(b[metric]-a[metric])
                for window in ('endpoint','trajectory','late'):
                    gains[window+'_ppl_5pct_fraction'].append(a['relative_perplexity_5pct'][window+'_fraction']-b['relative_perplexity_5pct'][window+'_fraction'])
            by_schedule[schedule]={key:paired_interval(values) for key,values in gains.items()}
        result['by_scope'][scope]={'by_schedule':by_schedule}
    return result


def evaluate(root,dest):
    root,dest=Path(root),Path(dest);path=dest/'selection.json'
    check(path.is_file(),'Run --stage select first; unseen outcomes require a saved GRU selection receipt')
    raw=path.read_bytes();receipt=loads(raw.decode());expected=selection_payload(root)
    check(set(receipt)==set(expected)|{'saved_utc'} and {k:v for k,v in receipt.items() if k!='saved_utc'}==expected,
          'Selection receipt, GRU inputs or scoring code changed')
    when=datetime.fromisoformat(receipt['saved_utc'].replace('Z','+00:00'));check(when.utcoffset() is not None,'Selection timestamp lacks timezone')
    plan,targets,supplied,hashes=load_contract(root)
    check(all(receipt[k]==v for k,v in hashes.items()),'Plan or predictions changed after selection verification')
    check({p.stem for p in (root/'targets').glob('*.json')}=={r['run_id'] for r in targets},'Incomplete or unexpected target outcome files')
    gru,gru_hashes=read_targets(root,[r for r in targets if r['architecture']=='gru'])
    check(gru_hashes==receipt['gru_target_sha256'],'GRU outcomes changed after selection verification')
    unseen,unseen_hashes=read_targets(root,[r for r in targets if r['architecture'] in ('lstm','tcn')])
    rows=gru+unseen;chosen=receipt['selected_hybrid']
    primary={ref:compare(rows,supplied,PRIMARY,ref,('gru','lstm','tcn','unseen')) for ref in BASELINES}
    exploratory={ref:compare(rows,supplied,chosen,ref,('lstm','tcn','unseen')) for ref in (*BASELINES,PRIMARY)}
    descriptive={scope:summarize([r for r in rows if in_scope(r,scope)],supplied,plan['methods']) for scope in SCOPES}
    csv_rows=[]
    for r in rows:
        truth=np.array(r['loss'][5:])
        for method in plan['methods']:
            prediction=supplied[r['run_id'],method];delta=prediction-truth
            hits=(delta>=np.log1p(-.05))&(delta<=np.log1p(.05))
            csv_rows.append({'run_id':r['run_id'],'architecture':r['architecture'],'lr':r['lr'],'schedule':r['schedule'],'seed':r['seed'],
                'partition':'gru_selection' if r['architecture']=='gru' else 'unseen_architecture','method':method,'cutoff':320,
                'is_fixed_primary':int(method==PRIMARY),'is_gru_selected_hybrid':int(method==chosen),
                'trajectory_mae':float(abs(delta).mean()),'late_mae':float(abs(delta[LATE]).mean()),'endpoint_mae':float(abs(delta[-1])),
                'endpoint_ppl_5pct_hit':int(hits[-1]),'trajectory_ppl_5pct_hit':int(hits.all()),'late_ppl_5pct_hit':int(hits[LATE].all()),
                'predicted_endpoint':float(prediction[-1]),'actual_endpoint':float(truth[-1])})
    metrics={'schema_version':1,'population':{'target_runs':72,'target_rate_groups':6,'target_lrs':list(RATES),
        'architectures':list(ARCHITECTURES),'unseen_architectures':['lstm','tcn'],'runs_per_architecture':24,
        'schedules':['flat','cosine'],'matched_seeds_per_rate':2,'cutoff':320,'horizon':1600,'methods':plan['methods'],
        'target_steps':list(range(0,1601,80)),'query_steps':STEPS.tolist(),'late_query_steps':STEPS[LATE].tolist(),
        'development_runs_declared_by_design':16,'development_collection_and_fitting_audited_here':False},
        'selection':{'fixed_primary':PRIMARY,'selected_hybrid':chosen,'selected_equals_primary':chosen==PRIMARY,
            'eligible_hybrids':receipt['eligible_hybrids'],'rule':receipt['selection_rule'],'saved_utc':receipt['saved_utc'],
            'receipt_sha256':digest(raw),'gru_trajectory_mae':{m:receipt['gru_scores'][m]['all']['trajectory_mae'] for m in plan['methods']},
            'unseen_outcomes_read_only_after_saved_receipt_verification':True},
        'primary_comparisons':primary,'exploratory_selected_comparisons':exploratory,'methods_by_scope':descriptive,
        'uncertainty':{'unit':'LR group, retaining both architectures/schedules/seeds whenever combined',
            'method':'Exact enumeration of all 6^6 paired LR-bootstrap resamples; percentile interval','resamples':46656,
            'interpretation':'Descriptive intervals for six fixed rates; no independent-architecture population guarantee or multiplicity correction.'},
        'definitions':{'trajectory':'Mean absolute NLL error on all 16 queries, steps 400–1600.',
            'late':'Mean absolute NLL error strictly after step 800: ten points at 880–1600. Step 800 is excluded.',
            'ppl':'Literal abs(exp(predicted NLL - observed NLL)-1) <= .05; trajectory hit requires all 16 points, late hit all ten late points.',
            'weighting':'Equal LR groups, architectures, schedules and seeds. The complete grid makes pooled means equal these weights. Unseen combined gives LSTM and TCN one half each.',
            'gain':'Reference minus candidate MAE; candidate minus reference hit fraction. A rate win is a positive paired rate-level gain.',
            'selection':'Only target GRUs select one hybrid_*; hybrid_primary is eligible but remains the fixed primary regardless of the selected name.'},
        'provenance':{**hashes,'target_sha256':{**gru_hashes,**unseen_hashes},'evaluator_sha256':digest(Path(__file__).read_bytes()),
            'external_sealing_verified':False,'model_fitting_performed':False},
        'limitations':['The fixed primary is never replaced by the GRU-selected hybrid. Selected-method contrasts on unseen architectures are separate exploratory results.',
            'GRU selection and unseen architectures share LR groups and nominal seeds. This is architecture-held-out evaluation, not selection on independently held-out recipes.',
            'All-method LSTM/TCN tables are descriptive after selection. They cannot choose another challenger.',
            'The two-stage reader enforces its own file-access order; it cannot establish that nobody inspected unseen outcomes elsewhere.',
            'Development donor budgets, forecast sealing, model-fitting provenance and actual tensor parameter counts require separate audits. No development run or checkpoint is loaded here.']}
    visual=[]
    for r in rows:
        visual.append({**{k:r[k] for k in sorted(META_FIELDS)},'loss':r['loss'],
                       'predictions':{m:supplied[r['run_id'],m].tolist() for m in plan['methods']}})
    return metrics,csv_rows,visual


HTML=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'"><title>Hybrid forecasts · long-horizon architecture transfer</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#19313b;font:14px/1.55 system-ui,sans-serif}main{max-width:1220px;margin:auto;padding:32px 24px}h1{font-size:clamp(30px,5vw,48px);line-height:1.12;letter-spacing:-.04em;margin:9px 0 15px}h2{font-size:20px;margin:0}.eyebrow{font-size:11px;letter-spacing:.12em;font-weight:750;color:#14766b;text-transform:uppercase}p{margin:9px 0}.note{font-size:12px;color:#61747b}.notice{border-left:3px solid #b58c51;background:#fff9ed;color:#775b33;padding:13px 16px;margin:20px 0}.panel{background:white;border:1px solid #dce5e2;border-radius:14px;padding:23px;margin:20px 0}.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:17px 0}label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#61747b;min-width:0}select,button{font:inherit;min-height:38px;min-width:0;max-width:100%;padding:8px;background:white;color:inherit;border:1px solid #dce5e2;border-radius:8px}select{width:100%}button{cursor:pointer}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #b6a6e9;outline-offset:2px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:10px;text-align:right;border-bottom:1px solid #edf0ef;white-space:nowrap}th{font-size:10px;text-transform:uppercase;color:#61747b}td{font-size:12px}th:first-child,td:first-child{text-align:left}.active{background:#f2eefb}.method{border:0;background:transparent;padding:0;min-height:24px;text-align:left}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0}.card{background:#f6f8f7;border-radius:9px;padding:15px}.card strong{display:block;font-size:24px}.positive{color:#14766b}.negative{color:#a15243}.pill{display:inline-block;padding:4px 8px;border-radius:18px;background:#eaf4ee;color:#24674f;font-size:11px}.meta{font:11px/1.7 ui-monospace,monospace;overflow-wrap:anywhere;color:#61747b}svg{width:100%;height:auto;display:block}svg text{font-family:inherit;font-size:11px;fill:#61747b}.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12px}.swatch{display:inline-block;width:22px;border-top:3px solid;vertical-align:middle;margin-right:5px}.dashed{border-top-style:dashed}details{margin-top:18px;border-top:1px solid #dce5e2;padding-top:14px}summary{cursor:pointer;font-size:12px;font-weight:650}pre{font:11px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:280px;overflow:auto}@media(max-width:800px){.controls{grid-template-columns:1fr 1fr}.cards{grid-template-columns:1fr}.panel{padding:17px}}@media(max-width:400px){main{padding:22px 12px}.panel{padding:13px}th,td{padding:8px}}
</style></head><body><main><div class="eyebrow">Hybrid forecasting · 1,600-step transfer</div><h1>Further in time. Across architectures.</h1><p>72 target runs · 6 fresh learning rates · GRU, LSTM and TCN. Each forecast observes step 320, then predicts sixteen shared queries through step 1,600.</p><div class="notice"><strong>Two distinct comparisons.</strong> <b>hybrid_primary</b> remains the fixed primary. One exploratory hybrid is selected on GRU outcomes, saved, and evaluated on LSTM/TCN. Six rate groups—not the number of runs—define the uncertainty calculation.</div><section class="panel"><h2>The fixed primary</h2><p class="note">Gains below always compare hybrid_primary with the three named baselines. Positive values mean reduced NLL MAE.</p><div class="controls"><label>Architecture population<select id="scope"></select></label><label>Schedule<select id="schedule"><option value="all">Both schedules</option><option value="flat">Flat</option><option value="cosine">Cosine</option></select></label><label>Selected plot method<select id="method"></select></label><label>Plot comparator<select id="reference"></select></label></div><div id="primaryCards" class="cards"></div><p class="note">Late MAE uses steps 880–1,600, strictly after the old 800-step horizon. Intervals enumerate all 46,656 paired LR-bootstrap resamples. The combined unseen population gives LSTM and TCN equal weight.</p><div class="scroll"><table><thead><tr><th>Primary comparison</th><th>Curve gain</th><th>Late gain</th><th>Endpoint gain</th><th>Rate wins / ties / losses</th></tr></thead><tbody id="primaryTable"></tbody></table></div></section><section class="panel"><h2>The separate GRU-selected hybrid</h2><p class="note" id="selection"></p><div class="scroll"><table><thead><tr><th>Unseen comparison</th><th>Curve gain</th><th>Descriptive interval</th><th>Late gain</th><th>Endpoint gain</th></tr></thead><tbody id="selectedTable"></tbody></table></div><p class="note">This selection shares the same rate groups with the unseen architectures; it is not a held-out-recipe selection experiment. Changing the plot method never changes either reported candidate.</p></section><section class="panel"><h2>All methods · descriptive</h2><div class="scroll"><table><thead><tr><th>Method</th><th>Curve MAE</th><th>Late MAE</th><th>Endpoint MAE</th><th>PPL endpoint ≤5%</th><th>PPL all 16 ≤5%</th><th>PPL late ≤5%</th></tr></thead><tbody id="methods"></tbody></table></div><p class="note">PPL hits use |exp(predicted NLL − observed NLL) − 1| ≤ 5%. A curve hit requires every query to pass. All-method unseen results are descriptive after selection.</p></section><section class="panel"><h2>Inspect a saved forecast</h2><label style="margin:16px 0">Run within the selected population<select id="run"></select></label><div id="meta" class="meta"></div><svg id="chart" viewBox="0 0 1000 340" role="img" aria-label="Actual and predicted validation losses beyond the fixed prefix"></svg><div id="legend" class="legend"></div><p class="note" id="prefix"></p><details><summary>Exact future measurements</summary><div class="scroll"><table><thead><tr><th>Step</th><th>Selected</th><th>Comparator</th><th>Actual</th></tr></thead><tbody id="queries"></tbody></table></div></details></section><section class="panel"><h2>Evidence boundaries</h2><p class="note">The visible prefix is 20%, not 5%. The target grid holds out two architectures from GRU-based selection, while keeping the rates and nominal seed pairing shared. This reader checks its own selection-before-unseen-access order; external sealing and development-fit provenance require separate audits. No predictor is fitted here.</p><details><summary>Selection receipt, definitions and hashes</summary><pre id="receipt"></pre></details></section></main><script id="data" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),M=D.metrics,P=M.population,$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),f=n=>Number(n).toFixed(4),options=(id,values,label=x=>x)=>{$(id).innerHTML=values.map(v=>`<option value="${esc(v)}">${esc(label(v))}</option>`).join('')};options('scope',['unseen','gru','lstm','tcn'],x=>x==='unseen'?'LSTM + TCN · equal weight':x.toUpperCase());options('method',P.methods);options('reference',P.methods);$('method').value='hybrid_primary';$('reference').value='recipe_1600';$('selection').textContent=`GRU-only choice: ${M.selection.selected_hybrid}. Fixed primary: ${M.selection.fixed_primary}. Saved ${M.selection.saved_utc}. ${M.selection.selected_equals_primary?'The selector chose the fixed primary itself.':'The exploratory choice does not replace the primary.'}`;$('receipt').textContent=JSON.stringify({selection:M.selection,definitions:M.definitions,uncertainty:M.uncertainty,provenance:M.provenance,limitations:M.limitations},null,2);
function tables(){const scope=$('scope').value,schedule=$('schedule').value;const comparisons=Object.values(M.primary_comparisons);$('primaryCards').innerHTML=comparisons.map(c=>{const g=c.by_scope[scope].by_schedule[schedule].trajectory_mae;return `<div class="card"><span class="note">hybrid_primary vs ${esc(c.reference)}</span><strong class="${g.mean_gain>=0?'positive':'negative'}">${g.mean_gain>0?'+':''}${f(g.mean_gain)}</strong><span class="note">Curve MAE gain · [${g.descriptive_95_interval.map(f).join(', ')}]</span></div>`}).join('');$('primaryTable').innerHTML=comparisons.map(c=>{const g=c.by_scope[scope].by_schedule[schedule],x=g.trajectory_mae;return `<tr><td>vs ${esc(c.reference)}</td><td>${f(x.mean_gain)}</td><td>${f(g.late_mae.mean_gain)}</td><td>${f(g.endpoint_mae.mean_gain)}</td><td>${x.rate_wins} / ${x.rate_ties} / ${x.rate_losses}</td></tr>`}).join('');const selectedScope=scope==='gru'?'unseen':scope;$('selectedTable').innerHTML=Object.values(M.exploratory_selected_comparisons).map(c=>{const g=c.by_scope[selectedScope].by_schedule[schedule];return `<tr><td>${esc(selectedScope)} · ${esc(c.candidate)} vs ${esc(c.reference)}</td><td>${f(g.trajectory_mae.mean_gain)}</td><td>[${g.trajectory_mae.descriptive_95_interval.map(f).join(', ')}]</td><td>${f(g.late_mae.mean_gain)}</td><td>${f(g.endpoint_mae.mean_gain)}</td></tr>`}).join('');$('methods').innerHTML=P.methods.map(m=>{const x=M.methods_by_scope[scope][m][schedule],p=x.relative_perplexity_5pct;return `<tr class="${m===$('method').value?'active':''}"><td><button class="method" data-method="${esc(m)}">${esc(m)}</button></td><td>${f(x.trajectory_mae)}</td><td>${f(x.late_mae)}</td><td>${f(x.endpoint_mae)}</td><td>${p.endpoint_count}/${x.runs}</td><td>${p.trajectory_count}/${x.runs}</td><td>${p.late_count}/${x.runs}</td></tr>`}).join('');document.querySelectorAll('[data-method]').forEach(e=>e.onclick=()=>{$('method').value=e.dataset.method;tables();plot()})}
function included(r){const s=$('scope').value;return (s==='unseen'?['lstm','tcn'].includes(r.architecture):r.architecture===s)&&($('schedule').value==='all'||r.schedule===$('schedule').value)}
function runs(){const old=$('run').value,rows=D.rows.filter(included);options('run',rows.map(r=>r.run_id),id=>{const r=rows.find(r=>r.run_id===id);return `${r.architecture.toUpperCase()} · LR ${r.lr.toPrecision(5)} · ${r.schedule} · seed ${r.seed}`});if(rows.some(r=>r.run_id===old))$('run').value=old;plot()}
function plot(){const r=D.rows.find(r=>r.run_id===$('run').value);if(!r)return;const m=$('method').value,b=$('reference').value,truth=r.loss.slice(5),series=[{v:r.predictions[b],c:'#8c9ca5',dash:true},{v:r.predictions[m],c:'#6b51c9'},{v:truth,c:'#19313b'}],values=series.flatMap(s=>s.v),lo=Math.min(...values),hi=Math.max(...values),pad=Math.max(.03,(hi-lo)*.15),w=Math.max(280,$('chart').getBoundingClientRect().width||1000),h=340,x=t=>48+(t-400)/1200*(w-66),y=v=>h-35-(v-lo+pad)/(hi-lo+2*pad)*(h-55);$('chart').setAttribute('viewBox',`0 0 ${w} ${h}`);let svg=`<rect x="${x(800)}" y="15" width="${w-18-x(800)}" height="${h-50}" fill="#f7f5fc"/>`;for(let i=0;i<5;i++){const v=lo-pad+(hi-lo+2*pad)*i/4;svg+=`<line x1="48" x2="${w-18}" y1="${y(v)}" y2="${y(v)}" stroke="#e7ecea"/><text x="40" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`}for(const t of [400,800,1200,1600])svg+=`<text x="${x(t)}" y="${h-10}" text-anchor="middle">${t}</text>`;for(const s of series)svg+=`<polyline fill="none" stroke="${s.c}" stroke-width="2.2" ${s.dash?'stroke-dasharray="6 5"':''} points="${s.v.map((v,i)=>x(P.query_steps[i])+','+y(v)).join(' ')}"/>`;$('chart').innerHTML=svg;$('legend').innerHTML=`<span><i class="swatch" style="color:#6b51c9"></i>${esc(m)}</span><span><i class="swatch dashed" style="color:#8c9ca5"></i>${esc(b)}</span><span><i class="swatch" style="color:#19313b"></i>Actual</span><span>Shaded: after step 800</span>`;$('meta').textContent=`${r.run_id} · ${r.architecture} · cutoff 320 / 1600 · ${r.schedule} · seed ${r.seed}`;$('prefix').textContent='Visible scalar prefix: '+r.loss.slice(0,5).map((v,i)=>`${80*i}: ${f(v)}`).join(' · ');$('queries').innerHTML=P.query_steps.map((t,i)=>`<tr><td>${t}</td><td>${f(r.predictions[m][i])}</td><td>${f(r.predictions[b][i])}</td><td>${f(truth[i])}</td></tr>`).join('')}
for(const id of ['scope','schedule'])$(id).onchange=()=>{tables();runs()};$('method').onchange=()=>{tables();plot()};for(const id of ['run','reference'])$(id).onchange=plot;window.addEventListener('resize',plot);tables();runs();
</script></body></html>'''


def report(root,dest):
    dest=Path(dest);paths=[dest/name for name in ('metrics.json','scores.csv','replay.html')]
    check(not any(p.exists() for p in paths),'Reports already exist; use a fresh destination')
    metrics,scores,rows=evaluate(root,dest)
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(scores[0]),lineterminator='\n');writer.writeheader();writer.writerows(scores)
    payload=json.dumps({'metrics':metrics,'rows':rows},separators=(',',':'),allow_nan=False)
    payload=payload.replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    contents=[json.dumps(metrics,indent=2,sort_keys=True,allow_nan=False)+'\n',stream.getvalue(),HTML.replace('__DATA__',payload)]
    for path,content in zip(paths,contents):
        with path.open('x',encoding='utf-8',newline='\n') as output:output.write(content)
    return {'status':'reported','fixed_primary':PRIMARY,'selected_hybrid':metrics['selection']['selected_hybrid'],
            'target_runs':72,'outputs':{p.name:str(p) for p in paths}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('dest',type=Path)
    parser.add_argument('--stage',choices=('select','report'),default='report');args=parser.parse_args(argv)
    try:print(json.dumps(select(args.root,args.dest) if args.stage=='select' else report(args.root,args.dest),allow_nan=False))
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
        print(json.dumps({'status':'failed','error':str(exc)}));return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
