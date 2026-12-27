"""Audit and score the fresh 3,200-step follow-up, plus separate donor forecasts.

python -m scripts.double_results ROOT LONG REPORT FRESH_DEST
Hashes checkpoints without loading tensors. Live forecasts replay from the
original frozen fit; few_* forecasts are retrospective and use only the two
fixed extreme-LR 1,600-step donor groups within the same architecture.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np

from scripts import hybrid_results as shared
from scripts.verify_architecture_study import Audit, digest, exact, read, require, timestamp, number
from scripts.verify_meta import check_data, check_sources
from scripts.verify_transition import check_state
from tdmodel.hybrid_engine import SPECS

REPO = Path(__file__).resolve().parents[1]
RATES = (.000413, .000853, .001431, .002103)
ARCHITECTURES = ('gru','lstm','tcn')
GRID = list(range(0,3201,160))
STEPS = GRID[5:]
BASELINES = ('frozen_20','pca','recipe_1600','reference_decay')
TOLERANCE = 1e-8


def design():
    return [dict(run_id=f'x{j}-{arch}-{schedule}',architecture=arch,cell=arch,seed=159000+j,
                 lr=lr,wd=.075,schedule=schedule,steps=3200)
            for j,lr in enumerate(RATES) for arch in ARCHITECTURES for schedule in ('flat','cosine')]


def visible(row):
    return {k:row[k][:5] if k=='loss' else row[k] for k in ('architecture','lr','schedule','loss','state')}


def check_config(row):
    cfg,arch = row['config'],row['architecture']
    require(cfg['device']=='cuda' and cfg['precision']=='float32' and cfg['threads']==2
            and type(cfg['seed']) is int and cfg['seed']==row['seed'],'Wrong runtime configuration')
    require(exact(cfg['model'],dict(width=SPECS[arch]['width'],layers=4,heads=4,context_length=64,dropout=.1)),'Wrong model configuration')
    require(exact(cfg['metadata'],dict(architecture=arch,schedule=row['schedule'])),'Wrong architecture metadata')
    require(exact(cfg['optimizer'],dict(learning_rate=row['lr'],weight_decay=.075,betas=[.9,.95],clip_norm=1.)),'Wrong optimizer')
    require(exact(cfg['training'],dict(steps=3200,warmup_steps=160,batch_size=8,eval_every=3200,
                eval_batches=4,final_lr_ratio=1. if row['schedule']=='flat' else .1)),'Wrong doubled schedule')
    require(cfg['data']['kind']=='text' and cfg['data']['name']=='wikitext-2-raw-v1','Wrong dataset')


def check_measurements(row):
    shared.vector(row['loss'],21,'doubled loss',True)
    require(isinstance(row['state'],list) and len(row['state'])==4,'Wrong state grid')
    for state in row['state']:
        check_state(state)
    require(isinstance(row['telemetry'],list) and len(row['telemetry'])==20,'Wrong telemetry grid')
    for i,entry in enumerate(row['telemetry'],1):
        require(set(entry)=={'step','train_loss','gradient_norm','weight_norm','learning_rate'}
                and type(entry['step']) is int and entry['step']==160*i
                and all(number(v) and v>=0 for v in entry.values()),'Invalid telemetry')
        factor=1. if row['schedule']=='flat' else .1+.9*(1+math.cos(math.pi*(160*i-160)/3040))/2
        require(abs(entry['learning_rate']-row['lr']*factor)<=1e-15,'Wrong learning-rate trace')
        if i<=4:
            require(entry['gradient_norm']==row['state'][i-1]['grad_preclip_global_norm'],'State/telemetry mismatch')


def score(prediction,truth):
    # The 16 positions and strict halfway window match after doubling all steps.
    require(np.array_equal(np.array(STEPS)>1600,shared.LATE),'Scoring window mismatch')
    result=shared.score(prediction,truth)
    return {k:v for k,v in result.items() if k not in ('per_query_mae','per_query_bias')}


def paired(values):
    x=np.asarray(values,dtype=float)
    require(x.shape==(4,) and np.isfinite(x).all(),'Expected four rate gains')
    draws=np.array(list(itertools.product(range(4),repeat=4)))
    return dict(mean_gain=float(x.mean()),per_rate_gain=x.tolist(),
                descriptive_95_interval=np.quantile(x[draws].mean(1),[.025,.975]).tolist(),
                rate_wins=int((x>0).sum()),rate_ties=int((x==0).sum()),rate_losses=int((x<0).sum()))


def compare(rows,predictions,candidate,reference):
    result={'candidate':candidate,'reference':reference,'rates':list(RATES),'by_scope':{}}
    for scope in shared.SCOPES:
        schedules={}
        for schedule in ('all','flat','cosine'):
            gains=defaultdict(list)
            for lr in RATES:
                group=[r for r in rows if r['lr']==lr and shared.in_scope(r,scope) and (schedule=='all' or r['schedule']==schedule)]
                truth=[r['loss'][5:] for r in group]
                a=score([predictions[r['run_id'],candidate] for r in group],truth)
                b=score([predictions[r['run_id'],reference] for r in group],truth)
                for metric in ('trajectory_mae','late_mae','endpoint_mae'):
                    gains[metric].append(b[metric]-a[metric])
                for window in ('endpoint','late','trajectory'):
                    gains[window+'_ppl_5pct_fraction'].append(a['relative_perplexity_5pct'][window+'_fraction']-b['relative_perplexity_5pct'][window+'_fraction'])
            schedules[schedule]={k:paired(v) for k,v in gains.items()}
        result['by_scope'][scope]=schedules
    return result


def parent_inputs(root,report,audit):
    prior,selection,metrics=read(report/'audit.json'),read(report/'selection.json'),read(report/'metrics.json')
    require(prior['status']=='passed' and prior['development_runs']==16 and prior['target_runs']==72,'Parent audit did not pass')
    lock,plan=read(root/'lock.json'),read(root/'plan.json')
    lock_sha=audit.bound(root/'lock.json',prior['preserved_lock_sha256'])
    plan_sha=audit.bound(root/'plan.json',prior['preserved_plan_sha256'])
    require(lock['plan']==plan_sha,'Parent lock/plan mismatch')
    for key in ('model','legacy'):
        audit.bound(root/(key+'.json'),lock[key])
    require(selection['fixed_primary']=='hybrid_primary' and selection['selected_hybrid'] in plan['methods'],'Invalid parent selection')
    require(selection['plan_sha256']==metrics['provenance']['plan_sha256']==plan_sha,'Parent selection belongs to another plan')
    audit.bound(root/'predictions.jsonl',selection['predictions_sha256'])
    require(metrics['provenance']['predictions_sha256']==selection['predictions_sha256'],'Parent forecasts differ')
    audit.bound(report/'selection.json',metrics['selection']['receipt_sha256'])
    for name in ('audit.json','metrics.json'):
        audit.bound(report/name)
    timestamp(selection['saved_utc']);timestamp(lock['locked_utc'])
    return plan,lock,lock_sha,read(root/'model.json'),read(root/'legacy.json'),metrics,selection


def donor_means(root,parent_plan,metrics,audit,available_before):
    wanted=(shared.RATES[0],shared.RATES[-1])
    bindings=[r for r in parent_plan['targets'] if r['lr'] in wanted]
    require(len(bindings)==24,'Missing original extreme-rate donors')
    groups=defaultdict(list);hashes={};elapsed=[]
    for binding in bindings:
        rid=binding['run_id'];path=root/'targets'/(rid+'.json')
        hashes[rid]=audit.bound(path,metrics['provenance']['target_sha256'][rid])
        row=read(path)
        require(all(k in row and exact(row[k],v) for k,v in binding.items()) and row['status']=='completed','Wrong donor metadata/status')
        require(row['steps']==1600 and timestamp(row['completed_utc'])<available_before,'Donor was not completed before doubled targets started')
        shared.vector(row['loss'],21,'donor loss',True)
        groups[row['architecture'],row['lr'],row['schedule']].append(row)
        if number(row.get('elapsed_s')) and row['elapsed_s']>=0:
            elapsed.append(row['elapsed_s'])
    require(set(groups)==set(itertools.product(ARCHITECTURES,wanted,('flat','cosine')))
            and all(len(v)==2 and len({r['seed'] for r in v})==2 for v in groups.values()),'Incomplete same-architecture donor grid')
    means={arch:[dict(lr=lr,schedule=schedule,loss=np.mean([r['loss'] for r in groups[arch,lr,schedule]],0).tolist())
                 for lr in wanted for schedule in ('flat','cosine')] for arch in ARCHITECTURES}
    return means,dict(runs=24,runs_per_architecture=8,steps_per_run=1600,total_training_steps=38400,
                     source_horizon=1600,donor_rates=list(wanted),target_sha256=hashes,
                     summed_recorded_elapsed_seconds=float(sum(elapsed)) if len(elapsed)==24 else None,
                     elapsed_is_exclusive_gpu_time=False,original_forecaster_training_cost_included=False)


def evaluate(root,long,report,*,repo=None,api=None,horizon_api=None):
    root,long,report=map(lambda p:Path(p).resolve(),(root,long,report));repo=REPO if repo is None else Path(repo).resolve()
    if api is None:
        from tdmodel import double_collect as api
    if horizon_api is None:
        from tdmodel import double_horizon as horizon_api
    audit=Audit()
    parent_plan,parent_lock,parent_sha,model,legacy,parent_metrics,selection=parent_inputs(root,report,audit)
    plan=read(long/'plan.json');plan_sha=audit.bound(long/'plan.json')
    require(exact(plan['targets'],design()) and exact(api.design(),design()),'Changed 24-run doubled design')
    require(plan['parent_lock']==parent_sha,'Wrong parent model lock')
    if hasattr(api,'PARENT'):
        require(api.PARENT==parent_sha,'Different runtime parent pin')
    require(exact(plan['grid'],GRID) and plan['cutoff']==640 and exact(plan['prefix_steps'],GRID[:5])
            and exact(plan['query_steps'],STEPS),'Wrong doubled observation/query grid')
    methods=plan['methods']
    require(methods==sorted(set(methods))==api.methods() and {'hybrid_primary','doubled_lr_clock',*BASELINES}<=set(methods),'Wrong live methods')
    require(exact(plan['sources'],api.sources()),'Current collector sources differ from plan')
    check_sources(audit,plan['sources'],repo)
    created=timestamp(plan['created'])
    require(timestamp(parent_lock['locked_utc'])<created,'Doubled plan predates parent fit')
    require(not ({r['lr'] for r in parent_plan['targets']+parent_plan['development']} & set(RATES))
            and not ({r['seed'] for r in parent_plan['targets']+parent_plan['development']} & {r['seed'] for r in design()}),'Doubled rates/seeds reused from parent')
    require(set(plan['environment'])=={'env.json',*(f'profile-{a}.json' for a in ARCHITECTURES)},'Incomplete inherited preflight binding')
    for filename,sha in plan['environment'].items():
        audit.bound(root/filename,sha)
        if filename.startswith('profile-'):
            profile=read(root/filename)
            require(profile['checks']=='passed' and timestamp(profile['completed_utc'])<created,'Invalid inherited preflight')
    ids={r['run_id'] for r in design()}
    for directory in ('targets','attempts'):
        require({p.stem for p in (long/directory).glob('*.json')}==ids,'Incomplete/extra/failed '+directory)
    expected_checkpoints={long/'checkpoints'/f'{rid}-{step}.pt' for rid in ids for step in (640,3200)}
    require({p.resolve() for p in long.rglob('*.pt')}==expected_checkpoints,'Missing or unbound checkpoints')
    require({p.name for p in (long/'locks').glob('*.json')}=={f'{rid}-640.json' for rid in ids},'Missing or extra prefix seals')
    rows=[];receipts={};predictions={};maximum=0.;vectors=0;times=[];target_hashes={};prefix_hashes={}
    for i,binding in enumerate(design()):
        rid=binding['run_id'];path=long/'targets'/(rid+'.json');attempt_path=long/'attempts'/(rid+'.json')
        row,attempt=read(path),read(attempt_path)
        require(set(attempt)==set(binding)|{'stage','started_utc','worker','config','data','plan_sha256','model_lock'},'Wrong attempt schema')
        require(all(k in attempt and exact(attempt[k],v) for k,v in binding.items())
                and all(k in row and exact(row[k],v) for k,v in attempt.items()),'Plan/attempt/result mismatch')
        require(row['status']=='completed' and row['stage']=='targets' and type(row['worker']) is int
                and row['worker']==i%4 and row['plan_sha256']==plan_sha and row['model_lock']==parent_sha,'Wrong status/worker/binding')
        check_config(row);check_measurements(row);check_data(audit,row['data'],repo)
        require(type(row['parameters']) is int and row['parameters']==SPECS[row['architecture']]['parameters'],'Wrong parameter count')
        begin,end=timestamp(row['started_utc']),timestamp(row['completed_utc'])
        require(created<begin<end and number(row['elapsed_s']) and row['elapsed_s']>0,'Invalid run dates/duration')
        require(set(row['checkpoints'])=={'640','3200'} and set(row['seal'])=={'sha256','resume_utc'},'Wrong checkpoint/seal schema')
        for step,sha in row['checkpoints'].items():
            audit.bound(long/'checkpoints'/f'{rid}-{step}.pt',sha)
        seal_path=long/'locks'/f'{rid}-640.json';prefix_hashes[rid]=audit.bound(seal_path,row['seal']['sha256']);receipt=read(seal_path)
        require(set(receipt)=={'run_id','cutoff','visible','forecasts','model_lock','checkpoint','issued_utc'},'Wrong forecast receipt fields')
        require(receipt['run_id']==rid and type(receipt['cutoff']) is int and receipt['cutoff']==640
                and receipt['model_lock']==parent_sha and receipt['checkpoint']==row['checkpoints']['640'],'Wrong forecast receipt binding')
        require(exact(receipt['visible'],visible(row)),'Prefix changed or contains future')
        require(begin<timestamp(receipt['issued_utc'])<timestamp(row['seal']['resume_utc'])<end,'Forecast did not precede continuation')
        replay=api.predict(model,legacy,copy.deepcopy(receipt['visible']))
        require(sorted(receipt['forecasts'])==sorted(replay)==methods,'Incomplete forecast methods')
        for method in methods:
            saved=shared.vector(receipt['forecasts'][method],16,'saved forecast',True)
            current=shared.vector(replay[method],16,'replayed forecast',True)
            error=float(abs(saved-current).max());require(error<=TOLERANCE,'Forecast replay differs')
            maximum=max(maximum,error);vectors+=1;predictions[rid,method]=saved.tolist()
        target_hashes[rid]=audit.bound(path);audit.bound(attempt_path)
        rows.append(row);receipts[rid]=receipt;times.append(row['elapsed_s'])
    for lr,arch in itertools.product(RATES,ARCHITECTURES):
        pair=[r for r in rows if r['lr']==lr and r['architecture']==arch]
        require(exact(pair[0]['loss'][:2],pair[1]['loss'][:2]) and exact(pair[0]['state'][:1],pair[1]['state'][:1]),'Shared warmup differs across schedules')
    combined=long/'predictions.jsonl'
    if combined.exists():
        seen=set()
        for line in combined.read_text().splitlines():
            record=shared.loads(line);key=record['run_id'],record['method']
            require(set(record)=={'run_id','method','cutoff','prediction'} and record['cutoff']==640 and key in predictions
                    and key not in seen and exact(record['prediction'],predictions[key]),'Invalid combined forecast')
            seen.add(key)
        require(seen==set(predictions),'Incomplete combined forecasts');audit.bound(combined)
    earliest_start=min(timestamp(r['started_utc']) for r in rows)
    means,cost=donor_means(root,parent_plan,parent_metrics,audit,earliest_start)
    few_methods=None
    for row in rows:
        generated=horizon_api.predict(copy.deepcopy(means[row['architecture']]),copy.deepcopy(receipts[row['run_id']]['visible']))
        require(isinstance(generated,dict) and generated,'Missing few-shot forecasts')
        names=[]
        for raw_name,value in sorted(generated.items()):
            require(isinstance(raw_name,str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',raw_name),'Unsafe few-shot method name')
            name=raw_name if raw_name.startswith('few_') else 'few_'+raw_name
            require(name not in methods and name not in names,'Few-shot method collision')
            predictions[row['run_id'],name]=shared.vector(value,16,'few-shot forecast',True).tolist();names.append(name)
        require(few_methods is None or few_methods==names,'Few-shot method set varies across targets');few_methods=names
    all_methods=methods+few_methods
    summaries={}
    for scope in shared.SCOPES:
        summaries[scope]={}
        for method in all_methods:
            summaries[scope][method]={}
            for schedule in ('all','flat','cosine'):
                group=[r for r in rows if shared.in_scope(r,scope) and (schedule=='all' or r['schedule']==schedule)]
                summaries[scope][method][schedule]=score([predictions[r['run_id'],method] for r in group],[r['loss'][5:] for r in group])
    result={'schema_version':1,'status':'passed','population':{'runs':24,'rate_groups':4,'rates':list(RATES),
            'architectures':list(ARCHITECTURES),'runs_per_architecture':8,'seeds_per_rate':1,'cutoff':640,'horizon':3200,
            'query_steps':STEPS,'late_query_steps':[t for t in STEPS if t>1600], 'live_methods':methods,'exploratory_few_methods':few_methods},
        'audit':{'status':'passed','attempts':24,'completed_targets':24,'hashed_checkpoints':48,'hashed_prefixes':24,
            'prediction_vectors_replayed':vectors,'maximum_absolute_replay_error':maximum,'absolute_replay_tolerance':TOLERANCE,
            'shared_warmup_groups':12,'parent_audit_status':'passed','sources_checked':sorted(audit.sources),
            'hashes_verified':len(audit.hashes),'checkpoints_loaded':False,'cuda_restoration_rerun':False},
        'live_primary_comparisons':{name:compare(rows,predictions,'hybrid_primary',name) for name in BASELINES},
        'doubled_clock_comparison':compare(rows,predictions,'doubled_lr_clock','reference_decay'),
        'few_comparisons':{f'{method}_vs_{ref}':compare(rows,predictions,method,ref)
                           for method in few_methods for ref in ('hybrid_primary','doubled_lr_clock','reference_decay')},
        'methods_by_scope':summaries,'few_donor_cost':cost,'few_donor_means':means,
        'timing':{'sum_recorded_run_elapsed_seconds':float(sum(times)), 'wall_span_seconds':(max(timestamp(r['completed_utc']) for r in rows)-min(timestamp(r['started_utc']) for r in rows)).total_seconds(),
                  'elapsed_is_exclusive_gpu_or_billed_time':False},
        'provenance':{'parent_lock_sha256':parent_sha,'long_plan_sha256':plan_sha,'target_sha256':target_hashes,'prefix_sha256':prefix_hashes,
            'parent_audit_sha256':digest(report/'audit.json'),'parent_selection_sha256':digest(report/'selection.json'),
            'parent_metrics_sha256':digest(report/'metrics.json'),'script_sha256':digest(Path(__file__)),
            'metric_helper_sha256':digest(Path(shared.__file__)),'target_model_refit_performed':False},
        'definitions':{'late':'Strictly after step1600: ten points1760..3200; 1600 excluded',
            'ppl':'abs(exp(predicted NLL-observed NLL)-1)<=.05; trajectory hit requires all16 queries',
            'gain':'Reference minus candidate MAE, candidate minus reference hit fraction; equal weight per LR',
            'unseen':'LSTM/TCN unseen by original GRU fitting; few_* additionally use completed same-architecture 1600-step donors'},
        'limitations':['Live and few_* forecasts have different information budgets and must remain separate.',
            'few_* are retrospective forecasts issued during this analysis, never represented as the sealed live forecasts.',
            'Four fixed LR groups and one seed per rate; dependent architectures/schedules are grouped by LR. Bootstrap intervals are descriptive and conditional on donor curves.',
            'Dates and hashes establish internal consistency of preserved files, not an externally attested seal. Checkpoint tensors are never loaded.',
            'Inherited preflight is bound to the passed parent audit; this CPU analysis does not rerun CUDA restoration.',
            'No winner is selected on doubled outcomes. The parent GRU-selected hybrid is recorded for provenance only; hybrid_primary stays fixed.']}
    records=[dict(run_id=r['run_id'],architecture=r['architecture'],lr=r['lr'],schedule=r['schedule'],seed=r['seed'],
                  cutoff=640,method=m,role='sealed_live' if m in methods else 'exploratory_few_shot',prediction=predictions[r['run_id'],m])
             for r in rows for m in all_methods]
    return result,records


def run(root,long,report,dest,**kwargs):
    dest=Path(dest);require(not dest.exists(),'Use a fresh double-analysis destination')
    result,records=evaluate(root,long,report,**kwargs)
    payload=''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n' for r in records).encode()
    result['provenance']['double_predictions_sha256']=shared.digest(payload)
    result['created_utc']=datetime.now(timezone.utc).isoformat()
    summary=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    dest.mkdir(parents=True)
    for name,data in (('double-predictions.jsonl',payload),('double.json',summary)):
        with (dest/name).open('xb') as stream:stream.write(data)
    return dict(status='passed',runs=24,checkpoints=48,output=str(dest))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','long','report','dest'):parser.add_argument(name,type=Path)
    args=parser.parse_args(argv)
    try:
        print(json.dumps(run(args.root,args.long,args.report,args.dest),allow_nan=False));return 0
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError,AssertionError) as exc:
        print(json.dumps(dict(status='failed',error=str(exc))));return 1


if __name__=='__main__':raise SystemExit(main())
