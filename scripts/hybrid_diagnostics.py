"""Post-evaluation gate, state-ablation and seed-ranking diagnostics.

python -m scripts.hybrid_diagnostics ROOT DEST --report REPORT_DIR
Requires the matching passed audit, immutable selection and completed metrics
before reading target outcomes. Uses sealed prefixes and coefficients; no fitting,
checkpoint loading, GPU execution or writes to the bound study are performed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from tdmodel import hybrid_fit as fit
from tdmodel.horizon_metrics import check, loads, number

STEPS=np.arange(400,1601,80)
ARCHS=('gru','lstm','tcn')
SCOPES=(*ARCHS,'unseen')
ABS_TOL,REL_TOL=1e-8,1e-8
PAIRED=(('hybrid_primary','hybrid_primary_loss'),('hybrid_state','hybrid_loss'))


def digest(raw):return hashlib.sha256(raw).hexdigest()


def vector(value):
    check(isinstance(value,list) and len(value)==16 and all(number(v) for v in value),'Expected sixteen finite forecast values')
    return np.asarray(value,dtype=float)


def rms(values):
    x=np.asarray(values,dtype=float)
    if not x.size:return 0.
    maximum=float(abs(x).max())
    return maximum*float(np.sqrt(np.mean((x/maximum)**2))) if maximum else 0.


def reconstruct(model,visible,legacy):
    """Expose the frozen formula, keeping clipping and nonnegative floors explicit."""
    fit.validate(visible)
    check(model['schema_version']==1,'Unsupported hybrid model')
    h=model['hyperparameters'];cap=h['correction_cap_nll']
    ref=fit._reference(model['means'],visible['lr'],visible['schedule'])
    raw_loss=fit._loss_features(visible['loss'],ref)
    raw_state=fit._state(visible)-fit._reference(model['means'],visible['lr'],visible['schedule'],'state')
    loss=fit._standardize(raw_loss,model['loss_norm'],h['standardized_clip'])
    state=fit._standardize(raw_state,model['state_norm'],h['standardized_clip'])
    basis=np.asarray(model['pca']['basis'])
    scores=state@basis.T if basis.size else np.empty(0)
    scores=fit._standardize(scores,model['pca']['score_norm'],h['standardized_clip'])
    dl=np.clip(fit._apply(model['models']['loss'],loss),-cap,cap)
    ds=np.clip(fit._apply(model['models']['state'],np.r_[loss,scores]),-cap,cap)
    da=np.clip(fit._apply(model['models']['anchor'],loss),-cap,cap)
    loss_distance=raw_loss[:4]/model['prefix_gate_scale']
    active=np.asarray(model['state_norm']['active'],dtype=bool)
    state_distance=((raw_state-model['state_norm']['mean'])/model['state_norm']['scale'])[active]
    loss_gate=fit._gate(loss_distance,h['gate_free_radius'])
    state_support=fit._gate(state_distance,h['state_free_radius'])
    state_gate=loss_gate*state_support
    anchor=visible['loss'][-1]+ref[5:]-ref[4]
    slope=anchor+loss_gate*da
    frozen_shape=fit._legacy_shape(legacy['frozen_20'],visible['loss'][-1],h['legacy_start_drop_cap_nll'])
    pca_shape=fit._legacy_shape(legacy['pca'],visible['loss'][-1],h['legacy_start_drop_cap_nll'])
    primary_loss=h['primary_source_weight']*slope+h['primary_shape_weight']*frozen_shape
    long_delta=ds-dl;legacy_delta=pca_shape-frozen_shape
    long_ungated=h['state_weight']*np.clip(long_delta,-cap,cap)
    legacy_ungated=h['legacy_state_weight']*np.clip(legacy_delta,-cap,cap)
    total_ungated=long_ungated+legacy_ungated
    long_applied=state_gate*long_ungated;legacy_applied=state_gate*legacy_ungated
    total_applied=long_applied+legacy_applied
    primary=np.maximum(primary_loss+total_applied,0.)
    floored_loss=np.maximum(primary_loss,0.)
    arrays={'long_state_delta_before_difference_cap':long_delta,'legacy_shape_delta_before_difference_cap':legacy_delta,
        'long_state_weighted_without_gate':long_ungated,'legacy_state_weighted_without_gate':legacy_ungated,
        'total_weighted_without_gate':total_ungated,'long_state_applied_before_floor':long_applied,
        'legacy_state_applied_before_floor':legacy_applied,'total_applied_before_floor':total_applied,
        'long_state_suppressed_by_gate':long_ungated-long_applied,
        'legacy_state_suppressed_by_gate':legacy_ungated-legacy_applied,
        'total_suppressed_by_gate':total_ungated-total_applied,
        'prediction_effect_after_floor':primary-floored_loss,
        'floor_change_to_state_effect':primary-floored_loss-total_applied}
    check(all(v.shape==(16,) and np.isfinite(v).all() for v in arrays.values()),'Invalid adjustment reconstruction')
    return {'gates':{'loss':loss_gate,'state_support':state_support,'state_gate':state_gate},
        'distances':{'loss_rms':rms(loss_distance),'state_support_rms':rms(state_distance),'active_state_features':int(active.sum())},
        'adjustments':{k:v.tolist() for k,v in arrays.items()},
        'clipping':{'long_delta_capped_points':int((abs(long_delta)>cap).sum()),
                    'legacy_delta_capped_points':int((abs(legacy_delta)>cap).sum()),
                    'primary_loss_floored_points':int((primary_loss<0).sum()),
                    'primary_floored_points':int((primary_loss+total_applied<0).sum())},
        'reconstructed_primary':primary.tolist(),'reconstructed_primary_loss':floored_loss.tolist()}


def ranking(prediction,truth,rows):
    """Pairs never cross architecture, LR or schedule. Exact forecast ties earn half."""
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['architecture'],r['lr'],r['schedule']].append(i)
    credit=np.zeros(16);eligible=np.zeros(16,dtype=int);actual_ties=np.zeros(16,dtype=int);predicted_ties=np.zeros(16,dtype=int)
    for group in groups.values():
        check(len(group)==2 and rows[group[0]]['seed']!=rows[group[1]]['seed'],'Expected one two-seed pair per architecture/LR/schedule')
        i,j=group;actual=truth[i]-truth[j];pred=prediction[i]-prediction[j];valid=actual!=0
        eligible+=valid;actual_ties+=~valid;predicted_ties+=valid&(pred==0)
        credit+=np.where(valid,np.where(pred==0,.5,(np.sign(pred)==np.sign(actual)).astype(float)),0.)
    def entry(c,e,a,p):
        return {'credit':float(c),'eligible':int(e),'actual_ties_excluded':int(a),'prediction_ties_half_credit':int(p),
                'accuracy':float(c/e) if e else None}
    return {'seed_pairs':len(groups),'all_queries':entry(credit.sum(),eligible.sum(),actual_ties.sum(),predicted_ties.sum()),
        'endpoint':entry(credit[-1],eligible[-1],actual_ties[-1],predicted_ties[-1]),
        'per_query':{'credit':credit.tolist(),'eligible':eligible.tolist(),'actual_ties_excluded':actual_ties.tolist(),
                     'prediction_ties_half_credit':predicted_ties.tolist()}}


def stats(values):
    x=np.asarray(values,dtype=float)
    check(x.size>0 and np.isfinite(x).all(),'Invalid summary values')
    return {'count':int(x.size),'mean':float(x.mean()),'median':float(np.median(x)),'min':float(x.min()),
            'max':float(x.max()),'q05':float(np.quantile(x,.05)),'q95':float(np.quantile(x,.95))}


def mae(prediction,truth):
    error=abs(prediction-truth)
    check(np.isfinite(error).all(),'Nonfinite forecast error')
    return {'trajectory_mae':float(error.mean()),'late_mae':float(error[:,STEPS>800].mean()),
            'endpoint_mae':float(error[:,-1].mean())}


def diagnose(root,report_dir):
    root,report_dir=Path(root),Path(report_dir);hashes={}
    def read(path,expected=None):
        path=Path(path);raw=path.read_bytes();sha=digest(raw);hashes[str(path)]=sha
        check(expected is None or sha==expected,f'Changed sealed artifact: {path.name}')
        return loads(raw.decode())
    # These guards run before opening any root/targets file.
    audit=read(report_dir/'audit.json');check(audit.get('status')=='passed','A passed audit.json is required')
    selection=read(report_dir/'selection.json');metrics=read(report_dir/'metrics.json')
    check(metrics['selection']['receipt_sha256']==hashes[str(report_dir/'selection.json')],'Selection receipt differs from evaluated report')
    check(selection['fixed_primary']=='hybrid_primary' and selection['selected_hybrid']==metrics['selection']['selected_hybrid'],
          'Selection and evaluation disagree')
    when=datetime.fromisoformat(selection['saved_utc'].replace('Z','+00:00'));check(when.utcoffset() is not None,'Selection timestamp lacks timezone')
    plan=read(root/'plan.json',audit['preserved_plan_sha256']);seal=read(root/'lock.json',audit['preserved_lock_sha256'])
    plan_sha,seal_sha=hashes[str(root/'plan.json')],hashes[str(root/'lock.json')]
    check(seal['plan']==plan_sha and selection['plan_sha256']==plan_sha==metrics['provenance']['plan_sha256'],'Plan binding differs')
    read(report_dir/'plan.json',plan_sha);read(report_dir/'lock.json',seal_sha)
    source=Path(fit.__file__)
    check(digest(source.read_bytes())==plan['sources']['tdmodel/hybrid_fit.py'],'Bound hybrid gate implementation changed')
    model=read(root/'model.json',seal['model'])['hybrid']
    targets=plan['targets'];methods=plan['methods'];ids={r['run_id'] for r in targets}
    check(len(targets)==72 and len(ids)==72 and audit['target_runs']==72,'Expected 72 audited targets')
    check(methods==audit['methods'] and len(methods)==len(set(methods)) and {'hybrid_primary','hybrid_primary_loss','hybrid_loss','hybrid_state',*fit.LEGACY}<=set(methods),
          'Audited methods differ or required ablations missing')
    for row in targets:
        check(isinstance(row['run_id'],str) and Path(row['run_id']).name==row['run_id'] and row['architecture'] in ARCHS
              and row['steps']==1600,'Unsafe or incompatible target metadata')
    cells=defaultdict(list)
    for row in targets:cells[row['architecture'],row['lr'],row['schedule']].append(row)
    rates=sorted({r['lr'] for r in targets})
    check(len(rates)==6 and set(cells)==set(itertools.product(ARCHS,rates,('flat','cosine')))
          and all(len(g)==2 and len({r['seed'] for r in g})==2 for g in cells.values()),'Incomplete audited architecture/rate/schedule/seed grid')
    check(selection['selected_hybrid'] in methods and selection['selected_hybrid'].startswith('hybrid_'),'Invalid selected hybrid')
    check(metrics['population']['query_steps']==STEPS.tolist() and metrics['population']['cutoff']==320,'Wrong evaluated query grid')
    expected_target_hashes=metrics['provenance']['target_sha256'];check(set(expected_target_hashes)==ids,'Incomplete evaluated target hash map')
    gru_ids={r['run_id'] for r in targets if r['architecture']=='gru'}
    check(set(selection['gru_target_sha256'])==gru_ids and all(selection['gru_target_sha256'][rid]==expected_target_hashes[rid] for rid in gru_ids),
          'Selection/evaluation GRU bindings differ')
    raw_predictions=(root/'predictions.jsonl').read_bytes();pred_sha=digest(raw_predictions);hashes[str(root/'predictions.jsonl')]=pred_sha
    check(pred_sha==selection['predictions_sha256']==metrics['provenance']['predictions_sha256'],'Prediction bytes differ from evaluated selection')
    predictions={}
    for line in raw_predictions.decode().splitlines():
        if not line.strip():continue
        p=loads(line)
        check(set(p)=={'run_id','method','cutoff','prediction'} and p['run_id'] in ids and p['method'] in methods
              and type(p['cutoff']) is int and p['cutoff']==320,'Unexpected prediction row')
        key=p['run_id'],p['method'];check(key not in predictions,'Duplicate prediction');predictions[key]=vector(p['prediction'])
    check(set(predictions)==set(itertools.product(ids,methods)),'Incomplete forecast grid')
    rows=[];fields=[];max_replay=0.;replayed=0
    for binding in targets:
        rid=binding['run_id'];row=read(root/'targets'/(rid+'.json'),expected_target_hashes[rid])
        check(row.get('status')=='completed' and all(k in row and type(row[k]) is type(v) and row[k]==v for k,v in binding.items()),'Target/plan mismatch')
        check(isinstance(row['loss'],list) and len(row['loss'])==21 and all(number(v) and v>=0 for v in row['loss']),'Invalid observed loss grid')
        receipt=read(root/'locks'/(rid+'-320.json'),row['seal']['sha256'])
        check(receipt['run_id']==rid and type(receipt['cutoff']) is int and receipt['cutoff']==320
              and receipt['model_lock']==seal_sha==row['model_lock'],'Target seal/model binding differs')
        visible=receipt['visible']
        check(visible=={'architecture':row['architecture'],'lr':row['lr'],'schedule':row['schedule'],
                        'loss':row['loss'][:5],'state':row['state'][:4]},'Target lock exposes a different prefix')
        check(set(receipt['forecasts'])==set(methods),'Target lock has different method coverage')
        for method in methods:check(np.array_equal(vector(receipt['forecasts'][method]),predictions[rid,method]),'Flat forecasts differ from target lock')
        legacy={k:receipt['forecasts'][k] for k in fit.LEGACY}
        component=reconstruct(model,visible,legacy)
        replay=fit.predict(model,visible,legacy)
        replay['independent_primary']=component['reconstructed_primary'];replay['independent_primary_loss']=component['reconstructed_primary_loss']
        for method,values in replay.items():
            alias={'independent_primary':'hybrid_primary','independent_primary_loss':'hybrid_primary_loss'}.get(method,method)
            left,right=vector(values),predictions[rid,alias];error=abs(left-right)
            check(np.all(error<=ABS_TOL+REL_TOL*abs(right)),f'Gate/model replay differs: {rid}/{method}')
            max_replay=max(max_replay,float(error.max()));replayed+=1
        component['adjustments']['issued_effect_after_floor']=(predictions[rid,'hybrid_primary']-predictions[rid,'hybrid_primary_loss']).tolist()
        truth=np.array(row['loss'][5:]);per_method={m:mae(predictions[rid,m][None,:],truth[None,:]) for m in methods}
        record={**{k:binding[k] for k in ('run_id','architecture','lr','schedule','seed')},**component,
            'absolute_errors':per_method,'target_sha256':expected_target_hashes[rid],
            'target_lock_sha256':row['seal']['sha256'],'visible_sha256':digest(json.dumps(visible,sort_keys=True,separators=(',',':'),allow_nan=False).encode())}
        fields.append(record);rows.append(row)
    summary={}
    for scope in SCOPES:
        summary[scope]={}
        for schedule in ('all','flat','cosine'):
            ix=[i for i,r in enumerate(rows) if (r['architecture'] in ('lstm','tcn') if scope=='unseen' else r['architecture']==scope)
                and (schedule=='all' or r['schedule']==schedule)]
            group=[rows[i] for i in ix];records=[fields[i] for i in ix];truth=np.array([r['loss'][5:] for r in group])
            gates={}
            for name in ('loss','state_support','state_gate'):
                values=np.array([r['gates'][name] for r in records])
                gates[name]={**stats(values),'exact_zero_count':int((values==0).sum()),
                    'below_1e_6_count':int((values<1e-6).sum()),'below_0_01_count':int((values<.01).sum()),'below_0_1_count':int((values<.1).sum())}
            adjustments={}
            for name in records[0]['adjustments']:
                x=np.array([r['adjustments'][name] for r in records])
                adjustments[name]={'mean_absolute':float(abs(x).mean()),'rms':rms(x),
                    'maximum_absolute':float(abs(x).max()),'endpoint_mean_absolute':float(abs(x[:,-1]).mean()),
                    'late_mean_absolute':float(abs(x[:,STEPS>800]).mean()),'exact_zero_runs':int((x==0).all(axis=1).sum()),
                    'below_1e_12_max_effect_runs':int((abs(x).max(axis=1)<1e-12).sum())}
            method_scores={}
            for method in methods:
                pred=np.array([predictions[r['run_id'],method] for r in group])
                method_scores[method]={**mae(pred,truth),'seed_ranking':ranking(pred,truth,group)}
            comparisons={}
            for candidate,reference in PAIRED:
                a=abs(np.array([predictions[r['run_id'],candidate] for r in group])-truth)
                b=abs(np.array([predictions[r['run_id'],reference] for r in group])-truth)
                per_rate=[float((b-a)[[i for i,r in enumerate(group) if r['lr']==rate]].mean()) for rate in sorted({r['lr'] for r in group})]
                run_gain=(b-a).mean(axis=1)
                comparisons[candidate+'_vs_'+reference]={'candidate':candidate,'reference':reference,
                    'trajectory_mae_gain':float((b-a).mean()),'late_mae_gain':float((b-a)[:,STEPS>800].mean()),
                    'endpoint_mae_gain':float((b-a)[:,-1].mean()),'per_rate_gain':per_rate,
                    'rate_wins':sum(v>0 for v in per_rate),'rate_ties':sum(v==0 for v in per_rate),'rate_losses':sum(v<0 for v in per_rate),
                    'run_wins':int((run_gain>0).sum()),'run_ties':int((run_gain==0).sum()),'run_losses':int((run_gain<0).sum())}
            summary[scope][schedule]={'runs':len(group),'rates':sorted({r['lr'] for r in group}),'gates':gates,'adjustments':adjustments,
                'method_scores':method_scores,'paired_state_comparisons':comparisons}
    result={'schema_version':1,'status':'completed','scope':'Post-evaluation descriptive diagnostics; no fitting, replacement of selection or causal claim.',
        'population':{'targets':72,'rate_groups':6,'architectures':list(ARCHS),'unseen_architectures':['lstm','tcn'],
            'query_steps':STEPS.tolist(),'cutoff':320,'methods':methods,'seed_pairs_per_architecture':12,'seed_pairs_unseen':24},
        'summary':summary,'provenance':{'root':str(root),'report':str(report_dir),'input_sha256':hashes,
            'diagnostic_source_sha256':digest(Path(__file__).read_bytes()),'bound_gate_source_sha256':plan['sources']['tdmodel/hybrid_fit.py'],
            'passed_artifact_audit_required':True,'selection_bound_to_evaluated_metrics':True,
            'replayed_vectors':replayed,'maximum_replay_absolute_error':max_replay,'tolerance':{'absolute':ABS_TOL,'relative':REL_TOL}},
        'definitions':{'gates':'loss is the prefix-distance gate; state_support uses unclipped standardized active state residuals; state_gate=loss*state_support.',
            'ungated_adjustments':'Weighted long-state-minus-loss and legacy-PCA-minus-frozen shape terms, after their difference caps but before the state gate.',
            'suppressed':'Ungated weighted term minus the applied gated term; component terms are reported separately to expose cancellation.',
            'floor':'Applied corrections are before the nonnegative NLL floor. prediction_effect_after_floor is the reconstructed final difference; issued_effect_after_floor is the exact difference between saved hybrid_primary and hybrid_primary_loss predictions.',
            'mae_gain':'Reference absolute NLL error minus candidate error; positive favors the state-using method.',
            'seed_ranking':'One unordered seed pair per architecture/LR/schedule, at each shared query. Actual ties excluded; predicted ties earn half credit. No pairs cross architectures.',
            'weighting':'Equal targets and queries on the balanced grid; unseen summaries weight LSTM and TCN equally. Rates, seeds, schedules and repeated queries remain dependent.'},
        'limitations':['Gate reconstruction reuses frozen feature/shape helpers and separately assembles the primary formula; it is not an independent estimator.',
            'Suppressed corrections are arithmetic diagnostics, not measured outcomes from alternate training or evidence that removing the gate would improve accuracy.',
            'A small or zero applied state term does not establish that state contains no predictive information; it describes this fitted gate and correction.',
            'The passed audit and selection are checked before any outcome access, but saved receipts cannot attest earlier human access or physical GPU execution.']}
    return result,fields


def write(root,dest,report_dir):
    dest=Path(dest);paths=[dest/'diagnostics.json',dest/'diagnostics.jsonl']
    check(not any(p.exists() for p in paths),'Diagnostic outputs already exist; use a fresh destination')
    result,records=diagnose(root,report_dir)
    text=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
    lines=''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n' for r in records)
    dest.mkdir(parents=True,exist_ok=True)
    for path,content in zip(paths,(text,lines)):
        with path.open('x',encoding='utf-8',newline='\n') as stream:stream.write(content)
    return {'status':'completed','targets':len(records),'summary':str(paths[0]),'records':str(paths[1]),
            'maximum_replay_absolute_error':result['provenance']['maximum_replay_absolute_error']}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('dest',type=Path)
    parser.add_argument('--report',required=True,type=Path);args=parser.parse_args(argv)
    try:print(json.dumps(write(args.root,args.dest,args.report),allow_nan=False))
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
        print(json.dumps({'status':'failed','error':str(exc)}));return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
