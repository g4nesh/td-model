import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import double_results as dr
from scripts import hybrid_results as shared
from tdmodel.hybrid_engine import config,SPECS
from tdmodel.hybrid_fit import STATE_NAMES


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False))


def state():
    return {k:(.2 if k.endswith('cosine') else .5 if k=='grad_recurrent_energy_fraction' else 1.) for k in STATE_NAMES}


def live(model,legacy,visible):
    assert set(visible)=={'architecture','lr','schedule','loss','state'}
    assert len(visible['loss'])==5 and len(visible['state'])==4
    return {m:[visible['loss'][-1]-.03*(i+1)+offset for i in range(16)] for m,offset in
            (('hybrid_primary',0.),('frozen_20',.1),('pca',.08),('recipe_1600',.06),('reference_decay',.04),('doubled_lr_clock',.02))}


def few(means,visible):
    assert len(means)==4 and {r['lr'] for r in means}=={shared.RATES[0],shared.RATES[-1]}
    assert all(set(r)=={'lr','schedule','loss'} and len(r['loss'])==21 for r in means)
    assert len(visible['loss'])==5 and set(visible)=={'architecture','lr','schedule','loss','state'}
    return {'doubled_lr_clock':[visible['loss'][-1]-.03*(i+1)+.01 for i in range(16)]}


@pytest.fixture
def complete(tmp_path,monkeypatch):
    repo=tmp_path/'repo';root=tmp_path/'parent';long=tmp_path/'long';report=tmp_path/'report'
    for name in ('targets','attempts','checkpoints','locks'):(long/name).mkdir(parents=True)
    root.mkdir();report.mkdir()
    source_names=('tdmodel/double_collect.py','tdmodel/double_horizon.py')
    for name in source_names:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic source\n')
    sources={name:dr.digest(repo/name) for name in source_names}
    parent_targets=[];target_hashes={}
    for a,arch in enumerate(dr.ARCHITECTURES):
        for j,lr in enumerate(shared.RATES):
            for schedule in ('flat','cosine'):
                for rep in range(2):
                    b=dict(run_id=f'p{j}-{arch}-{schedule}-{rep}',architecture=arch,cell=arch,seed=154000+10*j+rep,lr=lr,wd=.075,schedule=schedule,steps=1600)
                    parent_targets.append(b)
                    row=dict(b,status='completed',completed_utc='2027-02-01T00:00:02+00:00',elapsed_s=2.,loss=[4.+a*.1-.03*i+.001*rep for i in range(21)])
                    path=root/'targets'/(b['run_id']+'.json');write(path,row);target_hashes[b['run_id']]=dr.digest(path)
    methods=sorted(live({}, {}, dict(architecture='gru',lr=dr.RATES[0],schedule='flat',loss=[4.]*5,state=[state()]*4)))
    pplan=dict(created='2027-01-01T00:00:00+00:00',methods=methods,targets=parent_targets,
               development=[dict(lr=.00031,seed=153000)])
    write(root/'plan.json',pplan);write(root/'model.json',{});write(root/'legacy.json',{})
    lock=dict(plan=dr.digest(root/'plan.json'),model=dr.digest(root/'model.json'),legacy=dr.digest(root/'legacy.json'),locked_utc='2027-01-02T00:00:00+00:00')
    write(root/'lock.json',lock);parent_sha=dr.digest(root/'lock.json')
    (root/'predictions.jsonl').write_text('synthetic parent forecasts\n')
    sel=dict(fixed_primary='hybrid_primary',selected_hybrid='hybrid_primary',plan_sha256=lock['plan'],
             predictions_sha256=dr.digest(root/'predictions.jsonl'),saved_utc='2027-02-02T00:00:00+00:00')
    write(report/'selection.json',sel)
    write(report/'audit.json',dict(status='passed',development_runs=16,target_runs=72,preserved_lock_sha256=parent_sha,preserved_plan_sha256=lock['plan']))
    write(report/'metrics.json',dict(provenance=dict(plan_sha256=lock['plan'],predictions_sha256=sel['predictions_sha256'],target_sha256=target_hashes),selection=dict(receipt_sha256=dr.digest(report/'selection.json'))))
    write(root/'env.json',{})
    for a in dr.ARCHITECTURES:write(root/f'profile-{a}.json',dict(checks='passed',completed_utc='2027-01-01T00:00:01+00:00'))
    api=SimpleNamespace(design=dr.design,predict=live,methods=lambda:methods,sources=lambda:sources,PARENT=parent_sha)
    horizon_api=SimpleNamespace(predict=few)
    plan=dict(created='2027-03-01T00:00:00+00:00',targets=dr.design(),methods=methods,parent_lock=parent_sha,sources=sources,
              grid=dr.GRID,cutoff=640,prefix_steps=dr.GRID[:5],query_steps=dr.STEPS,
              environment={name:dr.digest(root/name) for name in ['env.json',*[f'profile-{a}.json' for a in dr.ARCHITECTURES]]})
    write(long/'plan.json',plan);plan_sha=dr.digest(long/'plan.json')
    for i,b in enumerate(dr.design()):
        rid=b['run_id'];attempt=dict(b,stage='targets',worker=i%4,started_utc='2027-03-01T00:00:01+00:00',
            config=config(b),data={'fixture':'data'},plan_sha256=plan_sha,model_lock=parent_sha)
        write(long/'attempts'/(rid+'.json'),attempt)
        loss=[4.-.03*k+.02*(b['schedule']=='cosine')*max(k-1,0)/19 for k in range(21)]
        states=[state() for _ in range(4)];checkpoints={}
        for step in (640,3200):
            p=long/'checkpoints'/f'{rid}-{step}.pt';p.write_bytes(f'{rid}-{step}'.encode());checkpoints[str(step)]=dr.digest(p)
        visible=dict(architecture=b['architecture'],lr=b['lr'],schedule=b['schedule'],loss=loss[:5],state=states)
        receipt=dict(run_id=rid,cutoff=640,visible=visible,forecasts=live({}, {}, visible),model_lock=parent_sha,
                     checkpoint=checkpoints['640'],issued_utc='2027-03-01T00:00:02+00:00')
        path=long/'locks'/f'{rid}-640.json';write(path,receipt)
        telemetry=[dict(step=160*k,train_loss=4.,gradient_norm=1.,weight_norm=1.,learning_rate=b['lr']*(1. if b['schedule']=='flat' else .1+.9*(1+math.cos(math.pi*(160*k-160)/3040))/2)) for k in range(1,21)]
        row=dict(attempt,parameters=SPECS[b['architecture']]['parameters'],loss=loss,state=states,checkpoints=checkpoints,
                 telemetry=telemetry,seal=dict(sha256=dr.digest(path),resume_utc='2027-03-01T00:00:03+00:00'),
                 status='completed',completed_utc='2027-03-01T00:00:04+00:00',elapsed_s=3.)
        write(long/'targets'/(rid+'.json'),row)
    def fake_data(audit,data,repo):assert data=={'fixture':'data'}
    monkeypatch.setattr(dr,'check_data',fake_data)
    return root,long,report,repo,api,horizon_api


def evaluate(fixture):
    root,long,report,repo,api,horizon_api=fixture
    return dr.evaluate(root,long,report,repo=repo,api=api,horizon_api=horizon_api)


def test_complete_audit_scopes_live_and_few(complete):
    result,records=evaluate(complete)
    assert result['status']=='passed' and result['audit']['hashed_checkpoints']==48
    assert result['audit']['hashed_prefixes']==24 and result['audit']['prediction_vectors_replayed']==144
    assert result['audit']['maximum_absolute_replay_error']==0
    assert len(records)==24*7
    assert result['methods_by_scope']['unseen']['hybrid_primary']['all']['runs']==16
    assert result['methods_by_scope']['gru']['hybrid_primary']['all']['runs']==8
    assert result['population']['late_query_steps']==list(range(1760,3201,160))
    assert result['few_donor_cost']['runs']==24 and result['few_donor_cost']['total_training_steps']==38400
    assert len(result['few_comparisons'])==3
    assert result['doubled_clock_comparison']['reference']=='reference_decay'
    assert all(r['role']=='exploratory_few_shot' for r in records if r['method'].startswith('few_'))


def test_write_fresh_immutable_outputs_and_hash(complete,tmp_path):
    root,long,report,repo,api,horizon_api=complete;dest=tmp_path/'output'
    result=dr.run(root,long,report,dest,repo=repo,api=api,horizon_api=horizon_api)
    assert result['status']=='passed'
    summary=dr.read(dest/'double.json')
    assert summary['provenance']['double_predictions_sha256']==dr.digest(dest/'double-predictions.jsonl')
    with pytest.raises(ValueError,match='fresh'):
        dr.run(root,long,report,dest,repo=repo,api=api,horizon_api=horizon_api)


@pytest.mark.parametrize('problem',['checkpoint','missing_target','failed_attempt','late_seal','future_prefix','source','model','metadata','donor','parent_audit'])
def test_corrupt_artifacts_fail(complete,problem):
    root,long,report,repo,api,horizon_api=complete;rid=dr.design()[0]['run_id']
    if problem=='checkpoint':(long/'checkpoints'/f'{rid}-640.pt').write_bytes(b'tampered')
    elif problem=='missing_target':(long/'targets'/(rid+'.json')).unlink()
    elif problem=='failed_attempt':write(long/'attempts'/(rid+'.failed.json'),{'failed':True})
    elif problem=='source':(repo/'tdmodel/double_collect.py').write_text('# changed\n')
    elif problem=='model':write(root/'model.json',{'wrong':True})
    elif problem=='donor':
        p=next((root/'targets').glob('p0-*.json'));r=dr.read(p);r['loss'][-1]+=1;write(p,r)
    elif problem=='parent_audit':
        p=report/'audit.json';r=dr.read(p);r['status']='failed';write(p,r)
    elif problem=='metadata':
        p=long/'targets'/(rid+'.json');r=dr.read(p);r['seed']+=1;write(p,r)
    else:
        p=long/'locks'/f'{rid}-640.json';r=dr.read(p)
        if problem=='late_seal':r['issued_utc']='2027-03-01T00:00:04+00:00'
        else:r['visible']['loss'].append(3.)
        write(p,r);target=long/'targets'/(rid+'.json');row=dr.read(target);row['seal']['sha256']=dr.digest(p);write(target,row)
    with pytest.raises(ValueError):evaluate(complete)


def test_replay_tolerance_and_actual_future_never_changes_few_forecasts(complete):
    root,long,report,repo,api,horizon_api=complete
    before,records=evaluate(complete);rid=dr.design()[0]['run_id']
    p=long/'targets'/(rid+'.json');row=dr.read(p);row['loss'][5:]=[v+.3 for v in row['loss'][5:]];write(p,row)
    after,repeated=evaluate(complete)
    assert records==repeated
    assert before['methods_by_scope']!=after['methods_by_scope']
    p=long/'locks'/f'{rid}-640.json';seal=dr.read(p);seal['forecasts']['hybrid_primary'][0]+=5e-9;write(p,seal)
    row['seal']['sha256']=dr.digest(p);write(long/'targets'/(rid+'.json'),row)
    result,_=evaluate(complete)
    assert 0<result['audit']['maximum_absolute_replay_error']<=1e-8
    seal['forecasts']['hybrid_primary'][0]+=.001;write(p,seal);row['seal']['sha256']=dr.digest(p);write(long/'targets'/(rid+'.json'),row)
    with pytest.raises(ValueError,match='replay'):evaluate(complete)


def test_late_window_literal_perplexity_and_four_group_interval():
    y=np.ones((1,16));p=y.copy();p[0,5]+=1 # Step1600 is excluded from late.
    assert dr.score(p,y)['late_mae']==0
    assert dr.score(y+.05,y)['relative_perplexity_5pct']['endpoint_count']==0
    assert dr.score(y-.05,y)['relative_perplexity_5pct']['endpoint_count']==1
    assert dr.paired([0.,0.,0.,0.])['descriptive_95_interval']==[0.,0.]


def test_donors_can_finish_after_plan_and_selection_after_launch(complete):
    root,long,report,repo,api,horizon_api=complete
    metrics=dr.read(report/'metrics.json')
    for path in (root/'targets').glob('*.json'):
        row=dr.read(path)
        if row['lr'] in (shared.RATES[0],shared.RATES[-1]):
            row['completed_utc']='2027-03-01T00:00:00.5+00:00'
            write(path,row);metrics['provenance']['target_sha256'][row['run_id']]=dr.digest(path)
    selection=dr.read(report/'selection.json');selection['saved_utc']='2027-03-01T00:00:05+00:00'
    write(report/'selection.json',selection);metrics['selection']['receipt_sha256']=dr.digest(report/'selection.json')
    write(report/'metrics.json',metrics)
    assert evaluate(complete)[0]['status']=='passed'
    path=next((root/'targets').glob('p0-*.json'));row=dr.read(path)
    row['completed_utc']='2027-03-01T00:00:01.5+00:00';write(path,row)
    metrics['provenance']['target_sha256'][row['run_id']]=dr.digest(path);write(report/'metrics.json',metrics)
    with pytest.raises(ValueError,match='before doubled targets'):
        evaluate(complete)
