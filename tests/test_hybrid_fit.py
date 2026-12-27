import copy
import json

import numpy as np
import pytest

from tdmodel import hybrid_fit as hf


def panel():
    result=[]
    grid=np.arange(0,1601,80)
    for j,rate in enumerate(hf.RATES):
        for schedule in ('flat','cosine'):
            for seed in range(2):
                loss=(3.3-1.1/(1+np.exp(-(grid-450+35*seed+15*j)/150))+.08*(schedule=='cosine')*grid/1600).tolist()
                state=[{key:float(.01*(k+1)*(i+1)+.03*seed+.004*j) for k,key in enumerate(hf.STATE_NAMES)} for i in range(4)]
                result.append(dict(run_id=f'{j}-{schedule}-{seed}',seed=seed,architecture='gru',lr=rate,schedule=schedule,loss=loss,state=state))
    return result


def visible(row):
    return {k:(v[:5] if k=='loss' else v) for k,v in row.items() if k in hf.VISIBLE}


def legacy():
    base=np.linspace(2.9,2.1,16)
    return {'frozen_20':base.tolist(),'pca':(base-.03).tolist(),'recipe_800':(base+.04).tolist()}


@pytest.fixture(scope='module')
def fitted():
    rows=panel()
    return rows,hf.fit(rows)


def test_json_model_and_all_architectures(fitted):
    rows,model=fitted
    restored=json.loads(json.dumps(model,allow_nan=False))
    for architecture in ('gru','lstm','tcn'):
        v={**visible(rows[0]),'architecture':architecture}
        result=hf.predict(restored,v,legacy())
        assert result==hf.predict(model,v,legacy())
        assert set(result)==set(hf.METHODS)
        assert all(len(x)==16 and np.isfinite(x).all() and min(x)>=0 for x in result.values())
    assert model['primary']=='hybrid_primary'
    assert model['query_steps']==list(range(400,1601,80))


def test_strict_input_boundary_and_complete_panel(fitted):
    rows,model=fitted
    v=visible(rows[0])
    for key in ('run_id','seed','future','other_runs'):
        with pytest.raises(ValueError,match='Unexpected'):
            hf.predict(model,{**v,key:[]},legacy())
    with pytest.raises(ValueError,match='legacy curves'):
        hf.predict(model,v,{**legacy(),'truth':[]})
    with pytest.raises(ValueError,match='support'):
        hf.predict(model,{**v,'lr':.1},legacy())
    bad=copy.deepcopy(v);bad['state'][0]['grad_rms']=float('nan')
    with pytest.raises(ValueError,match='state'):
        hf.predict(model,bad,legacy())
    with pytest.raises(ValueError,match='four declared rates'):
        hf.fit(rows[:-1])
    bad=copy.deepcopy(rows);bad[0]['architecture']='lstm'
    with pytest.raises(ValueError,match='architecture'):
        hf.fit(bad)


def test_loss_only_ablation_ignores_state_and_legacy_pca(fitted):
    rows,model=fitted
    v=visible(rows[0]);l=legacy();first=hf.predict(model,v,l)
    v=copy.deepcopy(v);l=copy.deepcopy(l)
    for state in v['state']:
        for key in state:state[key]+=.2
    l['pca']=[x+.4 for x in l['pca']]
    second=hf.predict(model,v,l)
    for method in ('recipe_1600','hybrid_loss','hybrid_slope','hybrid_primary_loss'):
        assert first[method]==second[method]
    assert first['hybrid_state']!=second['hybrid_state']
    assert first['hybrid_legacy']!=second['hybrid_legacy']


def test_recipe_mean_log_interpolation_and_legacy_level_invariance(fitted):
    rows,model=fitted
    v=visible(rows[0]);v['lr']=float(np.sqrt(hf.RATES[0]*hf.RATES[1]))
    original=hf.predict(model,v,legacy())
    means=[r for r in model['means'] if r['schedule']=='flat' and r['lr'] in hf.RATES[:2]]
    np.testing.assert_allclose(original['recipe_1600'],np.mean([r['loss'][5:] for r in means],0))
    shifted={k:[x+.7 for x in values] for k,values in legacy().items()}
    second=hf.predict(model,v,shifted)
    for method in hf.METHODS:
        np.testing.assert_allclose(second[method],original[method],atol=2e-15,rtol=0)


def test_no_future_normalization_and_determinism(fitted):
    rows,model=fitted
    assert hf.fit(list(reversed(rows)))==model
    changed=copy.deepcopy(rows)
    for i,row in enumerate(changed):row['loss'][5:]=[v+.05*i for v in row['loss'][5:]]
    other=hf.fit(changed)
    for key in ('loss_norm','state_norm','pca','prefix_gate_scale'):
        assert model[key]==other[key]
    assert model['models']['loss']!=other['models']['loss']
    before=hf.predict(model,visible(rows[0]),legacy())
    changed[0]['loss'][-1]=999.
    assert before==hf.predict(model,visible(rows[0]),legacy())


def test_constant_state_and_prefix_gate(fitted):
    rows,_=fitted
    constant=copy.deepcopy(rows)
    for row in constant:
        for state in row['state']:
            for key in state:state[key]=1.
    model=hf.fit(constant);v=visible(constant[0]);first=hf.predict(model,v,legacy())
    v=copy.deepcopy(v)
    for state in v['state']:
        for key in state:state[key]=1000.
    assert hf.predict(model,v,legacy())==first
    # With an unsupported prefix, learned state terms are suppressed completely.
    v['loss']=[x+10 for x in v['loss']]
    out=hf.predict(model,v,legacy())
    np.testing.assert_array_equal(out['hybrid_primary'],out['hybrid_primary_loss'])
    np.testing.assert_array_equal(out['hybrid_shrink'],out['recipe_1600'])


def test_primary_fixed_mix_and_peer_labels(fitted):
    rows,model=fitted
    result=hf.predict(model,visible(rows[0]),legacy())
    frozen=hf._legacy_shape(legacy()['frozen_20'],rows[0]['loss'][4],model['hyperparameters']['legacy_start_drop_cap_nll'])
    np.testing.assert_allclose(result['hybrid_primary_loss'],.5*np.array(result['hybrid_slope'])+.5*frozen)
    # Two paired-seed differences cancel; no recipe mean outcome enters the residual intercept.
    np.testing.assert_allclose(model['models']['loss']['intercept'],0.,atol=1e-14)
    np.testing.assert_allclose(model['models']['state']['intercept'],0.,atol=1e-14)
