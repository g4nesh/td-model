import copy
import json

import numpy as np
import pytest

from tdmodel import meta_methods as mm
from tdmodel import transition_fit as tf


def panel():
    rows = []
    for j, rate in enumerate((.00031, .00055, .00092, .00158, .00265)):
        for schedule in ("flat", "cosine"):
            for seed in range(4):
                shift = 14*seed + 8*j
                loss = (3.2 - 1/(1+np.exp(-(tf.GRID-300+shift)/70)) + .1*(schedule=="cosine")*tf.GRID/800).tolist()
                state = [{key: float(.01*(k+1)*(i+1)+.02*seed+.003*j) for k,key in enumerate(mm.STATE_NAMES)} for i in range(4)]
                rows.append(dict(cell="gru_large", lr=rate, schedule=schedule, seed=seed, run_id=f"{j}-{schedule}-{seed}", loss=loss, state=state))
    return rows


def visible(row):
    return {k: v[:5] if k == "loss" else v for k,v in row.items() if k in tf.VISIBLE}


@pytest.fixture(scope="module")
def fitted():
    rows = panel()
    return rows, mm.fit(rows)


def test_serialized_complete_forecasts(fitted):
    rows, model = fitted
    restored = json.loads(json.dumps(model, allow_nan=False))
    result = mm.predict(restored, visible(rows[0]))
    assert result == mm.predict(model, visible(rows[0]))
    assert set(result) == set(mm.METHODS)
    assert all(len(v) == 16 and np.isfinite(v).all() and min(v)>=0 for v in result.values())
    np.testing.assert_allclose(result['meta_ensemble'], np.mean([result[k] for k in model['hyperparameters']['ensemble']],0))
    assert model['query_steps'] == list(range(200,801,40))


def test_strict_target_boundary(fitted):
    rows, model = fitted
    v = visible(rows[0])
    for key in ('run_id','seed','future','companion'):
        with pytest.raises(ValueError,match='Unexpected fields'):
            mm.predict(model,{**v,key:[]})
    with pytest.raises(ValueError,match='160-step'):
        mm.predict(model,{**v,'loss':v['loss'][:2],'state':v['state'][:1]})
    with pytest.raises(ValueError,match='support'):
        mm.predict(model,{**v,'lr':.1})
    bad=copy.deepcopy(v);bad['state'][0]['grad_rms']=float('nan')
    with pytest.raises(ValueError,match='finite'):
        mm.predict(model,bad)


def test_loss_ablations_ignore_state(fitted):
    rows, model=fitted
    v=visible(rows[0]);original=mm.predict(model,v)
    v=copy.deepcopy(v)
    for state in v['state']:
        for key in state: state[key]+=5
    changed=mm.predict(model,v)
    for name in ('meta_ridge_loss','meta_kernel_loss','meta_neighbors_loss','meta_rank_loss'):
        assert original[name] == changed[name]
    assert original['meta_ridge_full'] != changed['meta_ridge_full']


def test_training_reference_excludes_only_current_seed(fitted):
    rows,model=fitted
    ordered=sorted(rows,key=lambda r:r['run_id'])
    for i,row in enumerate(ordered):
        peers=[r['loss'] for r in ordered if r['lr']==row['lr'] and r['schedule']==row['schedule'] and r['run_id']!=row['run_id']]
        assert len(peers)==3
        np.testing.assert_allclose(model['residuals'][i],np.array(row['loss'][5:])-np.mean(peers,0)[5:])
    assert mm.fit(list(reversed(rows))) == model


def test_constant_state_mask_and_degenerate_pca():
    rows=panel()
    for row in rows:
        for state in row['state']:
            for key in state:state[key]=1.
    model=mm.fit(rows);v=visible(rows[0]);original=mm.predict(model,v)
    for state in v['state']:
        for key in state:state[key]=1000.
    assert mm.predict(model,v) == original
    assert model['pca']['state_columns'] == []


def test_no_future_in_features_or_target_schema_and_detachment(fitted):
    rows,model=fitted
    changed=copy.deepcopy(rows)
    for row in changed:row['loss'][5:]=[v+.25 for v in row['loss'][5:]]
    other=mm.fit(changed)
    assert model['normalization'] == other['normalization']
    assert model['pca']['basis'] == other['pca']['basis']
    before=mm.predict(model,visible(rows[0]))
    rows=copy.deepcopy(rows);rows[0]['loss'][-1]=999.
    assert mm.predict(model,visible(rows[0])) == before
    with pytest.raises(ValueError,match='five rates'):
        mm.fit(rows[:-1])


def test_ranker_uses_only_within_recipe_endpoint_order(fitted):
    rows, model = fitted
    assert model['models']['loss']['rank']['eligible_pairs'] == 60
    changed=copy.deepcopy(rows)
    for i,row in enumerate(changed):
        # Changes to intermediate outcomes cannot affect the endpoint ranker.
        row['loss'][5:20]=[v+.001*i for v in row['loss'][5:20]]
    other=mm.fit(changed)
    for mode in ('loss','full'):
        assert model['models'][mode]['rank']['coef'] == other['models'][mode]['rank']['coef']
        assert model['models'][mode]['rank']['score_means'] == other['models'][mode]['rank']['score_means']
    # No endpoint ordering signal produces a finite, exactly zero correction.
    tied=copy.deepcopy(rows)
    for row in tied:row['loss'][-1]=2.
    tie_model=mm.fit(tied)
    assert tie_model['models']['full']['rank']['eligible_pairs'] == 0
    v=visible(tied[0]);forecast=mm.predict(tie_model,v)
    ref=tf._reference(tie_model['means'],v['lr'],v['schedule'])[5:]
    np.testing.assert_array_equal(forecast['meta_rank_full'],ref)
