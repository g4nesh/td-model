from copy import deepcopy
import json

import numpy as np
import pytest

from tdmodel import simulation_gain as sg


def rows():
    result=[]
    for arch in ("gru","lstm","tcn"):
        for lr in (.0004,.0014):
            for schedule in ("flat","cosine"):
                for steps in (1600,3200):
                    progress=np.arange(21)/20
                    rate=.6+lr*300+(steps/3200)*.1
                    loss=4.-rate*(1-np.exp(-3*progress))+.03*(schedule == "cosine")*progress
                    result.append(dict(architecture=arch,lr=lr,schedule=schedule,steps=steps,loss=loss.tolist()))
    return result


@pytest.fixture(scope="module")
def fitted():
    data=rows();return data,sg.fit(data)


@pytest.mark.parametrize("steps",(1600,3200,6400,12800))
def test_joint_forecast_json_roundtrip_and_shapes(fitted,steps):
    data,model=fitted;restored=json.loads(json.dumps(model,allow_nan=False))
    output=sg.predict(restored,.0009,"cosine",steps,data[0]["loss"][:5])
    assert tuple(output) == sg.METHODS and model["primary"] == "gain_ridge"
    assert all(type(v) is list and len(v) == 16 and all(type(x) is float and np.isfinite(x) and x >= 0 for x in v)
               for v in output.values())
    assert output == sg.predict(model,.0009,"cosine",steps,data[0]["loss"][:5])


def test_fit_order_architecture_invariance_and_no_caller_mutation(fitted):
    data,model=fitted;before=deepcopy(data)
    assert sg.fit(list(reversed(data))) == model
    changed=deepcopy(data)
    for r in changed:r["architecture"]="gru"
    refit=sg.fit(changed)
    assert refit["ridge"] == model["ridge"] and refit["normalization"] == model["normalization"]
    assert refit["neighbors"] == model["neighbors"]
    assert sg.predict(refit,.0009,"flat",6400,data[0]["loss"][:5]) == sg.predict(model,.0009,"flat",6400,data[0]["loss"][:5])
    assert data == before


def test_no_speed_control_ignores_intermediate_losses(fitted):
    data,model=fitted;prefix=data[0]["loss"][:5];changed=prefix.copy()
    changed[1:4]=[3.8,3.1,2.9]
    before=sg.predict(model,.0009,"flat",6400,prefix)
    after=sg.predict(model,.0009,"flat",6400,changed)
    assert before["gain_ridge_no_speed"] == after["gain_ridge_no_speed"]
    assert before["gain_ridge"] != after["gain_ridge"]


def test_preprocessing_uses_prefix_only(fitted):
    data,model=fitted;changed=deepcopy(data)
    for r in changed:r["loss"][5:]=[.5]*16
    refit=sg.fit(changed)
    assert refit["normalization"] == model["normalization"]
    assert refit["neighbors"]["embedding"] == model["neighbors"]["embedding"]
    assert refit["ridge"] != model["ridge"]


def test_predict_does_not_mutate_or_refit(fitted):
    data,model=fitted;before=deepcopy(model)
    sg.predict(model,.002,"cosine",12800,[4.,3.9,3.7,3.5,3.3])
    assert model == before
    with pytest.raises(TypeError):sg.predict(model,.001,"flat",6400,[4.]*5,future=[1.]*16)
    with pytest.raises(TypeError):sg.predict(model,.001,"flat",6400,[4.]*5,architecture="tcn")


def test_remaining_gain_sign_and_fixed_shrinkage():
    data=rows()
    for r in data:r["loss"]=[4.]*5+[3.]*16
    model=sg.fit(data);output=sg.predict(model,.001,"flat",6400,[4.]*5)
    for values in output.values():np.testing.assert_allclose(values,[3.]*16,rtol=0,atol=1e-12)
    for r in data:r["loss"]=[4.]*5+[4.5]*16
    output=sg.predict(sg.fit(data),.001,"flat",6400,[4.]*5)
    for values in output.values():np.testing.assert_allclose(values,[4.5]*16,rtol=0,atol=1e-12)


def test_neighbor_boundary_ties_do_not_select_by_future_gain():
    data=rows()
    for i,r in enumerate(data):
        r["loss"]=[4.]*5+[2.+.1*(i%6)]*16
    model=sg.fit(data)
    prefix=[4.]*5
    first=sg.predict(model,.0004,"flat",1600,prefix)
    other=sg.predict(sg.fit(list(reversed(data))),.0004,"flat",1600,prefix)
    assert first == other


@pytest.mark.parametrize("problem",("future_field","unknown_arch","wrong_horizon","missing_horizon","missing_schedule","loss_nan","loss_short","negative","bool_lr"))
def test_strict_training_validation(problem):
    data=rows()
    if problem == "future_field":data[0]["future"]=[1.]*16
    elif problem == "unknown_arch":data[0]["architecture"]="rope_decoder"
    elif problem == "wrong_horizon":data[0]["steps"]=6400
    elif problem == "missing_horizon":data=[r for r in data if r["steps"] == 1600]
    elif problem == "missing_schedule":data=[r for r in data if r["schedule"] == "flat"]
    elif problem == "loss_nan":data[0]["loss"][0]=float("nan")
    elif problem == "loss_short":data[0]["loss"].pop()
    elif problem == "negative":data[0]["loss"][0]=-1.
    elif problem == "bool_lr":data[0]["lr"]=True
    with pytest.raises(ValueError):sg.fit(data)


@pytest.mark.parametrize("bad",([4.]*21,[4.]*4,[4.,3.,2.,1.,float("inf")],[4.,3.,2.,1.,-1.]))
def test_strict_five_point_inference(fitted,bad):
    with pytest.raises(ValueError):sg.predict(fitted[1],.001,"flat",6400,bad)
