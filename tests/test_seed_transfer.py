from copy import deepcopy
import itertools
import json

import numpy as np
import pytest

from tdmodel import seed_transfer as st


def rows():
    return [dict(run_id=f"r{i}-{j}-{schedule}-{seed}", recipe=f"r{i}-{j}", lr=.001*(i+1),
                 wd=wd, steps=800, schedule=schedule, seed=seed, status="completed",
                 prefix=[4.,3.9,3.8,3.7], future=[3.-q*.01+seed*.05 for q in range(19)],
                 state={"loss_mean":3.7,"loss_std":.2,"grad_norm":.5+seed*.1,"adam_m_norm":.01+seed*.001})
            for i,j,schedule,seed in itertools.product(range(5),range(2),("flat","cosine"),(0,1))
            for wd in [(.05,.2)[j]]]


def visible(row):
    return {k:deepcopy(row[k]) for k in st.VISIBLE}


def test_paired_state_signal_single_context_and_json_roundtrip():
    data=rows();before=deepcopy(data);model=st.fit(data)
    v=visible(data[1]);v["steps"]=1200
    result=st.corrections(json.loads(json.dumps(model)),v)
    assert set(result)=={"paired_scalar","paired_state"}
    assert result["paired_scalar"]==[0.]*19
    assert np.all(np.array(result["paired_state"])>0)
    assert np.max(abs(np.array(result["paired_state"]))) <= .25*2*.05+1e-14
    assert data==before
    assert "loss_mean" not in model["fields"]["loss"]


def test_reference_clipping_and_no_companion_required():
    data=rows();model=st.fit(data);v=visible(data[1]);v["lr"]=.00001
    clipped=st.corrections(model,v);v["lr"]=.001
    assert clipped==st.corrections(model,v)
    v["future"]=[99.]*19
    with pytest.raises(ValueError,match="visible fields"):st.corrections(model,v)


def test_scalar_control_ignores_internal_state_changes():
    data=rows();model=st.fit(data);v=visible(data[1]);first=st.corrections(model,v)
    v["state"]["grad_norm"]+=100
    later=st.corrections(model,v)
    assert first["paired_scalar"]==later["paired_scalar"]


@pytest.mark.parametrize("kind",["missing","wrong_horizon","duplicate_seed","schema","nonfinite"])
def test_reject_invalid_training(kind):
    data=rows()
    if kind=="missing":data.pop()
    elif kind=="wrong_horizon":data[0]["steps"]=1200
    elif kind=="duplicate_seed":data[0]["seed"]=1
    elif kind=="schema":data[0]["state"]["grad_extra"]=1.
    else:data[0]["future"][0]=float("nan")
    with pytest.raises(ValueError):st.fit(data)


def test_unknown_schedule_fails_and_order_is_deterministic():
    data=rows();first=st.fit(data);second=st.fit(list(reversed(data)))
    assert first==second
    v=visible(data[0]);v["schedule"]="linear"
    with pytest.raises(ValueError,match="flat/cosine"):st.corrections(first,v)
