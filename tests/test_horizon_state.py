import copy
import json

import numpy as np
import pytest

from tdmodel.horizon_state import CONTEXT_NAMES, METHODS, _schedule, _spline, forecast


def fixture():
    rows=[]
    for i in range(8):
        p=4.+i*.02
        rows.append(dict(run_id=f"train{i}",recipe=f"r{i//2}",lr=.001*(1+i%3),wd=.1,
                         steps=200 if i<4 else 400,schedule="flat" if i%2 else "cosine",seed=i,
                         prefix=[5.5,p+.3,p+.1,p],state={"grad_norm":.2+i*.01,"adam_norm":.01,"loss_std":1.},
                         future=[p-.1-.015*j for j in range(19)]))
    target=copy.deepcopy(rows[0]);target.pop("future");target.update(run_id="target",steps=800,lr=.0015,schedule="linear")
    return rows,target


def test_complete_finite_serializable_and_monotone():
    train,target=fixture();pred,params=forecast(train,[target])
    assert set(pred)==set(METHODS)
    assert all(len(values["target"])==19 and np.isfinite(values["target"]).all() for values in pred.values())
    assert np.all(np.diff(pred["surface_monotone"]["target"])<=1e-12)
    json.dumps(params,allow_nan=False)
    assert params["methods"]["surface_state"]["state_keys"]==sorted(target["state"])


def test_batch_invariance_and_inputs_not_mutated():
    train,target=fixture();before=copy.deepcopy((train,target));one,_=forecast(train,[target])
    other=copy.deepcopy(target);other.update(run_id="other",prefix=[7.,6.,5.,4.])
    other["state"]["grad_norm"]=10000.
    together,_=forecast(train,[other,target])
    assert all(one[m]["target"]==together[m]["target"] for m in METHODS)
    assert (train,target)==before


def test_targets_reject_future_and_missing_state():
    train,target=fixture()
    with pytest.raises(ValueError,match="future"):
        forecast(train,[dict(target,future=[1.]*19)])
    target["state"].pop("grad_norm")
    with pytest.raises(ValueError,match="schemas"):
        forecast(train,[target])


def test_ids_and_seeds_are_not_features():
    train,target=fixture();first,_=forecast(train,[target])
    target.update(run_id="renamed",recipe="unseen_label",seed=9999)
    second,_=forecast(train,[target])
    assert all(first[m]["target"]==second[m]["renamed"] for m in METHODS)


def test_natural_cubic_basis_has_linear_tails_and_linear_schedule_is_exact():
    knots=[1.,2.,3.,4.,5.]
    values=_spline(np.array([6.,7.,8.]),knots)
    assert np.allclose(values[2]-values[1],values[1]-values[0])
    factors,derivatives=_schedule({"schedule":"linear"},np.array([.05,1.]))
    assert np.allclose(factors,[1.,.1])
    assert np.allclose(derivatives,[-.9/.95,-.9/.95])


def test_constant_horizon_is_masked_before_query_interactions():
    train,target=fixture()
    _,params=forecast([row for row in train if row["steps"]==200],[target])
    for method in ("surface_log_nll", "surface_anchored", "surface_state"):
        assert not params["methods"][method]["context_mask_before_interactions"][CONTEXT_NAMES.index("log_horizon")]
