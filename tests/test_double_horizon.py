from copy import deepcopy
import math

import numpy as np
import pytest

from tdmodel import double_horizon as dh


def means(count=4):
    rates = {2: (.0003,.0027), 4: (.0003,.0006,.0013,.0027),
             6: (.0003,.0005,.0008,.0012,.0018,.0027)}[count]
    return [dict(lr=lr,schedule=s,loss=(4.-.0003*dh.SOURCE_STEPS+.02*math.log(lr/.0003)+.03*(s == "cosine")).tolist())
            for lr in rates for s in ("flat","cosine")]


def visible(lr=.000853, schedule="cosine"):
    return dict(architecture="gru",lr=lr,schedule=schedule,loss=[4.,3.9,3.8,3.7,3.6],
                state=[{key: .2 for key in dh.STATE_KEYS} for _ in range(4)])


@pytest.mark.parametrize("count",(2,4,6))
@pytest.mark.parametrize("lr",(.00041,.000853,.00143,.0021))
def test_all_support_sizes_target_rates_and_finite_contract(count,lr):
    output=dh.predict(means(count),visible(lr))
    assert tuple(output) == dh.METHODS
    assert all(len(values) == 16 and all(type(v) is float and math.isfinite(v) and v >= 0 for v in values)
               for values in output.values())


def test_physical_step_alignment_and_flat_tail_are_distinct_from_fractional():
    data=means(2);v=visible(data[0]["lr"],"flat");curve=np.array(data[0]["loss"])
    v["loss"] = curve[::2][:5].tolist()
    output=dh.predict(data,v)
    np.testing.assert_array_equal(output["doubled_fractional"],curve[5:])
    np.testing.assert_array_equal(output["doubled_physical_flat"][:6],curve[10:21:2])
    np.testing.assert_array_equal(output["doubled_physical_log"][:6],curve[10:21:2])
    assert output["doubled_physical_flat"][6:] == [curve[-1]]*10
    assert output["doubled_physical_log"][-1] < curve[-1]


def test_log_lr_interpolation_and_declared_blend():
    data=means(2);v=visible(math.sqrt(.0003*.0027),"flat")
    output=dh.predict(data,v)
    expected=np.mean([r["loss"][5:] for r in data if r["schedule"] == "flat"],axis=0)
    np.testing.assert_allclose(output["doubled_fractional"],expected,atol=1e-14,rtol=0)
    np.testing.assert_allclose(output["doubled_blend"],.5*np.array(output["doubled_fractional_decay"])
        +.25*np.array(output["doubled_physical_flat"])+.25*np.array(output["doubled_physical_log"]),atol=0,rtol=0)


def test_architecture_and_state_invariance_and_no_input_mutation():
    data=means();v=visible();before=deepcopy((data,v));expected=dh.predict(data,v)
    for arch in ("lstm","tcn"):
        changed=deepcopy(v);changed["architecture"]=arch
        for item in changed["state"]:
            item.update({key:-999. for key in item})
        assert dh.predict(list(reversed(data)),changed) == expected
    assert (data,v) == before


def test_offset_is_single_fixed_cutoff_and_decays_as_declared():
    data=means(2);v=visible(.0003,"flat");base=dh.predict(data,v)
    v["loss"][-1] += .2;changed=dh.predict(data,v)
    np.testing.assert_allclose(np.array(changed["doubled_fractional_anchor"])-base["doubled_fractional_anchor"],.2)
    np.testing.assert_allclose(np.array(changed["doubled_fractional_decay"])-base["doubled_fractional_decay"],.2*640/dh.QUERY_STEPS)
    assert changed["doubled_fractional"] == base["doubled_fractional"]


def test_robust_tail_caps_large_positive_and_negative_trends():
    for direction in (-1,1):
        curve=20+direction*.005*dh.SOURCE_STEPS
        query=dh._tail(curve,dh.SOURCE_STEPS,dh.QUERY_STEPS)
        delta=query[-1]-curve[-1]
        assert dh.TAIL_CHANGE_PER_DOUBLING[0]-1e-12 <= delta <= dh.TAIL_CHANGE_PER_DOUBLING[1]+1e-12
    curve=4-.1*np.log(np.maximum(dh.SOURCE_STEPS,1.))
    original=dh._tail(curve,dh.SOURCE_STEPS,dh.QUERY_STEPS)
    disturbed=curve.copy();disturbed[-5]+=5
    changed=dh._tail(disturbed,dh.SOURCE_STEPS,dh.QUERY_STEPS)
    assert changed[-1] == pytest.approx(original[-1],abs=1e-12)


def test_lr_clock_uses_schedule_even_when_source_curves_identical():
    data=means(2)
    for row in data:row["loss"]=(4.-.0003*dh.SOURCE_STEPS).tolist()
    flat=dh.predict(data,visible(schedule="flat"));cosine=dh.predict(data,visible(schedule="cosine"))
    for method in dh.METHODS:
        if method != "doubled_lr_clock": assert flat[method] == cosine[method]
    assert flat["doubled_lr_clock"] != cosine["doubled_lr_clock"]
    assert dh._clock([1600],1600,"flat")[0] == 1560.5


@pytest.mark.parametrize("horizon",(1600,3200))
@pytest.mark.parametrize("schedule",("flat","cosine"))
def test_clock_matches_actual_engine_learning_rate_formula(horizon,schedule):
    from tdmodel.branching import Engine
    # Exercise the actual scheduler without constructing a Torch model or GPU.
    engine=object.__new__(Engine)
    engine.config={"training":dict(steps=horizon,warmup_steps=horizon//20,
                    final_lr_ratio=1. if schedule == "flat" else .1),
                   "optimizer":{"learning_rate":.001}}
    engine.action={"lr_multiplier":1.}
    factors=[]
    for step in range(horizon):
        engine.step=step
        factors.append(engine.learning_rate()/.001)
    expected=np.r_[0.,np.cumsum(factors)]
    actual=dh._clock(np.arange(horizon+1),horizon,schedule)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)


@pytest.mark.parametrize("problem",("future","horizon","wrong_prefix","missing_state","unknown_arch","outside","nan","negative","bool","duplicate","missing_schedule","source_extra"))
def test_rejects_invalid_or_leaking_inputs(problem):
    data=means();v=visible()
    if problem == "future":v["future"]=[1.]*16
    elif problem == "horizon":v["steps"]=6400
    elif problem == "wrong_prefix":v["loss"].append(2.)
    elif problem == "missing_state":v["state"].pop()
    elif problem == "unknown_arch":v["architecture"]="transformer"
    elif problem == "outside":v["lr"]=.003
    elif problem == "nan":v["loss"][0]=float("nan")
    elif problem == "negative":data[0]["loss"][2]=-1.
    elif problem == "bool":v["lr"]=True
    elif problem == "duplicate":data[-1]=deepcopy(data[0])
    elif problem == "missing_schedule":data[-1]["schedule"]="flat"
    elif problem == "source_extra":data[0]["run_id"]="forbidden"
    with pytest.raises(ValueError):dh.predict(data,v)


def test_extreme_finite_losses_still_produce_finite_predictions():
    data=means(2);v=visible()
    for row in data:row["loss"]=[float(np.finfo(float).max) if i%2 else 0. for i in range(21)]
    v["loss"]=[float(np.finfo(float).max)]*5
    result=dh.predict(data,v)
    assert all(math.isfinite(x) and x >= 0 for values in result.values() for x in values)
