import copy
import pytest
from scripts.simulation_results import staged_control, check_curve, compare, collect, fc, TEXT_SHA256


def test_stage_hides_rejected_and_uses_60_not_final():
    ids = list("abcdef")
    ranks = {r:[i]*16 for i,r in enumerate(ids)}
    runs = {r:dict(steps=6400,loss=[5.]*21) for r in ids}
    runs["d"]["loss"][12] = .1
    runs["d"]["loss"][-1] = 1.
    runs["a"]["loss"][-1] = 2.
    runs["b"]["loss"][12] = 3.
    runs["b"]["loss"][-1] = 3.
    result = staged_control({"p":ids},runs,ranks)
    assert result["per_panel"]["p"]["at_60"] == "b"
    assert result["mean_regret"]==2 and result["updates"]==17920


def test_matched_support_omits_other_four():
    truth = {r:[1.]*16 for r in "abcdef"}
    predictions = {"all":copy.deepcopy(truth),"short":{r:truth[r] for r in "ab"}}
    predictions["all"]["f"][-1]=8.
    actual = compare(truth,predictions,{"screen":{"p":["a","b"]}})
    assert actual["all"] == actual["short"] and actual["all"]["endpoint_mae"]==0


def test_bad_receipt_grid_and_lr():
    row = collect.work(0)[0]
    item = dict(row=row,worker=0,gpu="0",stage="prefix",status="completed",plan=fc.PLAN,gate=fc.PLAN,
        config=collect.se.config(row),parameters=collect.se.SPECS[row["architecture"]]["parameters"],
        data={k:dict(sha256=v) for k,v in TEXT_SHA256.items()},loss=[1.]*5,state=[{}]*4,
        telemetry=[dict(step=i*320,learning_rate=row["lr"]) for i in range(1,5)],
        started_utc="2026-01-01T00:00:00+00:00",completed_utc="2026-01-01T00:00:01+00:00",elapsed_s=1.)
    check_curve(item,row,"prefix",0)
    for bad in (dict(gate="changed"),dict(loss=[1.]*21),dict(gpu="1"),dict(worker=2),dict(state=[])):
        with pytest.raises(ValueError):
            check_curve(dict(item,**bad),row,"prefix",0)
    item["telemetry"][0]["learning_rate"] *= 2
    with pytest.raises(ValueError):
        check_curve(item,row,"prefix",0)
