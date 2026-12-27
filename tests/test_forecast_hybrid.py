from pathlib import Path
import math
import shutil

import pytest
from scripts.forecast_hybrid import BUNDLE, forecast
from tdmodel.horizon_metrics import read


@pytest.mark.parametrize("steps",[1600,3200])
def test_prefix_only(steps,tmp_path):
    x=read(BUNDLE/"example-prefix.json")
    x.update(steps=steps)
    for name in ("lock","legacy","model","plan","double-plan"):
        shutil.copy(BUNDLE/(name+".json"),tmp_path)
    for method in ("frozen_20","pca","hybrid_primary","reference_decay"):
        out=forecast(x,method,tmp_path)
        assert out["observations"][-1]==steps//5
        assert [p["step"] for p in out["forecast"]]==list(range(steps//4,steps+1,steps//20))
        assert all(math.isclose(math.exp(p["nll"]),p["byte_perplexity"]) for p in out["forecast"])
    with pytest.raises(ValueError):forecast(dict(x,future_loss=1.))
    with pytest.raises(ValueError):forecast(dict(x,loss=x["loss"]+[2.]))
    with pytest.raises(ValueError):forecast(dict(x,steps=800))
    with pytest.raises(ValueError):forecast(x,"fake_method")
    (tmp_path/"model.json").write_text("{}")
    with pytest.raises(ValueError,match="Changed model"):forecast(x,bundle=tmp_path)


def test_progress_uses_only_validation_losses():
    prefix=read(BUNDLE/"example-progress.json")
    result=forecast(prefix,"joint_offset")
    assert result["study_evaluation"]=="sealed at 20%"
    assert result["observations"]==[0,160,320,480,640]
    assert result["forecast"][-1]["step"]==3200
    assert abs(result["shift_at_cutoff_updates"])<=320
    assert .00031<=result["effective_rate"]<=.00265
    assert forecast(dict(prefix,steps=1600),"joint_offset")["study_evaluation"]=="offline prefix replay"
    with pytest.raises(ValueError):forecast(prefix)
    for k,v in [("lr",True),("future",1.),("loss",prefix["loss"]+[1]),("architecture","other")]:
        with pytest.raises(ValueError):forecast(dict(prefix,**{k:v}),"joint_offset")


def test_retrospective_rule_is_explicit():
    result=forecast(read(BUNDLE/"example-progress.json"),"adaptive")
    assert result["study_evaluation"].startswith("retrospective")
    assert result["shift_limit_updates"] in (240,480)
    assert abs(result["shift_at_cutoff_updates"])<=result["shift_limit_updates"]
