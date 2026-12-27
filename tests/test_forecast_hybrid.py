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
