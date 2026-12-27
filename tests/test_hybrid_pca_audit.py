import pytest
import numpy as np
from scripts.hybrid_pca_audit import decompose
from scripts.forecast_hybrid import BUNDLE
from tdmodel.horizon_metrics import read
from tdmodel.hybrid_study import legacy_predict


def test_clipping_keeps_model_and_separates_effects():
    model=read(BUNDLE/"legacy.json")
    x=read(BUNDLE/"example-prefix.json")
    del x["steps"]
    original=legacy_predict(model,x)["pca"]
    result=decompose(model["extra"],x)
    out=result["forecasts"]
    np.testing.assert_allclose(out["pca"],original)
    assert all(len(v)==16 and min(v)>=0 for v in out.values())
    assert len(out)==6
    assert max(map(abs,result["loss_z"]))>3
    assert out["clip_loss"]!=out["pca"]
    assert out["neutral_loss"]!=out["neutral_pc"]
    assert original==legacy_predict(model,x)["pca"]
    with pytest.raises(ValueError):decompose(model["extra"],dict(x,future=1))
