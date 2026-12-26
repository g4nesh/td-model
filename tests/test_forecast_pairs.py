import numpy as np
import pytest

from scripts.forecast_pairs import paired


def test_seed_swap_gain_and_no_tiebreak_credit():
    y=np.repeat([[2.],[3.],[5.],[4.]],19,axis=1)
    p=paired(y,y)
    assert p["swap_endpoint_gain"]==1 and p["gap_mae"]==0 and p["gap_sign"]==1
    assert paired(y[[1,0,3,2]],y)["swap_gain"]==-1
    flat=paired(y[[0,0,2,2]],y)
    assert flat["gap_sign"] is None and flat["swap_gain"]==0
    with pytest.raises(ValueError):
        paired(y[:-1],y[:-1])
