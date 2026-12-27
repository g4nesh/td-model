import numpy as np
import pytest

from scripts.hybrid_progress import project
from scripts.hybrid_shift_sensitivity import candidates,LIMITS
from tdmodel.hybrid_study import DONORS


def test_frozen_alignment_and_zero_shift_match():
    means=[dict(lr=rate,loss=(5-np.log1p(np.arange(21)*300*rate)).tolist(),schedule="flat") for rate in DONORS]
    prefix=[5.,3.,2.9,2.1,1.6]
    args=means,.001,"flat",prefix
    variants=candidates(*args)
    reference,_=project(*args)
    for cap,key in ((0,"effective_rate_offset"),(16,"joint_offset")):
        np.testing.assert_allclose(variants[cap]["prediction"],reference[key])
    for k in LIMITS:
        assert abs(variants[k]["shift_eighths"])<=k
        assert len(variants[k]["prediction"])==16 and min(variants[k]["prediction"])>=0
    with pytest.raises(ValueError):candidates(means,.001,"flat",prefix+[.01])
