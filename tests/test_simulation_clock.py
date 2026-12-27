import numpy as np
import pytest
from scripts.simulation_clock import POWERS, clock, project

FIT = {str(p):dict(intercept=.2,slope=0.) for p in POWERS}


def test_schedule_and_gain_sign():
    a,u = clock(6400,"flat",.5)
    b,v = clock(6400,"cosine",.5)
    assert len(a)==len(b)==21 and a[1]==b[1] and a[-1]>b[-1]
    assert u[1]==v[1]==u[-1]==1. and abs(v[-1]-.1)<1e-10
    # If all visible change equals the LR effect alone, continue only that effect.
    loss = (2.+.2*v[:5]).tolist()
    result = project(FIT,.001,"cosine",6400,loss)
    for m in ("speed_decay","speed_sqrt","speed_area"):
        np.testing.assert_allclose(result[m],2.+.2*v[5:])
    assert len(result["speed_only"])==16


def test_power_recovery_and_leakage():
    t=np.arange(1,21,dtype=float)
    ys = (1.3+t**(-.4)).tolist()
    pred = project(FIT,.001,"flat",12800,[5.]+ys[:4])
    np.testing.assert_allclose(pred["speed_only"],ys[4:])
    with pytest.raises(ValueError):
        project(FIT,.001,"flat",12800,[5.]+ys[:5])
