import numpy as np
import pytest

from tdmodel.horizon_anchor import exposure, projected


def test_effective_clock_and_tail():
    flat = exposure(400, "flat")
    for s in ("flat","cosine","linear"):
        v = exposure(400,s)
        assert np.allclose(v[:3],flat[:3]) and np.all(np.diff(v)>0)
    assert flat[-1] == pytest.approx(390.5)
    assert exposure(400,"cosine")[-1] == pytest.approx(exposure(400,"linear")[-1])
    loss = 2+flat**(-.5)
    assert np.allclose(projected(flat,loss,flat),loss)
    assert projected(flat,loss,np.array([780.]))[0] == pytest.approx(2+780**(-.5))
