import pytest
import numpy as np

from scripts import hybrid_one_reference as single
from tdmodel import hybrid_study


def test_one_donor_excludes_the_whole_rate():
    rows=hybrid_study.design("targets")
    refs=single.choose(rows)
    assert len(refs)==6
    assert len([r for r in rows if r["lr"]!=single.DONOR_RATE])==60
    assert {r["seed"] for r in refs.values()}=={154030}
    with pytest.raises(ValueError):single.choose(rows+list(refs.values()))


def test_bias_and_physical_offset():
    donor=dict(single.choose(hybrid_study.design("targets"))["lstm","flat"],loss=[3.0]*21)
    visible=dict(architecture="lstm",lr=.0005,schedule="flat",loss=[4.]*5,state=[{}]*4)
    base={m:[2.]*16 for m in [*single.CONTROLS,"doubled_lr_clock"]}
    out=single.correct(donor,base,visible,base,3200)
    assert out["correct_hybrid_primary"]==[3.]*16
    assert out["donor_gain"]==[4.]*16
    np.testing.assert_allclose(out["correct_clock"],3.-4/single.STEPS)
    assert "correct_clock" not in single.correct(donor,base,visible,base,1600)
    assert out["recipe_1600"]==[2.]*16
    for bad in (dict(architecture="tcn"),dict(schedule="cosine"),dict(lr=single.DONOR_RATE),
                dict(future_loss=1.),dict(loss=[3.]*21)):
        with pytest.raises(ValueError):single.correct(donor,base,dict(visible,**bad),base,3200)
