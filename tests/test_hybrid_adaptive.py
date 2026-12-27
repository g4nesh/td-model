import pytest
from tdmodel.hybrid_study import DONORS
from scripts.hybrid_adaptive import adaptive


def test_adaptation_uses_only_the_supplied_schedule_and_prefix():
    means=[dict(lr=r,schedule=s,loss=[value]*21) for s,value in (("flat",2.),("cosine",1.)) for r in DONORS]
    for loss,expected in ((2.,12),(1.9,24),(2.1,12)):
        prefix=[5.,4.,3.,2.5,loss]
        value=adaptive(means,.001,"flat",prefix)
        assert value["limit_eighths"]==expected
        assert len(value["prediction"])==16
        assert adaptive(means,.001,"cosine",prefix)["limit_eighths"]==12
        with pytest.raises(ValueError):adaptive(means,.001,"flat",prefix+[1.])
