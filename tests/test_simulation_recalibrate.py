from copy import deepcopy
import pytest
from scripts.simulation_recalibrate import replay,predict_one


def test_opposite_architecture_sources_and_insulation():
    panels = {"A":["A1","A2"],"B":["B1","B2"],"C":["C1","C2"],"D":["D1","D2"]}
    runs = {k:dict(architecture="a" if p in "AB" else "b",schedule="flat" if k.endswith("1") else "cosine",
                 steps=6400 if p in "AC" else 12800,loss=[2.]*5+[1.]*16) for p,ids in panels.items() for k in ids}
    data = dict(panels=panels,runs=runs,predictions={m:{k:[1.5]*16 for k in runs} for m in ("adaptive","speed_area")})
    before = replay(data)
    edited = deepcopy(data)
    for p in "AB":
        for k in panels[p]:
            edited["runs"][k]["loss"][5:]=[9.]*16
    after = replay(edited)
    for split, result in before.items():
        for p in "AB":
            assert {k[0] for k in result["sources"][p]} == ({"C","D"} if split=="other_architecture" else {"C"})
            for m,forecast in result["predictions"].items():
                for k in panels[p]:
                    assert forecast[k]==after[split]["predictions"][m][k]
        assert result["scores"]["adaptive_schedule"]["suffix_mae"]==0
        assert result["predictions"]["schedule_mean"]["A1"]==[1.]*16
    with pytest.raises(ValueError):
        predict_one(dict(loss=[1.]*21,schedule="flat"),{},[])
