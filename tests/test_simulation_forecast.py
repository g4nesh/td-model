import json
import pytest

from scripts.simulation_frontier import decode, request, ORDERS
from tdmodel.simulation_collect import design, work, WORKERS
from tdmodel.simulation_forecast import screen, rank, SCREEN


def example():
    rows = design()
    panels = {p:[r["run_id"] for r in rows if r["panel"]==p] for p in "ABCD"}
    values = {r["run_id"]:[float(i+1)]*16 for i,r in enumerate(rows)}
    forecasts = {m:values for m in SCREEN}
    return dict(panels=panels, forecasts=forecasts, shortlists={"screen":screen(panels,forecasts)},
                inputs={r["run_id"]:dict(lr=r["lr"],schedule=r["schedule"],loss=[5.,4.,3.,2.,1.],
                        truth=999999) for r in rows})


def test_balanced_work_and_matched_seeds():
    rows = design()
    assert sorted(x["run_id"] for i in range(WORKERS) for x in work(i)) == sorted(x["run_id"] for x in rows)
    assert len(set(r["seed"] for r in rows))==4
    for panel in "ABCD":
        task = [x for x in rows if x["panel"]==panel]
        assert len({(x["architecture"],x["steps"],x["seed"]) for x in task}) == 1
        assert len({(x["lr"],x["schedule"]) for x in task})==6
        for gpu in range(2):
            assert sum(x["panel"]==panel for i in range(gpu,WORKERS,2) for x in work(i))==3


def test_select_and_mask():
    issued = example()
    assert issued["shortlists"]["screen"] == rank(issued["panels"],issued["forecasts"]["adaptive"])
    for order in ORDERS:
        raw = request(issued,"raw",order)
        aided = request(issued,"assisted",order)
        short = request(issued,"short",order)
        assert "999999" not in raw["prompt"] + aided["prompt"]
        assert "estimates" not in raw["prompt"] + short["prompt"]
        assert "estimates" in aided["prompt"]
        assert len(raw["mapping"])==24 and raw["mapping"]==aided["mapping"]
        assert len(short["mapping"])==8 and short["mapping"].items() <= raw["mapping"].items()
        assert set(short["mapping"].values())=={p+n for p in "ABCD" for n in "12"}


def test_decode():
    assert decode(json.dumps({"alias":[2.]*16}),{"alias":"A1"}) == {"A1":[2.]*16}
    for bad in ('{}', '{"alias":[],"alias":[]}', '{"alias":[1]}', json.dumps({"alias":[True]*16}),
                json.dumps({"alias":[float("nan")]*16}), json.dumps({"alias":[-1]*16})):
        with pytest.raises(ValueError):
            decode(bad,{"alias":"A1"})
