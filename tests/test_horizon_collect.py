
import pytest

from tdmodel.horizon_collect import plans, config, ScheduledEngine


def test_fresh_design():
    data = plans()
    panel = data["plan"]
    assert len({r["run_id"] for r in panel}) == len(panel) == 80
    assert len({r["recipe"] for r in panel}) == 10
    assert len({r["seed"] for r in panel}) == 40
    for r in panel:
        n = sum(s["seed"] == r["seed"] for s in panel)
        assert n == (1 if r["steps"] == 400 else 3)
    assert len(data["calibration"]) == 12
    assert {r["lr"] for r in panel}.isdisjoint(r["lr"] for r in data["calibration"])


def test_new_schedule():
    for row in plans()["plan"][:8:2]:
        e = ScheduledEngine.__new__(ScheduledEngine)
        e.config = config(row)
        e.action = {"lr_multiplier": 1.}
        e.step = row["steps"]//20 - 1
        assert e.learning_rate() == row["lr"]
        e.step = row["steps"]-1
        assert e.learning_rate() == pytest.approx(row["lr"]*(1 if row["schedule"] == "flat" else .1))
        if row["schedule"] == "linear":
            e.step = int(row["steps"]*.525)-1
            assert e.learning_rate() == pytest.approx(.55*row["lr"])
