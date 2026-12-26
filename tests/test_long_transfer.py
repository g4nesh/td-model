import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tdmodel import long_transfer as transfer
from tdmodel.horizon_collect import plans
from tdmodel.horizon_metrics import validate_plan
from tdmodel.trajectory_collect import observation_steps


def test_fresh_matched_panel():
    rows = validate_plan(transfer.plan())
    parent = [row for group in plans().values() for row in group]
    assert len(rows) == 40
    assert len({r["lr"] for r in rows}) == 10
    for field in ("seed","lr","run_id"):
        assert not {r[field] for r in rows}.intersection(p[field] for p in parent)
    assert len({r["seed"] for r in rows}) == 20
    for r in rows:
        assert r["steps"] == 1200 and r["wd"] == .075
        assert observation_steps(r["steps"])[0] == [0,12,30,60]
        assert {p["schedule"] for p in rows if p["seed"]==r["seed"]} == {"flat","cosine"}


def test_rejects_changed_panel_before_loading_training_data():
    with TemporaryDirectory() as path:
        root = Path(path)
        rows = transfer.plan()
        rows[0]["lr"] *= 2
        (root/"plan.json").write_text(json.dumps(rows))
        with pytest.raises(ValueError, match="Invalid collection"):
            transfer.collect(root,"prefix",0,root)


def test_refuses_post_hoc_forecast_and_unknown_predictor():
    with TemporaryDirectory() as path:
        root = Path(path)
        p = root/"plan.json"
        p.write_text(json.dumps(transfer.plan()))
        with pytest.raises(ValueError,match="Wrong panel or frozen model"):
            transfer.issue(root,p)
        (root/"outcomes").mkdir()
        with pytest.raises(ValueError,match="Already resumed"):
            transfer.issue(root,p)


def test_routing_and_bias_direction(monkeypatch):
    from tdmodel import seed_transfer
    monkeypatch.setattr(transfer, "predict",lambda m,x:{"trajectories":{"blend":[2.]*19,"anchor_600":[3.]*19}})
    monkeypatch.setattr(seed_transfer, "corrections",lambda m,x:{"paired_scalar":[-.25]*19,"paired_state":[.25]*19})
    for s in ("flat","cosine"):
        params = {"bias":{s:{"blend":[.5]*19,"anchor_600":[-.5]*19}},"pairs":{}}
        out = transfer.extend({},{"schedule":s},params)
        assert out["routed"] == ([3.]*19 if s=="flat" else [2.]*19)
        assert out["blend_debiased"] == [1.5]*19
        assert out["paired_scalar"] == [3.25]*19
        assert out["paired_state"] == [3.75]*19
