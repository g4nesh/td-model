from collections import Counter
from tdmodel.architecture_collect import plan, SPECS, config
from tdmodel.architecture_issue import ROLES


def test_unseen_rates_and_matched_cells():
    target = plan("plan")
    donors = plan("calibration")
    assert (len(target),len(donors),len(plan("profile"))) == (64,24,4)
    for k in ("seed","lr","run_id"):
        assert not set(r[k] for r in target) & set(r[k] for r in donors+plan("profile"))
    assert set(Counter((r["seed"],r["lr"]) for r in target).values())=={8}
    for cell in SPECS:
        grid=[r for r in target if r["cell"]==cell]
        assert len(grid)==16 and len(set(r["params"] for r in grid))==1
        assert config(grid[0])["training"]["warmup_steps"]==40
        assert len({r["schedule"] for r in grid})==2


def test_information_budgets():
    assert len(ROLES)==15
    assert len([m for m in ROLES if m.startswith("donor_")])==5
    assert "donor_curve" in ROLES
