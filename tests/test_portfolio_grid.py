import numpy as np
import pytest

from scripts import portfolio_analysis as pa, portfolio_grid as grid, portfolio_run as pr


def test_log_linear_transfer_and_extrapolation():
    r = np.log(pr.RATES)
    loss = np.stack([r, 2*r+1])
    for scale in grid.SCALES:
        shifted = np.array(pr.RATES)*scale
        assert np.allclose(grid.interpolate(loss, shifted), loss+np.log(scale)*np.array([[1], [2]]))


def test_full_grid_issue_and_budget_accounting():
    panels, rows = grid.design("E")
    assert len({x["seed"] for x in rows.values()}) == 16
    assert len(rows) == 128
    plan = dict(panels=panels, rows=rows)
    fit = grid.fit()
    gate = {"rankings": {}}
    for p,ids in panels.items():
        shift = grid.SCALES[int(p[1:3])%2]
        assert sorted(rows[i]["lr"] for i in ids) == [round(rate*shift, 7) for rate in pr.RATES]
        panel = {i: dict(train=[5.7, 2.2, 2., 1.9, 1.8], validation=[5.7, 2.2, 2.1, 2., 2.+j*.01],
                         **{k: rows[i][k] for k in pr.gf.INPUT_KEYS-{"train", "validation"}})
                 for j,i in enumerate(ids)}
        orders, _ = grid.rank(fit, panel, rows[ids[0]]["architecture"])
        assert len(orders)==82
        for name,order in orders.items():
            assert sorted(order)==ids
            gate["rankings"].setdefault(name, {})[p]=order
    for stage in pr.STAGES:
        work=pr.allocation(plan, stage, gate)
        assert {len(chunk) for chunk in work} == ({16} if stage in ("prefix", "test") else {8})
    dummy = {i:dict(validation=[2.]*21,test=2.) for i in rows}
    assert pa.substitutions(plan,gate,dummy)["early"]["corpus"]["comparisons"] == 32
    trials = pa.trials(plan,gate,dummy)
    assert pa.comparison(trials,1,"grid_local","rp_local")["cells"] == 8
    assert trials["E000"]["budgets"]["2"]["direct_grid_recipe"]["fraction"]==.5
    with pytest.raises(ValueError):
        grid.design("A")
