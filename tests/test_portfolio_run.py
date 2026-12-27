from pathlib import Path

import pytest
from scripts import portfolio_run as pr


@pytest.mark.parametrize("block", ["A","B"])
def test_parallel_ledger(block):
    panels, rows = pr.design(block)
    plan = dict(panels=panels,rows=rows)
    assert len(rows) == 128 and len(panels) == 32
    gate = dict(rankings=dict(reversal_split=panels))
    for stage in pr.STAGES:
        work = pr.allocation(plan,stage,gate)
        assert len({sum(rows[i]["steps"] for i in part) for part in work}) == 1
        assert all(set(p[-2] for p in part)=={str(j//4)} for j,part in enumerate(work))
        assert len(set(sum(work,[]))) == (128 if stage in ("prefix","test") else 64)
    assert sorted(sum((sum(pr.allocation(plan,stage,gate),[]) for stage in ("selected","rest")),[]))==sorted(rows)


def test_rank_uses_exact_old_model():
    repo = Path("reports/reversal-2026-12-27")
    x = pr.read(repo/"issued.json")["inputs"]
    model = dict(old=pr.read(pr.FROZEN), new=pr.rp.fit())
    plan = pr.read(repo/"plan.json")
    prior = pr.read(repo/"gate.json")["rankings"]
    for p,ids in plan["panels"].items():
        panel = {i:x[i] for i in ids}
        order,_ = pr.rank(model,panel,plan["rows"][ids[0]]["architecture"])
        assert len(order)>=50
        for name in ("reversal_split","reversal_no_reuse","gap_ratio"):
            assert order[name]==prior[name][p]
    panel[ids[0]]["validation"].append(.5)
    with pytest.raises(ValueError):
        pr.rank(model,panel,"ema_ssm")
