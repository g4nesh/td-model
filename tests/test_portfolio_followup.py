import pytest

from scripts import portfolio_followup as f


def test_joint_replay_binds_missing_import_only_during_scoring(tmp_path, monkeypatch):
    from scripts import portfolio_cross as cross
    from tdmodel import portfolio_trajectory

    calls = []
    monkeypatch.delattr(cross, "pt", raising=False)
    monkeypatch.setattr(cross, "score_paths", lambda path: calls.append((path, cross.pt)))
    f.score_joint_paths(tmp_path)
    assert calls == [(tmp_path / "F", portfolio_trajectory)]
    assert not hasattr(cross, "pt")


def fixture(n=8):
    plan = dict(rows={},panels={})
    gate = {"rankings":{m:{} for m in ("rp_local", *f.VOTES)}}
    for idx in range(n):
        p = f"A{idx//2:02}{idx%2}"
        ids = [p+i for i in "abcd"]
        plan["panels"][p] = ids
        for i in ids:
            plan["rows"][i] = {"steps":2560 if idx<4 else 5120}
        for name,orders in gate["rankings"].items():
            orders[p] = ids if name=="rp_local" or idx%2==0 else ids[::-1]
    return plan,gate


def test_balanced_fixed_horizon_and_no_outcome_access():
    plan, gate = fixture()
    decision = f.allocation(plan,gate)
    for p, d in decision.items():
        assert len(d["confidence"])==1+int(p[-1])
        assert d["confidence"]==gate["rankings"]["rp_local" if p.endswith("0") else "guarded"][p][:1+int(p[-1])]
    for n in (2560,5120):
        group = [p for p,ids in plan["panels"].items() if plan["rows"][ids[0]]["steps"]==n]
        assert sum(len(decision[p]["hash_only"]) for p in group)==6
    plan["panels"] = dict(reversed(list(plan["panels"].items())))
    assert f.allocation(plan,gate)==decision
    with pytest.raises(ValueError):
        f.allocation(*fixture(7))


def test_grouped_grid_comparison():
    d = {f"E{i:02}{r}":{"a":{"regret":.1*(i%2)},"b":{"regret":.2}} for r in range(2) for i in range(16)}
    a = f.paired(d,"a","b")
    assert a["better"]==32 and a["settings"]==8
    assert a["interval"]==pytest.approx([-.15,-.15])
