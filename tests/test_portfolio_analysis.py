import copy
import pytest

from scripts import portfolio_analysis as pa
from scripts import portfolio_run as pr
from scripts import portfolio_audit as audit


def example():
    ids = list("abcd")
    values = dict(a=.4,b=.3,c=.1,d=.2)
    traces = {i:dict(validation=[n]*20+[values[i]],test=.6-values[i]) for n,i in enumerate(ids)}
    return ids,traces


def test_racing_ties_and_no_suffix_access():
    ids,traces = example()
    for times,k,cost in [([(2,2),(8,1)],1,.4), ([(2,3),(6,2)],2,.6)]:
        assert pa.race(ids,traces,times)==(ids[:k],cost)
        clipped = copy.deepcopy(traces)
        for x in ids:
            clipped[x]["validation"]=clipped[x]["validation"][:times[-1][0]+1]
            del clipped[x]["test"]
        assert pa.race(ids,clipped,times)==(ids[:k],cost)
    with pytest.raises(ValueError):
        pa.race(ids,traces,[(4,3),(3,2)])


def test_exhaustive_test_penalty_is_not_an_oracle():
    ids,traces = example()
    full = pa.outcome(ids,ids,traces,1.)
    assert full["regret"]==0 and full["test_regret"]==pytest.approx(.3)
    pair = pa.outcome(ids,ids[:2],traces,.6)
    assert pair["test_retained"]==1 and pair["test_win"]==0
    assert pair["test_difference"]==pytest.approx(-.2)
    assert pair["regret"]==pytest.approx(.2)


def test_rank_transfer_prior_grid():
    # Mock test values exercise accounting only. This fixture never enters the actual reports.
    folder = pr.FROZEN.parent
    plan = pr.read(folder/"plan.json")
    inputs = pr.read(folder/"issued.json")["inputs"]
    model = dict(old=pr.read(pr.FROZEN),new=pr.rp.fit())
    gate = dict(rankings={})
    for panel,ids in plan["panels"].items():
        result,_ = pr.rank(model,{i:inputs[i] for i in ids},plan["rows"][ids[0]]["architecture"])
        for name,order in result.items():
            gate["rankings"].setdefault(name,{})[panel]=order
    traces = {i:dict(x,test=x["dense"]) for i,x in pr.read(folder/"trajectories.json").items()}
    details = pa.trials(plan,gate,traces)
    m = pa.summarize(details)["metrics"]["2"]
    assert m["reversal_split"]["retained"]==31/32
    assert m["direct_three_case"]["retained"]==1
    assert m["direct_three_case"]["fraction"]==.5
    assert m["race_10_30"]["fraction"]==.6
    assert pa.substitutions(plan,gate,traces)["reversal_split"]["seed"]["same_pair"]==1


def test_transfer_requires_exact_inventory(tmp_path):
    folder = tmp_path/"A"
    folder.mkdir()
    path = folder/"x"
    path.write_text("example")
    ledger = tmp_path/"hashes"
    ledger.write_text(pr.file_sha(path)+"  "+str(path))
    assert audit.manifest(folder,ledger)=={"x":pr.file_sha(path)}
    path.write_text("mismatch")
    with pytest.raises(ValueError):
        audit.manifest(folder,ledger)
