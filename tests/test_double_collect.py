from pathlib import Path
import pytest

from tdmodel import double_collect as dc
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha


def test_design():
    rows=dc.design()
    assert len(rows)==len({r["run_id"] for r in rows})==24
    assert len({r["seed"] for r in rows})==4
    assert len(set(dc.methods()))==len(dc.methods())==29
    for prior in (dc.study.design("targets"),dc.study.design("development")):
        for name in ("lr","seed","run_id"):
            assert {r[name] for r in rows}.isdisjoint(r[name] for r in prior)


@pytest.mark.parametrize("fail",[True,False])
def test_lock_first_and_preserve_failures(tmp_path,monkeypatch,fail):
    r=dc.design()[0]
    rid=r["run_id"]
    for name in ("checkpoints","attempts","locks","targets"):
        (tmp_path/name).mkdir()
    seal=tmp_path/"locks"/(rid+"-640.json")
    calls=[]
    class Fake:
        def __init__(self):
            self.model=self
            self.curve=[dict(step=0,value=5.)]
            self.telemetry=[]
        def numel(self):
            return 1894320
        def parameters(self):
            return [self]
        def snapshot(self):
            return str(len(self.curve))
        def train_to(self,s):
            if s>640:
                assert read(seal)["checkpoint"]==file_sha(tmp_path/"checkpoints"/(rid+"-640.pt"))
                assert read(seal)["forecasts"]["test"] == [1.]*16
                if fail:
                    raise RuntimeError("interrupted")
            self.curve.append(dict(step=s,value=float(s)))
    def forecast(m,l,x):
        assert not seal.exists() and set(x)==dc.study.VISIBLE
        assert x["loss"]==[5.,160.,320.,480.,640.] and len(x["state"])==4
        calls.append(x)
        return {"test":[1.]*16}
    monkeypatch.setattr(dc.engine,"engine",lambda *_:Fake())
    monkeypatch.setattr(dc.engine,"measure",lambda _: {})
    monkeypatch.setattr(dc,"_save_checkpoint",lambda p,s:Path(p).write_text(s))
    monkeypatch.setattr(dc,"predict",forecast)
    args=(tmp_path,{},{},r,0,"plan",{}, {})
    if fail:
        with pytest.raises(RuntimeError):dc.one(*args)
        assert read(tmp_path/"attempts"/(rid+".failed.json"))["error"]=="interrupted"
        assert not list((tmp_path/"targets").glob("*"))
    else:
        dc.one(*args)
        result = read(tmp_path/"targets"/(rid+".json"))
        assert result["status"]=="completed" and result["seal"]["sha256"]==file_sha(seal)
        assert len(result["loss"])==21 and set(result["checkpoints"])=={"640","3200"}
    assert len(calls)==1
    with pytest.raises(FileExistsError):dc.one(*args)


def test_fractional_methods_unchanged_if_bundle_present():
    root=Path("runs/hybrid-transfer-2026-12-27")
    if not (root/"model.json").exists():
        pytest.skip("Requires preserved long-run GRU bundle")
    model,legacy=dc.frozen(root)
    for a in dc.study.ARCHS:
        x=read(root/"locks"/"d0-gru-flat-0-320.json")["visible"]
        x.update(architecture=a,lr=dc.RATES[0])
        scores=dc.predict(model,legacy,x)
        assert {k:scores[k] for k in dc.study.methods()}==dc.study.predict(model,legacy,x)
        assert sorted(scores)==dc.methods()
        with pytest.raises(ValueError):
            dc.predict(model,legacy,dict(x,seed=1))
