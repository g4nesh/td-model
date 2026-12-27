import json
from pathlib import Path

import numpy as np
import pytest

from tdmodel import hybrid_collect as hc, hybrid_study as hs
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json


def test_factorial():
    dev, targets = hs.design("development"), hs.design("targets")
    assert len(dev) == 16 and len(targets) == 72
    for k in ("lr","seed","run_id"):
        assert not set(r[k] for r in dev).intersection(r[k] for r in targets)
    assert all(r["architecture"] == "gru" for r in dev)
    for rate in hs.RATES:
        seeds = [{r["seed"] for r in targets if (r["lr"],r["architecture"],r["schedule"]) == (rate,a,s)}
                 for a in hs.ARCHS for s in ("flat","cosine")]
        assert all(len(v) == 2 and v == seeds[0] for v in seeds)
    assert len(hs.methods()) == 19


def test_power_floor_and_recovery():
    assert hs.power([5.0]+[3.]*4) == [3.]*16
    data = 2. + np.arange(1.,21.)**-.5
    np.testing.assert_allclose(hs.power([5.,*data[:4]]), data[4:], atol=1e-10)
    assert min(hs.power([5.,3.5,2.5,1.,.2])) >= 0


def test_legacy_reject_misleading_inputs():
    with pytest.raises(ValueError,match="prefix"):
        hs.legacy_predict({},dict(seed=1,architecture="tcn",lr=.001,schedule="cosine",loss=[],state=[]))


def test_forecasts_saved_before_future(tmp_path,monkeypatch):
    record = hs.design("targets")[0]
    plan = dict(targets=[record])
    rid = record["run_id"]
    seal = tmp_path/"locks"/(rid+"-320.json")
    class Engine:
        def __init__(self):
            self.curve = [{"step":0, "value":5.}]
            self.model, self.telemetry = self, []
        def parameters(self):
            return [self]
        def numel(self):
            return 1894320
        def snapshot(self):
            return str(len(self.curve))
        def train_to(self,step):
            if step > 320:
                assert read(seal)["forecasts"]["test"] == [2.]*16
                assert read(seal)["checkpoint"] == file_sha(tmp_path/"checkpoints"/(rid+"-320.pt"))
            self.curve.append({"step":step,"value":float(step)})
    calls = []
    def predict(model,legacy,x):
        assert x["loss"] == [5.,80.,160.,240.,320.] and len(x["state"]) == 4
        assert set(x) == hs.VISIBLE and not seal.exists()
        calls.append(x)
        return {"test":[2.]*16}
    monkeypatch.setattr(hc,"bound",lambda *_:plan)
    monkeypatch.setattr(hc,"models",lambda *_:({},{}))
    monkeypatch.setattr(hc,"load_data",lambda *_:(None,{}))
    monkeypatch.setattr(hc.he,"measure",lambda _: {})
    monkeypatch.setattr(hc.he,"engine",lambda *_:Engine())
    monkeypatch.setattr(hc,"_save_checkpoint",lambda path,s:Path(path).write_text(s))
    monkeypatch.setattr(hs,"predict",predict)
    hc.init(tmp_path,"sha")
    hc.collect(tmp_path,"sha","targets",0,"lock")
    assert len(calls) == 1
    with pytest.raises(FileExistsError):
        hc.collect(tmp_path,"sha","targets",0,"lock")
    seal.write_text("{}")
    with pytest.raises(ValueError,match="Seal mismatch"):
        hc.combine(tmp_path,"sha","lock")


def test_fit_and_roundtrip_against_real_legacy_if_present():
    path = Path("runs")/hs.OLD/"model.json"
    if not path.is_file():
        pytest.skip("Earlier private bundle absent")
    assert file_sha(path) == hs.OLD_SHA
    old = read(path)
    donor = hs.design("development")
    completed = [
        dict(r,status="completed",loss=(5-np.log1p(np.arange(21))*.7+index*.001).tolist(),
             state=[{k:(.1+i+index*.01) for k in hs.hybrid_fit.STATE_NAMES} for i in range(4)])
        for index,r in enumerate(donor)]
    m = json.loads(json.dumps(hs.fit(completed), allow_nan=False))
    for a in hs.ARCHS:
        x = dict(architecture=a,lr=.000373,schedule="flat",loss=completed[0]["loss"][:5],state=completed[0]["state"])
        out = hs.predict(m,old,x)
        assert sorted(out) == hs.methods() and all(len(v)==16 for v in out.values())
    with pytest.raises(ValueError):
        hs.fit(completed[::-1])
