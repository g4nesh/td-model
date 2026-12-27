"""Exercise the point of forecast issuance without training a real model."""
from pathlib import Path

import pytest

from tdmodel import meta_collect as mc, meta_freeze as mf
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json
from tdmodel.transition_collect import plan


def test_panel():
    rows = mf.targets()
    assert len(rows) == len({r["run_id"] for r in rows}) == 96
    assert len(set(mf.RATES)) == 12 and len(set(mf.SCREEN)) == 6
    old = plan("development") + plan("targets")
    for key in ("seed", "lr"):
        assert not {r[key] for r in old}.intersection(r[key] for r in rows)
    for lr in mf.RATES:
        assert .00031 < lr < .00265
        seeds = [{r["seed"] for r in rows if r["lr"] == lr and r["schedule"] == s}
                 for s in ("flat", "cosine")]
        assert len(seeds[0]) == 4 and seeds[0] == seeds[1]
    assert len({r["seed"] for r in rows}) == 48


def test_seal_required(tmp_path):
    write_json(tmp_path/"lock.json", {})
    with pytest.raises(ValueError, match="seal"):
        mc.bound(tmp_path, "0"*64)


def test_sealed_before_suffix(tmp_path, monkeypatch):
    r = mf.targets()[0]
    rid = r["run_id"]
    seal = tmp_path/"locks"/f"{rid}-160.json"
    plan = dict(targets=[r], methods=["placeholder"])
    write_json(tmp_path/"plan.json", plan)
    write_json(tmp_path/"model.json", {})
    calls = []

    class Dummy:
        telemetry = []
        curve = [dict(value=5.)]

        @property
        def model(self):
            return self

        def parameters(self):
            return [self]

        def numel(self):
            return 1894320

        def train_to(self, step):
            if step > 160:
                assert read(seal)["forecasts"]["placeholder"] == [1.]*16
                assert read(seal)["checkpoint"] == file_sha(tmp_path/"checkpoints"/f"{rid}-160.pt")
            self.curve.append(dict(value=float(step)))

        def snapshot(self):
            return str(len(self.curve))

    def fake_predict(model, visible):
        assert set(visible) == {"lr", "schedule", "cell", "loss", "state"}
        assert visible["loss"] == [5., 40., 80., 120., 160.] and len(visible["state"]) == 4
        assert not seal.exists()
        calls.append(visible)
        return {"placeholder": [1.]*16}

    monkeypatch.setattr(mc, "bound", lambda *_: plan)
    monkeypatch.setattr(mc, "engine", lambda *_: Dummy())
    monkeypatch.setattr(mc, "load_data", lambda *_: (None, {}))
    monkeypatch.setattr(mc, "measure", lambda _: {})
    monkeypatch.setattr(mc, "_save_checkpoint", lambda p, state: Path(p).write_text(state))
    monkeypatch.setattr(mc, "predict", fake_predict)
    mc.init(tmp_path, "hash")
    mc.run(tmp_path, "hash", 0)
    assert len(calls) == 1
    mc.combine(tmp_path, "hash")
    assert read(tmp_path/"predictions.jsonl")["cutoff"] == 160
    with pytest.raises(FileExistsError):
        mc.run(tmp_path, "hash", 0)
    seal.write_text("{}")
    with pytest.raises(ValueError, match="seal"):
        mc.combine(tmp_path, "hash")
