import copy

import numpy as np
import pytest

from tdmodel import trajectory_collect as collect

ROW = {"run_id": "test-1", "recipe": "recipe-a", "lr": .001, "wd": .1,
       "steps": 200, "schedule": "cosine", "seed": 17}


def test_grids_schedules_and_shards():
    assert collect.observation_steps(200) == ([0, 2, 5, 10], list(range(20, 201, 10)))
    assert collect.observation_steps(400) == ([0, 4, 10, 20], list(range(40, 401, 20)))
    assert collect.config_for(ROW, "cpu")["training"]["warmup_steps"] == 10
    assert collect.config_for({**ROW, "schedule": "flat"}, "cpu")["training"]["final_lr_ratio"] == 1.
    plan = [{**ROW, "run_id": f"r{i}"} for i in range(7)]
    assert [r["run_id"] for r in collect.select_shard(plan, 1, 3)] == ["r1", "r4"]
    with pytest.raises(ValueError):
        collect.select_shard(plan, 3, 3)


@pytest.mark.parametrize("change", [{"run_id": "../escape"}, {"lr": float("nan")}, {"seed": True}, {"steps": 300}, {"schedule": "unknown"}])
def test_invalid_plan_is_rejected(change):
    with pytest.raises(ValueError):
        collect.validate_plan([{**ROW, **change}])


def test_data_reads_only_train_validation_and_rejects_unpinned_text(tmp_path, monkeypatch):
    import hashlib
    payloads = {"train": b"training fixture "*100, "validation": b"validation fixture "*100}
    for split, data in payloads.items():
        (tmp_path/f"{split}.txt").write_bytes(data)
    with pytest.raises(ValueError, match="pinned WikiText"):
        collect.load_data(tmp_path)
    monkeypatch.setattr(collect, "TEXT_SHA256", {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()})
    arrays, metadata = collect.load_data(tmp_path)  # No test file exists.
    assert set(arrays) == set(metadata) == {"train", "validation"}


def test_state_measurement_does_not_change_stochastic_training():
    pytest.importorskip("torch")
    from tdmodel.branching import Engine, _assert_equal
    cfg = collect.config_for(ROW, "cpu")
    cfg["model"].update(width=16, layers=1, context_length=8)
    cfg["training"].update(steps=8, warmup_steps=2, batch_size=2, eval_batches=2, eval_every=8)
    data = {"train": np.arange(512, dtype=np.int64)%256, "validation": np.arange(512, dtype=np.int64)[::-1]%256}
    engine = Engine(cfg, data)
    engine.train_to(2)
    checkpoint = engine.snapshot()
    features = collect.state_features(engine)
    assert all(type(x) is float and np.isfinite(x) for x in features.values())
    assert any(k.startswith("grad_encoder") for k in features)
    assert any(k.startswith("adam_v_encoder") for k in features)
    assert "loss_q99" in features
    engine.train_to(8)
    final = engine.snapshot()
    replay = Engine(cfg, data, copy.deepcopy(checkpoint))
    replay.train_to(8)
    _assert_equal(final, replay.snapshot(), 0.)


def test_json_outputs_are_exclusive(tmp_path):
    path = tmp_path/"record.json"
    collect.write_json(path, {"a": 1})
    with pytest.raises(FileExistsError):
        collect.write_json(path, {"a": 2})


def test_existing_artifact_blocks_training_before_torch_is_needed(tmp_path):
    (tmp_path/f"{ROW['run_id']}.cutoff.pt").write_bytes(b"reserved")
    with pytest.raises(FileExistsError):
        collect.collect_one(ROW, {}, {}, tmp_path, "cpu")


@pytest.mark.parametrize("schedule,final_factor", [("cosine", .1), ("flat", 1.)])
def test_actual_engine_schedule_warms_up_exactly_five_percent(schedule, final_factor):
    from types import SimpleNamespace
    from tdmodel.branching import Engine
    cfg = collect.config_for({**ROW, "schedule": schedule}, "cpu")
    stub = SimpleNamespace(config=cfg, action={"lr_multiplier": 1.}, step=0)
    assert Engine.learning_rate(stub) == pytest.approx(ROW["lr"] / 10)
    stub.step = 9
    assert Engine.learning_rate(stub) == pytest.approx(ROW["lr"])
    stub.step = 199
    assert Engine.learning_rate(stub) == pytest.approx(ROW["lr"]*final_factor)
