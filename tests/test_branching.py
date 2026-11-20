import copy
import json

import pytest

from tdmodel.branching import DEFAULT, _data, _merge, preflight


def test_preflight_counts_executed_controls():
    plan = preflight({"parents": [{"seed": i} for i in range(32)]})
    assert plan["branch_outcomes"] == 864
    assert plan["optimizer_steps"] / 40 == 464


def test_preflight_rejects_alias_checkpoints_and_missing_control():
    with pytest.raises(ValueError):
        preflight({"training": {"steps": 3}, "checkpoints": [0.2, 0.3]})
    with pytest.raises(ValueError):
        preflight({"actions": {"lr_multipliers": [0.5, 2]}})


def test_split_file_content_alias_rejected(tmp_path):
    paths = []
    for name in ("train", "validation", "test"):
        p = tmp_path / name
        p.write_text("The exact same content. " * 20)
        paths.append(p)
    cfg = _merge(DEFAULT, {"data": {"kind": "text", **{f"{n}_path": str(p) for n, p in zip(("train", "validation", "test"), paths)}}})
    with pytest.raises(ValueError, match="Identical content"):
        _data(cfg)


def test_full_state_resume_and_sibling_isolation():
    pytest.importorskip("torch")
    from tdmodel.branching import verify_restoration
    result = verify_restoration()
    assert result["unchanged_resume_equal"] and result["sibling_order_independent"]
    assert result["checkpoint_unmodified"] and result["dropout"] > 0


def test_schedule_action_persists():
    pytest.importorskip("torch")
    from tdmodel.branching import Engine
    cfg = copy.deepcopy(DEFAULT)
    data, _ = _data(cfg)
    engine = Engine(cfg, data)
    reference = [engine.learning_rate()]
    engine.action["lr_multiplier"] = 0.5
    assert engine.learning_rate() == reference[0] / 2
    engine.step = 20
    low = engine.learning_rate()
    engine.action["lr_multiplier"] = 1
    assert engine.learning_rate() == low * 2


def test_smoke_emits_isolated_synthetic_records(tmp_path):
    pytest.importorskip("torch")
    from tdmodel.branching import run_smoke
    output = tmp_path / "smoke"
    result = run_smoke(output)
    rows = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    assert result["records"] == 3
    assert result["total_collection_wall_seconds"] >= result["branch_wall_seconds"]
    assert result["parent_compute"][0]["allocation_wall_seconds"] >= result["parent_compute"][0]["wall_seconds"]
    assert all(r["outcome"]["status"] == "completed" for r in rows)
    assert all(r["provenance"]["kind"] == "synthetic" for r in rows)
    assert len({r["group_id"] for r in rows}) == 1
    assert len({r["run_id"] for r in rows}) == 3
    for row in rows:
        from tdmodel.schema import validate_record
        validate_record(row)
        assert max(p["step"] for p in row["metadata"]["observed_prefix"]) == 4
        assert row["metadata"]["benefit"] == row["metadata"]["no_change_final_loss"] - row["outcome"]["value"]
    control = next(r for r in rows if r["recipe"]["lr_multiplier"] == 1)
    assert control["metadata"]["benefit"] == 0
    with pytest.raises(FileExistsError):
        run_smoke(output)


def test_failed_collection_retains_audit(tmp_path):
    pytest.importorskip("torch")
    from tdmodel.branching import collect
    cfg = {"data": {"kind": "text", "train_path": "missing-train", "validation_path": "missing-val", "test_path": "missing-test"}}
    output = tmp_path / "failed"
    with pytest.raises(FileNotFoundError):
        collect(cfg, output)
    aborted = json.loads((output / "aborted.json").read_text())
    assert aborted["status"] == "failed"
    assert aborted["records_retained"] == 0


def test_wall_time_limit_validation():
    for limit in [0, -1, float("nan"), float("inf"), True, "60"]:
        with pytest.raises(ValueError, match="max_wall_seconds"):
            preflight({"max_wall_seconds": limit})
    with pytest.raises(ValueError, match="collection-wide"):
        preflight({"parents": [{"max_wall_seconds": 10}]})
    for seeds in [[1, 1], [-1], [True], "1"]:
        with pytest.raises(ValueError, match="continuation_seeds"):
            preflight({"continuation_seeds": seeds})


def test_expired_collection_budget_is_censored(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import tdmodel.branching as mod
    # Controllable monotonic clock avoids timing-dependent test outcomes.
    values = iter([0, 2, 2, 2, 2, 2, 2, 2])
    monkeypatch.setattr(mod.time, "perf_counter", lambda: next(values, 2))
    result = mod.collect({"max_wall_seconds": 1}, tmp_path / "budget")
    assert result["status"] == "censored"
    assert result["stop_reason"] == "wall_time_budget"
    assert result["records"] == 0
    audit = json.loads((tmp_path / "budget" / "aborted.json").read_text())
    assert audit["status"] == "censored"


def test_engine_deadline_is_not_divergence():
    pytest.importorskip("torch")
    import tdmodel.branching as mod
    cfg = _merge(DEFAULT, {"model": {"width": 16, "layers": 1, "context_length": 8},
                           "data": {"length": 256}})
    data, _ = _data(cfg)
    engine = mod.Engine(cfg, data)
    engine.deadline = 0.0
    with pytest.raises(mod.WallTimeBudgetExceeded):
        engine.train_to(1)
    assert engine.step == 0


def test_snapshot_tensors_and_disk_rng_stay_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    from tdmodel.branching import Engine, _assert_equal
    cfg = _merge(DEFAULT, {"model": {"width": 16, "layers": 1, "context_length": 8},
                           "training": {"steps": 8, "eval_every": 2}, "data": {"length": 256}})
    data, _ = _data(cfg)
    parent = Engine(cfg, data)
    cp = parent.train_to(8, [4])[4]
    path = tmp_path / "local.pt"
    torch.save(cp, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["rng_torch"].device.type == "cpu"
    assert loaded["data_rng"].device.type == "cpu"
    assert all(t.device.type == "cpu" for t in loaded["model"].values())
    resumed = Engine(cfg, data, loaded)
    resumed.train_to(8)
    _assert_equal(parent.snapshot(), resumed.snapshot())


def test_conflicting_cublas_determinism_setting_fails_before_cuda(monkeypatch):
    from tdmodel.branching import _configure_runtime
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":bad:")
    with pytest.raises(ValueError, match="CUBLAS_WORKSPACE_CONFIG"):
        _configure_runtime(_merge(DEFAULT, {"device": "cuda:0"}))


def test_cuda_resume_and_cpu_checkpoint_storage(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A CUDA device is required for actual CUDA restoration validation")
    from tdmodel.branching import collect
    cfg = json.loads(open("configs/branch_smoke.json").read())
    cfg["device"] = "cuda:0"
    cfg["max_wall_seconds"] = 120
    result = collect(cfg, tmp_path / "cuda")
    assert result["status"] == "completed"
    assert result["verifications_by_device"][0]["device"] == "cuda:0"
    assert result["verifications_by_device"][0]["unchanged_resume_equal"]
    checkpoint = next((tmp_path / "cuda" / "checkpoints").glob("*.pt"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["rng_cuda_device"] == "cuda:0"
    assert len(state["rng_cuda"]) == 1
    assert state["rng_cuda"][0].device.type == "cpu"
    assert all(t.device.type == "cpu" for t in state["model"].values())


def test_continuation_replica_reseeds_only_rng():
    pytest.importorskip("torch")
    from tdmodel.branching import Engine, _assert_equal
    cfg = _merge(DEFAULT, {"model": {"width": 16, "layers": 1, "context_length": 8},
                           "training": {"steps": 8, "eval_every": 2}, "data": {"length": 256}})
    data, _ = _data(cfg)
    engine = Engine(cfg, data)
    engine.train_to(4)
    before = engine.snapshot()
    engine.reseed_continuation(187)
    after = engine.snapshot()
    for key in ("model", "optimizer", "scheduler", "samples_consumed", "curve", "telemetry"):
        _assert_equal(before[key], after[key])
    assert not before["data_rng"].equal(after["data_rng"])
    assert not before["rng_torch"].equal(after["rng_torch"])


def test_continuation_replicas_use_their_own_matched_control(tmp_path):
    pytest.importorskip("torch")
    from tdmodel.branching import collect
    cfg = json.loads(open("configs/branch_smoke.json").read())
    cfg["continuation_seeds"] = [71, 72]
    cfg["metadata"] = {"poc_recipe_index": 3, "poc_scale": "small", "benefit": "must-not-overwrite"}
    result = collect(cfg, tmp_path / "replicas")
    rows = [json.loads(line) for line in (tmp_path / "replicas" / "records.jsonl").read_text().splitlines()]
    assert result["records"] == 9
    assert len({r["run_id"] for r in rows}) == 9
    assert len({r["group_id"] for r in rows}) == 1
    for seed in (None, 71, 72):
        replica = [r for r in rows if r["metadata"]["continuation_seed"] == seed]
        control = next(r for r in replica if r["recipe"]["lr_multiplier"] == 1)
        assert control["metadata"]["benefit"] == 0
        for row in replica:
            assert row["metadata"]["poc_recipe_index"] == 3
            assert row["metadata"]["poc_scale"] == "small"
            assert row["metadata"]["no_change_final_loss"] == control["outcome"]["value"]
            assert row["metadata"]["benefit"] == control["outcome"]["value"] - row["outcome"]["value"]
