import json
import hashlib

import pytest

from tdmodel.branching import preflight
from tdmodel.gpu_poc import base_config, choose_checkpoints, grid, run, signal_summary


def text_partitions(tmp_path):
    data = tmp_path / "text"
    data.mkdir()
    for split in ("train", "validation", "test"):
        (data / f"{split}.txt").write_text(split * 400)
    return data


def test_preregistered_grid_preserves_tokens_and_groups(tmp_path):
    config = base_config(tmp_path)
    parents = grid(config)
    assert len(parents) == 48
    assert len({label for label, _ in parents}) == 48
    assert {cfg["training"]["batch_size"] * cfg["model"]["context_length"] * cfg["training"]["steps"]
            for _, cfg in parents} == {2048000}
    for scale in ("small", "large"):
        for index in range(12):
            subset = [cfg for _, cfg in parents if cfg["metadata"]["poc_scale"] == scale
                      and cfg["metadata"]["poc_recipe_index"] == index]
            assert len(subset) == 2
            assert subset[0]["seed"] != subset[1]["seed"]
            assert subset[0]["optimizer"] == subset[1]["optimizer"]
    plan = preflight({**config, "parents": [cfg for _, cfg in parents]})
    assert plan["branch_outcomes"] == 288
    assert plan["optimizer_steps"] == 206400


def test_compute_choice_does_not_drop_heldout_coverage():
    assert choose_checkpoints({"small": 30, "large": 60}, 10000)["checkpoints"] == [0.3, 0.6]
    assert choose_checkpoints({"small": 30, "large": 60}, 3500)["checkpoints"] == [0.5]
    assert choose_checkpoints({"small": 30, "large": 60}, 1000)["status"] == "does_not_fit"
    with pytest.raises(ValueError):
        choose_checkpoints({"small": 0, "large": 60}, 10000)


def test_plan_is_gpu_free_and_rejects_data_mutation(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "validation", "test"):
        (data / f"{split}.txt").write_text(split * 400)
    output = tmp_path / "study"
    result = run(output, data, mode="plan")
    assert result["status"] == "planned"
    assert not (output / "hardware.json").exists()
    assert run(output, data, mode="plan") == result
    (data / "train.txt").write_text("changed")
    with pytest.raises(ValueError, match="Plan/code/data/budget changed"):
        run(output, data, mode="plan")


def test_signal_noise_uses_new_continuation_seeds_only(tmp_path):
    records = []
    for seed, benefit in ((None, 100), (1, 1), (2, 3), (3, 5)):
        records.append({"metadata": {"continuation_seed": seed, "action": {"lr_multiplier": 0.5},
                                      "benefit": benefit}, "outcome": {"status": "completed"}})
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records))
    summary = signal_summary(path)
    assert summary["actions"]["0.5"]["mean_paired_benefit"] == 3
    assert summary["actions"]["0.5"]["sample_std_paired_benefit"] == 2


def test_unrecognized_nonempty_output_is_not_adopted(tmp_path):
    data = text_partitions(tmp_path)
    output = tmp_path / "study"
    output.mkdir()
    existing = output / "user-artifact.txt"
    existing.write_text("retain this")
    with pytest.raises(ValueError, match="Nonempty output has no study plan"):
        run(output, data, mode="plan")
    assert existing.read_text() == "retain this"
    assert not (output / "plan.json").exists()


def test_prior_artifacts_without_ledger_cannot_reset_budget(tmp_path, monkeypatch):
    import tdmodel.gpu_poc as module
    data, output = text_partitions(tmp_path), tmp_path / "study"
    run(output, data, mode="plan")
    (output / "profile-small").mkdir()
    monkeypatch.setattr(module, "_hardware", lambda: pytest.fail("must reject before hardware access"))
    with pytest.raises(RuntimeError, match="no budget ledger"):
        run(output, data, mode="all")
    assert not (output / "budget.json").exists()


def test_completed_shard_with_different_configuration_is_rejected(tmp_path):
    import tdmodel.gpu_poc as module
    shard = tmp_path / "shard"
    shard.mkdir()
    saved = {"seed": 101, "max_wall_seconds": 50}
    (shard / "config.json").write_text(json.dumps(saved))
    (shard / "records.jsonl").write_text("{}\n")
    manifest = {
        "status": "completed",
        "records_sha256": hashlib.sha256(b"{}\n").hexdigest(),
        "config_hash": hashlib.sha256(json.dumps(saved, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        "implementation_sha256": module._sha(module.Path(module.__file__).with_name("branching.py")),
    }
    (shard / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="configuration differs"):
        module._completed(shard, {"seed": 202})
    # The runtime allowance changes on resume; model/data/recipe identity does not.
    assert module._completed(shard, {"seed": 101, "max_wall_seconds": 25}) == manifest


def test_actual_execution_requires_cuda_even_on_a_gpu_host(tmp_path, monkeypatch):
    import tdmodel.gpu_poc as module
    data = text_partitions(tmp_path)
    monkeypatch.setattr(module, "_hardware", lambda: pytest.fail("CPU request should fail before probing GPUs"))
    with pytest.raises(ValueError, match="requires a CUDA device"):
        run(tmp_path / "study", data, device="cpu", mode="all")


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), float("-inf"), 0, -1])
def test_nonfinite_or_nonpositive_budget_rejected_before_creating_output(tmp_path, budget):
    output = tmp_path / "study"
    with pytest.raises(ValueError, match="budget_seconds"):
        run(output, tmp_path / "no-data-needed", budget_seconds=budget)
    assert not output.exists()


@pytest.mark.parametrize("charged", [float("nan"), float("inf"), -1])
def test_invalid_ledger_cannot_restore_a_fresh_budget(tmp_path, monkeypatch, charged):
    import tdmodel.gpu_poc as module
    data, output = text_partitions(tmp_path), tmp_path / "study"
    run(output, data, mode="plan")
    (output / "budget.json").write_text(json.dumps({"charged_seconds": charged, "active": False}))
    monkeypatch.setattr(module, "_hardware", lambda: pytest.fail("invalid ledger must fail before hardware access"))
    with pytest.raises(ValueError, match="Invalid elapsed time"):
        run(output, data, mode="all")


def test_unclean_active_ledger_blocks_automatic_resume(tmp_path, monkeypatch):
    import tdmodel.gpu_poc as module
    data, output = text_partitions(tmp_path), tmp_path / "study"
    run(output, data, mode="plan")
    (output / "budget.json").write_text(json.dumps({"charged_seconds": 100, "active": True}))
    monkeypatch.setattr(module, "_hardware", lambda: pytest.fail("unclean ledger must fail before hardware access"))
    with pytest.raises(RuntimeError, match="reconcile elapsed time"):
        run(output, data, mode="all")


def test_setup_failure_still_charges_elapsed_session_and_closes_ledger(tmp_path, monkeypatch):
    import tdmodel.gpu_poc as module
    data, output = text_partitions(tmp_path), tmp_path / "study"
    run(output, data, mode="plan")
    (output / "budget.json").write_text(json.dumps({"charged_seconds": 10, "active": False}))
    ticks = iter([100.0, 103.0])
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(ticks))
    def unavailable():
        raise RuntimeError("simulated unavailable GPU")
    monkeypatch.setattr(module, "_hardware", unavailable)
    with pytest.raises(RuntimeError, match="simulated unavailable GPU"):
        run(output, data, mode="all")
    ledger = json.loads((output / "budget.json").read_text())
    assert ledger["charged_seconds"] == 13
    assert ledger["active"] is False
    assert ledger["active_started_at_utc"] and ledger["active_pid"]
