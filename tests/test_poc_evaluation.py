"""Fixed-grid fixtures test data flow and scoring; no GPU result is implied."""
from copy import deepcopy
import json

import numpy as np
import pytest

from tdmodel import poc_evaluation as poc
from tdmodel.schema import canonical_hash, read_jsonl, write_jsonl


def fixture_rows(checkpoints=(300, 600)):
    rows = []
    for scale, width in (("small", 128), ("large", 256)):
        for index, (lr, wd) in enumerate(poc.RECIPE_GRID):
            for seed in (101 + 17 * index, 202 + 17 * index):
                for checkpoint in checkpoints:
                    control = 4 + .1 * (scale == "large") + .01 * index + .001 * seed
                    prefix = [{"step": 0, "value": control + 1}, {"step": checkpoint, "value": control + .2}]
                    for lr_mult, wd_mult in poc.ACTIONS:
                        benefit = .02 * (1 - lr_mult) - .01 * (wd_mult - 1) ** 2
                        value = control - benefit
                        rows.append({
                            "schema_version": 1,
                            "run_id": f"fixture:{scale}:{index}:{seed}:{checkpoint}:{lr_mult}:{wd_mult}",
                            "group_id": f"fixture-group:{scale}:{index}",
                            "parent_run_id": f"fixture-parent:{scale}:{index}:{seed}",
                            "source": {"name": "fixture", "url": "https://example.org/test-only", "revision": "fixture-v1", "artifact_sha256": "0" * 64, "license": "test-only"},
                            "experiment_type": "controlled_intervention",
                            "model": {"family": "decoder", "width": width, "heads": 4, "layers": 4, "context_length": 256, "parameter_count": width * width * 4},
                            "dataset": {"name": "fixture", "version": "v1", "tokenizer": "bytes"},
                            "recipe": {"optimizer": "adamw", "learning_rate": lr, "weight_decay": wd, "batch_size": 8, "lr_multiplier": lr_mult, "wd_multiplier": wd_mult, "intervention_step": checkpoint},
                            "recipe_family": "adamw-intervention",
                            "metric": {"name": "cross_entropy", "split": "validation", "direction": "min", "unit": "nats_per_byte"},
                            "budget": {"axis": "steps", "planned": 1000},
                            "curve": deepcopy(prefix) + [{"step": 1000, "value": value}],
                            "outcome": {"status": "completed", "value": value},
                            "provenance": {"kind": "measured", "filtered_failures": False, "checkpoint_state": "complete"},
                            "metadata": {"poc_scale": scale, "poc_recipe_index": index, "seed": seed,
                                         "checkpoint_step": checkpoint, "target_step": 1000,
                                         "no_change_final_loss": control, "observed_prefix": deepcopy(prefix),
                                         "observed_telemetry": [{"step": checkpoint, "gradient_norm": 1.0}],
                                         "fixture_note": "fabricated unit-test input, not real training evidence"},
                        })
    return rows


def setup(tmp_path, rows=None):
    rows = fixture_rows() if rows is None else rows
    records = tmp_path / "records.jsonl"
    split = tmp_path / "split.json"
    write_jsonl(records, rows)
    manifest = poc.prepare_poc_split(records, split)
    return records, split, manifest


def test_exact_recipe_split_and_all_seeds_actions_grouped(tmp_path):
    records, _, manifest = setup(tmp_path)
    assert manifest["counts"] == {"train": 96, "validation": 24, "test": 168}
    assert manifest["parent_trajectories"] == 48
    assert manifest["recipe_groups"] == 24
    assert manifest["missing_branches"] == 0
    for record in read_jsonl(records):
        index, scale = record["metadata"]["poc_recipe_index"], record["metadata"]["poc_scale"]
        if scale == "large" or index in poc.TEST_RECIPES:
            assert manifest["assignments"][record["run_id"]] == "test"


def test_protocol_file_is_hash_bound_and_not_overwritten(tmp_path):
    p = tmp_path / "protocol.json"
    value = poc.write_protocol(p)
    assert value["protocol_sha256"] == canonical_hash(poc.protocol())
    with pytest.raises(FileExistsError):
        poc.write_protocol(p)


def test_missing_matrix_and_mislabeled_recipe_are_rejected(tmp_path):
    rows = fixture_rows()
    records = tmp_path / "records.jsonl"
    write_jsonl(records, rows[:-1])
    with pytest.raises(ValueError, match="Incomplete POC"):
        poc.prepare_poc_split(records, tmp_path / "split.json")
    rows[0]["recipe"]["learning_rate"] = .77
    write_jsonl(records, rows)
    with pytest.raises(ValueError, match="does not match"):
        poc.prepare_poc_split(records, tmp_path / "split.json")


def test_original_rng_protocol_rejects_signal_check_repeats(tmp_path):
    rows = fixture_rows()
    rows[0]["metadata"]["continuation_seed"] = 123
    write_jsonl(tmp_path / "records.jsonl", rows)
    with pytest.raises(ValueError, match="original continuation RNG"):
        poc.prepare_poc_split(tmp_path / "records.jsonl", tmp_path / "split.json")


def test_checkpoint_fallback_is_declared_by_profile_decision(tmp_path):
    records = tmp_path / "records.jsonl"
    write_jsonl(records, fixture_rows(checkpoints=(500,)))
    decision = tmp_path / "collection-decision.json"
    decision.write_text(json.dumps({"status": "fits", "checkpoints": [.5]}))
    manifest = poc.prepare_poc_split(records, tmp_path / "split.json", collection_decision_path=decision)
    assert manifest["counts"] == {"train": 48, "validation": 12, "test": 84}
    assert manifest["protocol"]["checkpoint_steps"] == [500]
    assert manifest["collection_decision_sha256"] is not None


@pytest.mark.parametrize("mutation", ["parent", "state"])
def test_sibling_parent_and_pre_action_state_must_match(tmp_path, mutation):
    rows = fixture_rows()
    if mutation == "parent":
        rows[1]["parent_run_id"] = "different-parent"
    else:
        rows[1]["metadata"]["observed_prefix"][-1]["value"] += 1
    write_jsonl(tmp_path / "records.jsonl", rows)
    with pytest.raises(ValueError, match="parent IDs|pre-action observations"):
        poc.prepare_poc_split(tmp_path / "records.jsonl", tmp_path / "split.json")


def test_drop_constants_prevents_untrained_scale_columns_affecting_inference():
    transform = poc.DropConstantFeatures().fit([[128, 1], [128, 2], [128, 3]])
    assert np.array_equal(transform.transform([[128, 2]]), transform.transform([[1e12, 2]]))
    constant = poc.DropConstantFeatures().fit([[128, 4], [128, 4]])
    assert np.array_equal(constant.transform([[1e12, 999]]), [[0]])


def test_test_targets_only_accessed_after_predictions_frozen(tmp_path, monkeypatch):
    records, split, _ = setup(tmp_path)
    output = tmp_path / "results"
    original = poc._benefit
    test_accesses = []
    def guarded(record):
        if poc._identity(record)["partition"] == "test":
            assert (output / "frozen_predictions.json").exists()
            test_accesses.append(record["run_id"])
        return original(record)
    monkeypatch.setattr(poc, "_benefit", guarded)
    report = poc.evaluate_poc(records, split, output)
    frozen = json.loads((output / "frozen_predictions.json").read_text())
    assert test_accesses
    assert report["selected_model"] == frozen["selected_model"]
    assert report["constant_action"] == [.5, 1.0]
    assert set(report["segments"]) == {"small_heldout_recipes", "large_train_recipes", "large_development_recipes", "large_heldout_recipes"}
    for segment, scores in report["segments"].items():
        assert scores["validation_selected_model"]["name"] == frozen["selected_model"]
        assert scores["train_selected_constant"]["mean_action_regret_success_conditioned"] == pytest.approx(0)
        assert scores["unchanged"]["mean_action_regret_success_conditioned"] == pytest.approx(.01)
    # The saved test artifact contains predictions/observable IDs, not targets.
    assert "observed_target" not in (output / "frozen_predictions.json").read_text()


def test_failed_selected_action_is_counted_without_invented_regret():
    rows = [r for r in fixture_rows() if r["metadata"]["poc_scale"] == "large" and r["metadata"]["poc_recipe_index"] == 0 and r["metadata"]["seed"] == 101 and r["metadata"]["checkpoint_step"] == 300]
    chosen = next(r for r in rows if poc._identity(r)["action"] == (.5, 1.0))
    chosen["outcome"] = {"status": "failed", "value": None}
    chosen["curve"] = chosen["curve"][:-1]
    predictions = {r["run_id"]: (1.0 if r is chosen else 0.0) for r in rows}
    scored = poc._score(rows, predictions)
    assert scored["selected_failure_fraction"] == 1
    assert scored["selected_without_known_target"] == 1
    assert scored["mean_action_regret_success_conditioned"] is None
    assert scored["harmful_fraction_success_conditioned"] is None


def test_test_outcome_changes_cannot_change_predictions_or_selection(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    records, split, _ = setup(first)
    poc.evaluate_poc(records, split, first / "results")
    changed = fixture_rows()
    for r in changed:
        if poc._identity(r)["partition"] == "test" and poc._identity(r)["action"] != (1.0, 1.0):
            r["curve"][-1]["value"] += 1000
            r["outcome"]["value"] += 1000
    records, split, _ = setup(second, changed)
    poc.evaluate_poc(records, split, second / "results")
    before = json.loads((first / "results/frozen_predictions.json").read_text())
    after = json.loads((second / "results/frozen_predictions.json").read_text())
    assert before["selected_model"] == after["selected_model"]
    assert before["constant_action_selected_on_train"] == after["constant_action_selected_on_train"]
    assert before["test_predictions"] == after["test_predictions"]
