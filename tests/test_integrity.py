"""Independent scientific-integrity checks across ingestion, splits and features."""
import copy

import pytest

from tdmodel.corpus import assemble
from tdmodel.schema import file_sha256, read_jsonl, task_key, write_jsonl
from tdmodel.splits import validate_split


def observation(identifier, *, group=None, source="primary", rate=0.001):
    return {
        "schema_version": 1, "run_id": identifier,
        "group_id": group or identifier, "parent_run_id": None,
        "source": {"name": source, "url": "https://example.org/data",
                   "revision": "v1", "artifact_sha256": "a" * 64,
                   "license": "unspecified"},
        "experiment_type": "pretraining",
        "model": {"family": "decoder", "parameter_count": 1000},
        "dataset": {"name": "corpus", "version": "v1", "tokenizer": "byte"},
        "recipe": {"learning_rate": rate, "seed": 17},
        "recipe_family": "adamw",
        "metric": {"name": "loss", "split": "validation", "direction": "min",
                   "unit": "nats_per_token"},
        "budget": {"axis": "steps", "planned": 100},
        "curve": [{"step": 1, "value": 3.0}, {"step": 20, "value": 2.5},
                  {"step": 50, "value": 2.0}, {"step": 100, "value": 1.5}],
        "outcome": {"status": "completed", "value": 1.5},
        "provenance": {"kind": "measured"}, "metadata": {},
    }


def corpus(tmp_path, rows, filename="input.jsonl"):
    path = tmp_path / filename
    write_jsonl(path, rows)
    return path


def manifest(path, assignments):
    return {"corpus_sha256": file_sha256(path), "assignments": assignments}


def test_same_id_duplicate_still_contributes_group_edges(tmp_path):
    a = observation("a", group="group-a")
    repeated = copy.deepcopy(a)
    repeated["group_id"] = "group-b"
    sibling = observation("sibling", group="group-b", rate=0.002)
    first = corpus(tmp_path, [a], "first.jsonl")
    second = corpus(tmp_path, [repeated, sibling], "second.jsonl")
    assemble([first, second], tmp_path / "assembled")
    rows = list(read_jsonl(tmp_path / "assembled" / "records.jsonl"))
    assert len(rows) == 2
    assert len({row["group_id"] for row in rows}) == 1


def test_parent_record_and_its_changed_recipe_child_share_component(tmp_path):
    parent = observation("primary:parent")
    child = observation("primary:child", rate=0.003)
    child["parent_run_id"] = parent["run_id"]
    path = corpus(tmp_path, [parent, child])
    assemble([path], tmp_path / "assembled")
    rows = list(read_jsonl(tmp_path / "assembled" / "records.jsonl"))
    assert rows[0]["group_id"] == rows[1]["group_id"]


def test_split_rejects_parent_child_leakage_even_with_different_recipes(tmp_path):
    parent = observation("primary:parent")
    child = observation("primary:child", rate=0.003)
    child["parent_run_id"] = parent["run_id"]
    path = corpus(tmp_path, [parent, child])
    with pytest.raises(ValueError):
        validate_split(path, manifest(path, {parent["run_id"]: "train", child["run_id"]: "test"}))


def test_split_rejects_exact_content_aliases_across_sources(tmp_path):
    a = observation("a", source="primary")
    b = observation("b", source="mirror")
    path = corpus(tmp_path, [a, b])
    with pytest.raises(ValueError):
        validate_split(path, manifest(path, {"a": "train", "b": "test"}))


def test_measured_and_synthetic_records_do_not_deduplicate_each_other(tmp_path):
    measured = observation("measured")
    synthetic = observation("synthetic", source="simulation")
    synthetic["provenance"]["kind"] = "synthetic"
    path = corpus(tmp_path, [synthetic, measured])
    result = assemble([path], tmp_path / "assembled")
    rows = list(read_jsonl(tmp_path / "assembled" / "records.jsonl"))
    assert result["records"] == 2
    assert {row["provenance"]["kind"] for row in rows} == {"measured", "synthetic"}


@pytest.mark.parametrize("location,key,value", [
    ("metric", "split", "train"),
    ("metric", "unit", "bits_per_byte"),
    ("metric", "direction", "max"),
    ("dataset", "tokenizer", "different-vocabulary"),
    ("dataset", "version", "new-evaluation-data"),
    ("budget", "axis", "tokens"),
])
def test_incompatible_target_identities_never_share_a_task(location, key, value):
    first = observation("a")
    second = copy.deepcopy(first)
    second[location][key] = value
    assert task_key(first) != task_key(second)


def test_features_do_not_change_when_withheld_future_or_endpoint_metadata_changes():
    from tdmodel.baselines import feature_row
    first = observation("a")
    second = copy.deepcopy(first)
    second["curve"][-2:]=[{"step": 55, "value": 99.0}, {"step": 100, "value": -99.0}]
    second["outcome"]["value"] = -99.0
    second["metadata"] = {"best_score": -99.0, "final_loss": -99.0}
    second["run_id"] = "changed-identity"
    second["group_id"] = "changed-group"
    for feature_set in ("config", "prefix", "combined"):
        kwargs = {"target_step": 100, "prefix_fraction": 0.25, "feature_set": feature_set}
        assert feature_row(first, **kwargs) == feature_row(second, **kwargs)


def test_features_exclude_result_fields_even_when_nested_in_recipe():
    from tdmodel.baselines import feature_row
    first = observation("a")
    second = copy.deepcopy(first)
    second["recipe"]["final_loss"] = -100.0
    second["recipe"]["tracking"] = {"accuracy": 1.0, "seed": 99}
    kwargs = {"target_step": 100, "feature_set": "combined"}
    assert feature_row(first, **kwargs) == feature_row(second, **kwargs)


def test_calibration_counts_groups_instead_of_repeated_correlated_rows():
    from tdmodel.baselines import group_conformal_radius
    result = group_conformal_radius([0.0] * 100, [1.0] * 100, ["same-parent"] * 100, alpha=0.1)
    assert result["groups"] == 1
    assert result["radius"] is None


def test_calibration_uses_max_residual_per_independent_group():
    from tdmodel.baselines import group_conformal_radius
    result = group_conformal_radius([0.0] * 4, [1.0, 5.0, 2.0, 3.0], ["a", "a", "b", "c"], alpha=0.5)
    assert result["groups"] == 3
    assert result["radius"] == 3.0


def test_importer_width_and_head_fields_reach_numerical_features():
    from tdmodel.baselines import feature_row
    row = observation("a")
    row["model"] = {"family": "decoder", "parameter_count": None,
                    "hidden_dimension": 128, "heads": 4}
    features = feature_row(row, target_step=100, feature_set="config")
    assert features["model.hidden_size"] == 128
    assert features["model.attention_heads"] == 4


def test_intervention_features_never_read_control_or_post_action_outcomes():
    from tdmodel.baselines import feature_row
    row = observation("branch")
    row["experiment_type"] = "controlled_intervention"
    row["metadata"] = {"checkpoint_step": 20,
                       "observed_prefix": copy.deepcopy(row["curve"][:2]),
                       "no_change_final_loss": 1.6, "benefit": 0.1}
    changed = copy.deepcopy(row)
    changed["curve"] = [{"step": 100, "value": -100.0}]
    changed["outcome"]["value"] = -100.0
    changed["metadata"]["no_change_final_loss"] = 900.0
    changed["metadata"]["benefit"] = 1000.0
    assert feature_row(row, target_step=100) == feature_row(changed, target_step=100)


def test_intervention_rejects_post_action_points_in_claimed_observed_prefix():
    from tdmodel.baselines import feature_row
    row = observation("branch")
    row["experiment_type"] = "controlled_intervention"
    row["metadata"] = {"checkpoint_step": 20, "observed_prefix": row["curve"][:3]}
    with pytest.raises(ValueError, match="post-action"):
        feature_row(row, target_step=100)


def test_benefit_ranking_compares_only_sibling_decisions_and_maximizes_gain():
    import numpy as np
    from tdmodel.baselines import _ranking
    examples = [
        {"target_step": 100, "decision_key": "parent-a:20", "group_id": "a", "direction": "max", "target": 0.0},
        {"target_step": 100, "decision_key": "parent-a:20", "group_id": "a", "direction": "max", "target": 0.2},
        {"target_step": 100, "decision_key": "parent-b:20", "group_id": "b", "direction": "max", "target": 0.0},
        {"target_step": 100, "decision_key": "parent-b:20", "group_id": "b", "direction": "max", "target": -0.1},
    ]
    metrics = _ranking(examples, np.asarray([0.0, 0.2, 0.0, -0.1]), seed=17)
    assert metrics["comparable_horizon_buckets"] == 2
    assert metrics["pairs"] == 2
    assert metrics["mean_empirical_selection_regret"] == 0.0
    assert metrics["harmful_intervention_fraction"] == 0.0
