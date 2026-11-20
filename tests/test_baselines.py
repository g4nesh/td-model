"""Adversarial checks for training-only transforms and temporal/group leakage."""

from copy import deepcopy
import hashlib
import json

import joblib
import numpy as np
import pytest

from tdmodel.baselines import (
    _pipeline, feature_row, group_conformal_radius, predict_records, run_experiment,
)
from tdmodel.schema import task_key, write_jsonl


def record(i=0, **overrides):
    result = {
        "schema_version": 1, "run_id": f"fixture:{i}", "group_id": f"group:{i}",
        "parent_run_id": None,
        "source": {"name": "fixture", "url": "https://example.org/data", "revision": "v1", "artifact_sha256": "0" * 64, "license": "test-only"},
        "experiment_type": "pretraining",
        "model": {"family": "decoder", "parameter_count": 1000},
        "dataset": {"name": "fixture", "version": "v1", "tokenizer": "byte"},
        "recipe": {"optimizer": "adamw", "learning_rate": (i + 1) / 1000},
        "recipe_family": "adamw",
        "metric": {"name": "loss", "split": "validation", "direction": "min", "unit": "nats_per_token"},
        "budget": {"axis": "steps", "planned": 100},
        "curve": [{"step": step, "value": 10 - i / 10 - step / 100} for step in (0, 10, 25, 50, 100)],
        "outcome": {"status": "completed", "value": 9 - i / 10},
        "provenance": {"kind": "measured", "filtered_failures": False, "checkpoint_state": "none"},
        "metadata": {},
    }
    result.update(overrides)
    return result


def corpus_and_split(tmp_path, records):
    corpus = tmp_path / "records.jsonl"
    write_jsonl(corpus, records)
    manifest = {
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "assignments": {r["run_id"]: ("train" if i < 16 else "validation" if i < 26 else "test") for i, r in enumerate(records)},
    }
    split = tmp_path / "split.json"
    split.write_text(json.dumps(manifest))
    return corpus, split


def test_features_do_not_read_future_outcomes_or_metadata():
    original = record()
    changed = deepcopy(original)
    changed["curve"][-2]["value"] = -987
    changed["curve"][-1]["value"] = 12345
    changed["outcome"]["value"] = 12345
    changed["metadata"] = {"final_loss": 12345, "entire_curve_mean": 1212}
    changed["run_id"] = "different"
    changed["group_id"] = "different"
    changed["recipe"]["final_loss"] = 12345
    changed["recipe"]["seed"] = 82
    for mode in ("config", "prefix", "combined"):
        assert feature_row(original, target_step=100, feature_set=mode) == feature_row(changed, target_step=100, feature_set=mode)


def test_prefix_boundary_is_observed_only():
    example = record()
    assert feature_row(example, target_step=100)["prefix.count"] == 3
    example["curve"] = [{"step": 50, "value": 1}, {"step": 100, "value": 0}]
    with pytest.raises(ValueError, match="No observations"):
        feature_row(example, target_step=100)


def test_group_conformal_uses_group_maxima_and_finite_sample_rank():
    cal = group_conformal_radius([0] * 20, list(range(20)), [str(i // 2) for i in range(20)], .1)
    assert cal["groups"] == 10
    assert cal["radius"] == 19
    assert group_conformal_radius([0], [1], ["a"], .1)["radius"] is None


def test_split_group_leakage_fails_before_training(tmp_path):
    examples = [record(i) for i in range(30)]
    examples[-1]["group_id"] = examples[0]["group_id"]
    corpus, split = corpus_and_split(tmp_path, examples)
    with pytest.raises(ValueError, match="cross splits|leakage"):
        run_experiment(corpus, split, tmp_path / "out", models=["dummy"])


def test_run_hash_is_checked(tmp_path):
    corpus, split = corpus_and_split(tmp_path, [record(i) for i in range(30)])
    corpus.write_text(corpus.read_text() + "\n")
    with pytest.raises(ValueError, match="hash|sha256"):
        run_experiment(corpus, split, tmp_path / "out")


def test_transforms_fit_train_only_and_saved_prediction_is_reproducible(tmp_path):
    examples = [record(i) for i in range(30)]
    examples[-1]["recipe"]["optimizer"] = "never_seen_at_train"
    examples[-1]["recipe"]["learning_rate"] = 500000
    corpus, split = corpus_and_split(tmp_path, examples)
    output = tmp_path / "out"
    report = run_experiment(corpus, split, output, models=["dummy", "ridge"], feature_sets=["combined"], bootstrap_samples=10)
    task = report["tasks"][task_key(examples[0])]
    bundle = joblib.load(task["candidates"]["combined__ridge"]["model_path"])
    vectorizer = bundle["pipeline"]["vectorizer"]
    assert not any("never_seen_at_train" in name for name in vectorizer.feature_names_)
    retained_names = np.asarray(vectorizer.feature_names_)[bundle["pipeline"]["drop_constants"].keep_].tolist()
    index = retained_names.index("recipe.learning_rate")
    assert bundle["pipeline"]["scaler"].mean_[index] == pytest.approx(np.mean([(i + 1) / 1000 for i in range(16)]))
    predictions = predict_records(task["candidates"]["combined__ridge"]["model_path"], examples[-4:])
    saved = [json.loads(line) for line in open(task["candidates"]["combined__ridge"]["predictions_path"])]
    assert [p["prediction"] for p in predictions] == pytest.approx([p["prediction"] for p in saved])
    assert task["candidates"]["combined__ridge"]["calibration"]["groups"] == 5
    assert task["validation_partition"]["selection_groups"] == 5
    with pytest.raises(FileExistsError):
        run_experiment(corpus, split, output)


def test_inference_requires_future_query_and_matching_metric(tmp_path):
    examples = [record(i) for i in range(30)]
    corpus, split = corpus_and_split(tmp_path, examples)
    report = run_experiment(corpus, split, tmp_path / "out", models=["dummy"], feature_sets=["config"], bootstrap_samples=0)
    path = report["tasks"][task_key(examples[0])]["candidates"]["config__dummy"]["model_path"]
    partial = deepcopy(examples[-1])
    partial["budget"]["planned"] = None
    partial["curve"] = partial["curve"][:2]
    with pytest.raises(ValueError, match="explicit target_steps"):
        predict_records(path, [partial])
    assert len(predict_records(path, [partial], target_steps=[100])) == 1
    partial["metric"]["split"] = "test"
    with pytest.raises(ValueError, match="different task"):
        predict_records(path, [partial], target_steps=[100])


def test_nonmeasured_and_censored_are_excluded_and_metrics_are_not_pooled(tmp_path):
    examples = [record(i) for i in range(34)]
    examples[30]["provenance"]["kind"] = "synthetic"
    examples[31]["provenance"]["kind"] = "derived"
    examples[32]["outcome"]["status"] = "censored"
    examples[33]["metric"]["split"] = "train"
    corpus, split = corpus_and_split(tmp_path, examples)
    report = run_experiment(corpus, split, tmp_path / "out", models=["dummy"], feature_sets=["config"], bootstrap_samples=0)
    assert report["excluded"]["non_measured"] == 2
    assert report["excluded"]["status_censored"] == 1
    assert len(report["tasks"]) == 2
    assert report["evaluated_tasks"] == 1


def test_intervention_features_use_only_pre_action_state():
    example = record(experiment_type="controlled_intervention")
    example["metadata"] = {
        "checkpoint_step": 50, "observed_prefix": deepcopy(example["curve"][:-1]),
        "observed_telemetry": [{"step": 50, "gradient_norm": 2}],
        "no_change_final_loss": 9, "benefit": 0,
    }
    original = feature_row(example, target_step=100)
    assert original["prefix.last_step"] == 50
    example["curve"][-1]["value"] = -999
    example["metadata"]["no_change_final_loss"] = -111
    example["metadata"]["benefit"] = 222
    assert feature_row(example, target_step=100) == original
    example["metadata"]["observed_prefix"].append({"step": 75, "value": 0})
    with pytest.raises(ValueError, match="post-action"):
        feature_row(example, target_step=100)


def test_model_width_aliases_are_available():
    example = record()
    example["model"].update(hidden_dimension=512, heads=8)
    features = feature_row(example, target_step=100, feature_set="config")
    assert features["model.hidden_size"] == 512
    assert features["model.attention_heads"] == 8


def intervention_corpus(tmp_path, inconsistent=False):
    examples = []
    for parent in range(10):
        for action, benefit in zip((1.0, .5, 2.0), (0.0, .2, -.1)):
            example = record(parent, experiment_type="controlled_intervention")
            control = example["curve"][-1]["value"]
            example["run_id"] += f":action:{action}"
            example["parent_run_id"] = f"parent:{parent}"
            example["recipe"].update(lr_multiplier=action, wd_multiplier=1.0)
            example["metadata"] = {
                "checkpoint_step": 50, "target_step": 100,
                "observed_prefix": deepcopy(example["curve"][:-1]),
                "no_change_final_loss": control,
                "action": {"lr_multiplier": action, "wd_multiplier": 1.0},
            }
            example["curve"][-1]["value"] = control - benefit
            example["outcome"]["value"] = control - benefit
            examples.append(example)
    if inconsistent:
        examples[1]["metadata"]["no_change_final_loss"] += 1
    corpus = tmp_path / "records.jsonl"
    write_jsonl(corpus, examples)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "assignments": {r["run_id"]: "train" if i // 3 < 6 else "validation" if i // 3 < 8 else "test" for i, r in enumerate(examples)},
    }))
    return corpus, split, examples


def test_benefit_training_targets_sibling_changes_and_ranks_within_checkpoint(tmp_path):
    corpus, split, examples = intervention_corpus(tmp_path)
    report = run_experiment(corpus, split, tmp_path / "out", target_kind="benefit", models=["dummy"], feature_sets=["combined"], bootstrap_samples=0)
    assert report["experiment"] == "matched_intervention_benefit"
    assert report["evaluated_tasks"] == 1
    candidate = report["tasks"][task_key(examples[0])]["candidates"]["combined__dummy"]
    ranking = candidate["test"]["ranking"]
    assert ranking["comparable_horizon_buckets"] == 2
    assert ranking["pairs"] == 6
    assert ranking["mean_empirical_selection_regret"] == pytest.approx(.2)
    assert ranking["harmful_intervention_fraction"] == 0
    saved = [json.loads(line) for line in open(candidate["predictions_path"])]
    assert sorted(r["observed_target"] for r in saved) == pytest.approx([-.1, -.1, 0, 0, .2, .2])


def test_inconsistent_sibling_controls_are_rejected(tmp_path):
    corpus, split, _ = intervention_corpus(tmp_path, inconsistent=True)
    with pytest.raises(ValueError, match="inconsistent unchanged controls"):
        run_experiment(corpus, split, tmp_path / "out", target_kind="benefit", models=["dummy"], feature_sets=["combined"])


def test_missing_terminal_measurement_does_not_become_an_earlier_label(tmp_path):
    examples = [record(i) for i in range(30)]
    examples[-1]["metadata"]["source_endpoint_available"] = False
    examples[-1]["outcome"]["value"] = None
    corpus, split = corpus_and_split(tmp_path, examples)
    report = run_experiment(corpus, split, tmp_path / "out", models=["dummy"], feature_sets=["config"], bootstrap_samples=0)
    assert report["excluded"]["unavailable_source_endpoint"] == 1
    assert report["tasks"][task_key(examples[0])]["counts"]["test"] == 3


def test_mlp_cannot_explode_from_a_model_size_column_constant_during_training():
    from threadpoolctl import threadpool_limits
    features = [{"model.parameter_count": 1_000_000, "model.width": 128, "recipe.learning_rate": i / 100} for i in range(20)]
    model = _pipeline("mlp", seed=17, train_count=len(features))
    with threadpool_limits(limits=1):
        model.fit(features, np.sin(np.arange(20) / 10))
        original = model.predict([features[5]])
        larger = model.predict([{**features[5], "model.parameter_count": 1e15, "model.width": 1e9}])
    assert np.array_equal(original, larger)
    assert np.isfinite(larger).all()
