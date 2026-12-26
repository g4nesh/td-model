"""Runner integration: held-out truth isolation and complete attempt accounting."""
import json

import numpy as np
import pytest

from tdmodel import forecasting
from tdmodel.forecasting_data import COHORT_METRICS


class ControlledEstimator:
    """Instrumented model whose development and test rankings disagree."""

    mode = "selection"
    predict_calls = 0

    def __init__(self, name, seed=17):
        self.name, self.seed = name, seed

    def fit(self, cases):
        assert all(case.partition == "train" and case.truth for case in cases)
        if self.mode == "failure" and self.name == "extratrees_prefix" and self.seed == 29:
            raise RuntimeError("Deliberate second-seed failure")
        return self

    def predict(self, cases):
        assert cases and all(case.partition in ("development", "test") for case in cases)
        assert all(case.truth == () for case in cases)
        type(self).predict_calls += 1
        count = sum(len(case.query_steps) for case in cases)
        if self.mode == "failure" and self.name == "last_value":
            return np.full(count, np.nan)
        if self.mode == "selection":
            if self.name == "train_mean":
                value = 2. if cases[0].partition == "development" else 100.
            else:
                value = 3. if cases[0].partition == "development" else 2.
        else:
            value = 2.
        return np.full(count, value)


def fixture_records(path):
    rows = []
    for i in range(15):
        rows.append({
            "schema_version": 1, "run_id": f"run-{i}", "group_id": f"group-{i}",
            "parent_run_id": None, "experiment_type": "pretraining", "recipe_family": "adamw",
            "source": {"name": "ncpl-marin", "url": "https://example.test", "revision": "fixture",
                       "artifact_sha256": "a" * 64, "license": "fixture"},
            "model": {"family": "transformer", "parameter_count": 1000+i},
            "dataset": {"name": "fixture", "version": "fixture", "tokenizer": "fixture"},
            "recipe": {"optimizer": "adamw", "learning_rate": .001},
            "metric": dict(COHORT_METRICS["ncpl-marin"]),
            "budget": {"axis": "steps", "planned": None},
            "curve": [{"step": step, "value": value} for step, value in
                      ((0, 6+i*.01), (2, 5+i*.01), (5, 4+i*.01), (10, 3.5), (50, 2.5), (100, 2.))],
            "outcome": {"status": "unknown", "value": 999.},
            "provenance": {"kind": "measured", "checkpoint_state": "none"}, "metadata": {},
        })
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def configuration(models):
    return {
        "schema_version": 1, "stage": "F1_retrospective_development", "cohorts": ["ncpl-marin"],
        "prefix_fractions": [.05], "query_fractions": [.5, 1.], "common_eligibility_prefix": .05,
        "minimum_prefix_points": 2, "split_seed": 17, "train_fraction": .6,
        "development_fraction": .2, "minimum_partition_groups": 2, "models": models,
        "model_seeds": [17, 29], "wall_seconds_cap": 60, "bootstrap_draws": 20,
        "maximum_records_per_cohort": None,
    }


def test_runner_selects_development_winner_even_when_test_ranking_reverses(tmp_path, monkeypatch):
    records, output = tmp_path / "records.jsonl", tmp_path / "results"
    fixture_records(records)
    monkeypatch.setattr(forecasting, "ForecastBaseline", ControlledEstimator)
    monkeypatch.setattr(ControlledEstimator, "mode", "selection")
    monkeypatch.setattr(ControlledEstimator, "predict_calls", 0)
    forecasting.run_experiment(records, output, configuration(["train_mean", "last_value"]))
    summary = json.loads((output / "summary.json").read_text())
    panel = summary["panels"][0]
    assert panel["selected_by_development"] == "train_mean"
    assert panel["models"]["train_mean"]["scores"]["test"]["terminal_mae"] == 98.
    assert panel["models"]["last_value"]["scores"]["test"]["terminal_mae"] == 0.
    assert ControlledEstimator.predict_calls == 4
    receipts = list(output.rglob("*-predictions.jsonl"))
    assert receipts
    for path in receipts:
        for line in path.read_text().splitlines():
            receipt = json.loads(line)
            assert "truth" not in receipt
            assert receipt["cutoff_step"] == 5
            assert receipt["last_observed_step"] == 5
            assert receipt["prospective_sealing"] is False
    assert (output / "artifact-manifest.json").is_file()


def test_runner_retains_invalid_and_partial_seed_attempts_without_selecting_them(tmp_path, monkeypatch):
    records, output = tmp_path / "records.jsonl", tmp_path / "results"
    fixture_records(records)
    monkeypatch.setattr(forecasting, "ForecastBaseline", ControlledEstimator)
    monkeypatch.setattr(ControlledEstimator, "mode", "failure")
    forecasting.run_experiment(records, output,
                               configuration(["train_mean", "last_value", "extratrees_prefix"]))
    summary = json.loads((output / "summary.json").read_text())
    panel = summary["panels"][0]
    assert panel["selected_by_development"] == "train_mean"
    assert panel["models"]["last_value"]["status"] == "incomplete_or_failed"
    assert panel["models"]["extratrees_prefix"]["status"] == "incomplete_or_failed"
    assert len(summary["attempts"]) == 4
    assert sum(attempt["status"] == "failed" for attempt in summary["attempts"]) == 2
    assert not list(output.rglob("extratrees_prefix-ensemble-*-predictions.jsonl"))
    assert list(output.rglob("extratrees_prefix-17-test-predictions.jsonl"))


def test_size_holdout_is_invariant_to_order_and_excludes_entire_largest_scale():
    rows = [{"group_id": i, "model": {"parameter_count": 100 if i < 8 else 200}}
            for i in range(10)]
    split = forecasting.largest_size_split(rows, 23, .25)
    assert split == forecasting.largest_size_split(list(reversed(rows)) + [rows[0]], 23, .25)
    assert {i for i in split if split[i] == "test"} == {8, 9}
    assert list(split.values()).count("development") == 2
    with pytest.raises(ValueError, match="Mixed-size"):
        forecasting.largest_size_split(rows + [dict(rows[-1], group_id=0)], 23, .25)
    with pytest.raises(ValueError, match="known positive"):
        forecasting.largest_size_split(rows + [{"group_id": 10, "model": {}}], 23, .25)
