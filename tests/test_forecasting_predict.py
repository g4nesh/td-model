from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pytest

from tdmodel.forecasting_data import COHORT_METRICS, materialize
from tdmodel.forecasting_models import ForecastBaseline
from tdmodel.forecasting_predict import build_query_case, predict


def record():
    return {
        "run_id": "future-run", "group_id": "future-family",
        "source": {"name": "ncpl-marin"}, "metric": dict(COHORT_METRICS["ncpl-marin"]),
        "model": {"parameter_count": 1000}, "recipe": {"optimizer": "adamw", "learning_rate": .001},
        "budget": {"axis": "steps", "planned": 100},
        "curve": [{"step": step, "value": value} for step, value in [(0, 5), (2, 4.5), (5, 4), (10, 3.5), (30, 3), (100, 2)]],
        "outcome": {"status": "unknown", "value": 2},
    }


def model_path(tmp_path, name="power_curve"):
    training = materialize(record(), .1, [.3, .5, 1], partition="train")
    model = ForecastBaseline(name).fit([training])
    path = tmp_path / f"{name}.joblib"
    joblib.dump(model, path)
    return path


def test_explicit_queries_do_not_require_future_timestamps_or_labels():
    full = record()
    prefix = deepcopy(full)
    prefix["curve"] = [p for p in prefix["curve"] if p["step"] <= 10]
    prefix["outcome"]["value"] = None
    original = build_query_case(full, .1, horizon=100, query_steps=[25, 55, 100])
    forecast = build_query_case(prefix, .1, horizon=100, query_steps=[25, 55, 100])
    assert forecast.query_steps == (25, 55, 100)
    assert forecast.truth == ()
    assert original == forecast
    assert len(forecast.prefix) == 4


def test_future_perturbations_do_not_affect_receipt_or_predictions(tmp_path):
    path = model_path(tmp_path)
    first = record()
    changed = deepcopy(first)
    changed["curve"] = changed["curve"][:4] + [{"step": 13, "value": float("nan")}, {"step": 9000, "value": -1e30}]
    changed["outcome"] = {"status": "failed", "value": None}
    a = predict([path], [first], .1, 100, [25, 55, 100], tmp_path / "a.json")
    b = predict([path], [changed], .1, 100, [25, 55, 100], tmp_path / "b.json")
    assert a["receipts"] == b["receipts"]
    assert "truth" not in a["receipts"][0]
    assert a["outcomes_verified"] is False


def test_zero_prefix_has_no_initialization_observation():
    forecast = build_query_case(record(), 0, horizon=100, query_steps=[5, 100])
    assert forecast.prefix == ()
    empty = record()
    empty.pop("curve")
    assert forecast == build_query_case(empty, 0, horizon=100, query_steps=[5, 100])


@pytest.mark.parametrize("queries", [[], [10, 100], [100, 50], [25, 25], [101], [float("nan")], [True]])
def test_invalid_query_grids_are_rejected(queries):
    with pytest.raises(ValueError):
        build_query_case(record(), .1, horizon=100, query_steps=queries)


def test_unsupported_metrics_and_missing_positive_prefix_rejected():
    wrong = record()
    wrong["metric"]["name"] = "unregistered"
    with pytest.raises(ValueError, match="Unsupported"):
        build_query_case(wrong, .1, horizon=100, query_steps=[100])
    missing = record()
    missing["curve"] = []
    with pytest.raises(ValueError, match="no visible"):
        build_query_case(missing, .1, horizon=100, query_steps=[100])


@pytest.mark.parametrize("budget", [{"axis": "tokens"}, {"axis": "epochs"}, {}, None])
def test_future_budget_must_use_the_model_training_step_units(budget):
    wrong = record()
    wrong["budget"] = budget
    with pytest.raises(ValueError, match="budget.axis='steps'"):
        build_query_case(wrong, .1, horizon=100, query_steps=[100])


def test_receipts_roundtrip_ensemble_and_immutable_output(tmp_path):
    first = model_path(tmp_path, "train_mean")
    second = model_path(tmp_path, "last_value")
    output = tmp_path / "predictions.json"
    payload = predict([first, second], [record()], .1, 100, [25, 100], output)
    assert json.loads(output.read_text()) == payload
    receipt = payload["receipts"][0]
    np.testing.assert_allclose(receipt["predictions"], np.mean(receipt["member_predictions"], axis=0))
    assert len(receipt["model_sha256s"]) == 2
    assert len(receipt["receipt_sha256"]) == 64
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        predict([first], [record()], .1, 100, [100], output)
    assert output.read_bytes() == before


class InvalidMember:
    def predict(self, cases):
        return np.full(sum(len(c.query_steps) for c in cases), np.nan)


def test_failed_ensemble_member_is_not_silently_dropped(tmp_path):
    valid = model_path(tmp_path)
    invalid = tmp_path / "invalid.joblib"
    joblib.dump(InvalidMember(), invalid)
    output = tmp_path / "bad.json"
    with pytest.raises(ValueError, match="invalid predictions"):
        predict([valid, invalid], [record()], .1, 100, [100], output)
    assert not output.exists()


def test_cli_forecasts_prefix_only_record(tmp_path):
    model = model_path(tmp_path)
    prefix = record()
    prefix["curve"] = prefix["curve"][:4]
    prefix["outcome"]["value"] = None
    records = tmp_path / "prefix.jsonl"
    records.write_text(json.dumps(prefix)+"\n")
    output = tmp_path / "future.json"
    result = subprocess.run([sys.executable, "-m", "tdmodel.forecasting_predict", "--model", str(model),
                             "--records", str(records), "--prefix-fraction", ".1", "--horizon", "100",
                             "--query-steps", "25", "55", "100", "--output", str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["receipts"][0]["query_steps"] == [25, 55, 100]
