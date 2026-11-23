from dataclasses import replace

import numpy as np
import pytest

from tdmodel.forecasting import blind, paired_interval, score, split_groups
from tdmodel.forecasting_data import ForecastCase


def case(run_id, group_id, truth=(4., 3.)):
    return ForecastCase(run_id=run_id, group_id=group_id, cohort="ncpl-marin", partition="test",
                        horizon=100., cutoff=5., prefix=((0., 6.), (5., 5.)),
                        query_steps=(50., 100.), truth=truth, config_features=(), prefix_sha256="a" * 64)


def test_group_balancing_does_not_count_repetitions_as_new_families():
    cases = [case("a", "g1"), case("b", "g1"), case("c", "g2")]
    values = [4., 3., 4., 3., 8., 7.]
    metrics = score(cases, values)
    assert metrics["terminal_mae"] == 2.
    assert metrics["suffix_mae"] == 2.
    assert metrics["terminal_rmse"] == pytest.approx(np.sqrt(8.))


def test_predictor_inputs_have_no_future_truth():
    original = case("a", "g")
    hidden = blind([original])[0]
    assert hidden.truth == ()
    assert hidden.prefix == original.prefix
    assert hidden.prefix_sha256 == original.prefix_sha256
    assert original.truth == (4., 3.)


def test_invalid_prediction_does_not_shrink_denominator():
    assert score([case("a", "g")], [np.nan, 3.])["status"] == "invalid_predictions"
    assert score([case("a", "g")], [3.])["status"] == "invalid_predictions"


def test_split_stable_to_order_replicas_and_label_changes():
    rows = [{"group_id": f"g{i}", "outcome": i} for i in range(20)]
    expected = split_groups(rows, 17, .6, .2)
    changed = list(reversed(rows)) + [{"group_id": "g1", "outcome": 999}]
    assert split_groups(changed, 17, .6, .2) == expected
    assert list(expected.values()).count("train") == 12


def test_paired_bootstrap_sign_and_common_support():
    baseline = {"group_terminal_mae": {"a": 3., "b": 2.}}
    candidate = {"group_terminal_mae": {"a": 2., "b": 1.}}
    result = paired_interval(baseline, candidate, draws=20)
    assert result["candidate_improvement"] == 1.
    assert result["descriptive_95_percentile_interval"] == [1., 1.]
    with pytest.raises(ValueError):
        paired_interval(baseline, {"group_terminal_mae": {"a": 1.}})
