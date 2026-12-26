from dataclasses import replace

import numpy as np
import pytest

from scripts import paired_forecast as pilot


def grid():
    return [pilot.Context(i, r, pilot.RATES[i // 3], pilot.DECAYS[i % 3], 3 + i*.01,
                          (.5, .6, .7), 3., (2.+r*.1,)*5) for i in range(12) for r in range(2)]


def test_target_context_ignores_future_and_outcome_even_if_present():
    target = {"metadata": {"poc_recipe_index": 1, "poc_replicate": 0,
                           "observed_telemetry": [dict(step=50, train_loss=2, gradient_norm=1, weight_norm=6)]},
              "recipe": dict(learning_rate=.0003, weight_decay=.1),
              "curve": [dict(step=50, value=2.7)]}
    small = {**target, "curve": target["curve"] + [dict(step=t, value=2.) for t in pilot.QUERIES]}
    baseline = pilot.context(target, small)
    target["curve"].append(dict(step=1000, value=-123))
    target["metadata"].update(no_change_final_loss=0, observed_prefix=target["curve"])
    target["metadata"]["observed_telemetry"].append(dict(step=100, train_loss=15))
    target["outcome"] = dict(value=50)
    assert pilot.context(target, small) == baseline


@pytest.mark.parametrize("field,fold_count", [("lr", 4), ("recipe", 12)])
def test_holdout_owns_both_seeds_and_cannot_influence_its_forecast(field, fold_count, tmp_path):
    rows = grid()
    y = np.arange(120, dtype=float).reshape(24, 5)
    full, folds = pilot.replay(rows, y, field, tmp_path, float("inf"))
    assert len(folds) == fold_count
    assert sorted(i for f in folds for i in f["prediction_indices"]) == list(range(24))
    alt = tmp_path / "changed"
    alt.mkdir()
    test = folds[0]["prediction_indices"]
    assert len(test) == 24 // fold_count
    y[test] += 500
    changed, _ = pilot.replay(rows, y, field, alt, float("inf"))
    for name in full:
        np.testing.assert_array_equal(full[name][test], changed[name][test])


def test_same_recipe_and_duplicate_scale_context_are_rejected_or_isolated():
    rows = grid()
    with pytest.raises(ValueError, match="overlap"):
        pilot.forecast(rows, np.ones((24, 5)), rows[:2])
    y = np.arange(110, dtype=float).reshape(22, 5)
    _, a = pilot.forecast(rows[2:], y, rows[:2])
    altered = [replace(r, anchor=(9.,)*5, small50=4.) for r in rows[:2]]
    _, b = pilot.forecast(rows[2:], y, altered)
    for name in ["mean", "rate_lookup", "recipe", "prefix", "telemetry"]:
        np.testing.assert_array_equal(a[name], b[name])
    assert not np.array_equal(a["copy"], b["copy"])


def test_gap_model_recovers_constant_gap_on_unseen_anchor():
    rows = grid()
    y = np.array([c.anchor for c in rows[2:]]) - .25
    held = [replace(r, anchor=(2.9,)*5) for r in rows[:2]]
    _, pred = pilot.forecast(rows[2:], y, held)
    np.testing.assert_allclose(pred["difference"], 2.65)
    np.testing.assert_allclose(pred["mean_gap"], 2.65)
