import json

import numpy as np
import pytest

from tdmodel import horizon_laws as laws


def row(name, lr=.001, steps=200, schedule="flat", labels=True):
    result = dict(run_id=name, recipe=name, lr=lr, wd=.1, steps=steps,
                  schedule=schedule, seed=17, prefix=[5.7, 5.6, 5.4, 5.1], state={})
    if labels:
        result["future"] = [3. - i * .01 for i in range(19)]
    return result


def test_targets_cannot_supply_hidden_future_or_extra_fields():
    train = [row("train")]
    with pytest.raises(ValueError, match="targets cannot contain future"):
        laws.forecast(train, [row("target")])
    with pytest.raises(ValueError, match="targets cannot contain future"):
        laws.forecast(train, [{**row("target", labels=False), "outcome": 2.}])
    with pytest.raises(ValueError, match="overlap"):
        laws.forecast(train, [row("train", labels=False)])


def test_schedule_clock_accounts_for_absolute_updates_and_unseen_linear_schedule():
    flat, cosine, linear = [row("t", schedule=s) for s in ("flat", "cosine", "linear")]
    arrays = [laws.schedule(r) for r in (flat, cosine, linear)]
    np.testing.assert_array_equal(arrays[0][:10], arrays[1][:10])
    np.testing.assert_array_equal(arrays[0][:10], arrays[2][:10])
    assert arrays[0][-1] == pytest.approx(.001)
    assert arrays[1][-1] == pytest.approx(.0001)
    assert arrays[2][-1] == pytest.approx(.0001)
    clock = laws.exposure(laws.prepare([flat, row("long", steps=800)], .001), 1.)
    assert clock[1, -1] > 3.9 * clock[0, -1]
    assert np.all(np.diff(clock, axis=1) > 0)


def fixed_fit(data, labels, **options):
    coefficients = [2.2, 3.5, 25., 1.4, .8, 0.]
    if options.get("extended"):
        coefficients += [.2, .5, 0.]
    return dict(coefficients=coefficients, raw_steps=options.get("raw", False),
                extended=options.get("extended", False), converged=True)


def test_target_cohort_order_state_and_identity_cannot_change_forecast(monkeypatch):
    monkeypatch.setattr(laws, "fit_law", fixed_fit)
    train = [row("a"), row("b", lr=.002)]
    target = row("target", lr=.0015, steps=800, schedule="linear", labels=False)
    first, meta = laws.forecast(train, [target])
    changed = {**target, "state": {"grad_future_sentinel": object()}, "seed": 999, "recipe": "different"}
    other = row("other", lr=.009, steps=1200, labels=False)
    second, _ = laws.forecast(list(reversed(train)), [other, changed])
    assert all(first[m]["target"] == second[m]["target"] for m in laws.METHODS)
    assert meta["reference_lr"] == pytest.approx(.0015)
    json.dumps(meta, allow_nan=False)


def test_prefix_calibration_uses_only_one_targets_four_observations(monkeypatch):
    monkeypatch.setattr(laws, "fit_law", fixed_fit)
    target = row("t", steps=800, labels=False)
    original, _ = laws.forecast([row("a")], [target])
    faster = {**target, "prefix": [5.7, 5., 4.5, 4.]}
    changed, _ = laws.forecast([row("a")], [faster])
    assert original[laws.PRIMARY]["t"] != changed[laws.PRIMARY]["t"]
    assert all(len(changed[m]["t"]) == 19 for m in laws.METHODS)


def test_fitted_law_extrapolates_a_known_synthetic_response_and_is_json_safe():
    train = []
    for i, lr in enumerate((.0005, .001, .002)):
        r = row(f"train-{i}", lr=lr)
        data = laws.prepare([r], .001)
        exposure = laws.exposure(data, .8)
        curve = (2.2 + 3.5 / (1 + (exposure / 25.) ** 1.4))[0]
        r["prefix"], r["future"] = curve[:4].tolist(), curve[4:].tolist()
        train.append(r)
    target = row("new", steps=800, labels=False)
    exposure = laws.exposure(laws.prepare([target], .001), .8)
    truth = (2.2 + 3.5 / (1 + (exposure / 25.) ** 1.4))[0]
    target["prefix"] = truth[:4].tolist()
    prediction, parameters = laws.forecast(train, [target])
    np.testing.assert_allclose(prediction["law_lr_integral"]["new"], truth[4:], atol=.015)
    assert all(np.isfinite(prediction[m]["new"]).all() and min(prediction[m]["new"]) >= 0 for m in laws.METHODS)
    assert parameters["primary"] == laws.PRIMARY
    assert parameters["training_run_ids"] == ["train-0", "train-1", "train-2"]
    json.dumps(parameters, allow_nan=False)
