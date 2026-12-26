import copy
import json
import math

import numpy as np
import pytest

from tdmodel import architecture_forecast as af


def complete(name, lr, wd, schedule, cell="transformer_small", params=100000, offset=0.):
    decay = .06 if schedule == "cosine" else 0.
    level = 3. + .08 * math.log(lr / .0009) + .2 * wd + offset
    return dict(run_id=name, seed=17, cell=cell, params=params, steps=800, lr=lr, wd=wd,
                schedule=schedule, prefix=[5.7 + offset, 5.3 + offset, 4.7 + offset, 4.1 + offset],
                future=[level - .3 * float(t) - decay * float(t) for t in af.QUERIES])


def examples():
    history = [complete(f"history-{i}-{j}-{s}", rate, wd, schedule)
               for i, rate in enumerate((.0003, .0009, .0027)) for j, wd in enumerate((.05, .2))
               for s, schedule in enumerate(("flat", "cosine"))]
    donors = [complete(f"donor-{i}-{s}", rate, .075, schedule, "gru_large", 200000, offset=.2)
              for i, rate in enumerate((.0003, .0009, .0027)) for s, schedule in enumerate(("flat", "cosine"))]
    visible = {k: v for k, v in complete("held", .00068, .075, "cosine", "gru_large", 200000, offset=.3).items()
               if k in af.VISIBLE}
    return history, donors, visible


def test_bundle_json_round_trip_and_exact_input_boundary():
    history, donors, visible = examples()
    model = af.fit(history, donors)
    result = af.predict(json.loads(json.dumps(model, allow_nan=False)), visible)
    assert set(result) == set(af.ZERO_METHODS + af.DONOR_METHODS)
    assert all(len(v) == 19 and np.isfinite(v).all() and min(v) >= 0 for v in result.values())
    for key in ("future", "run_id", "seed", "companion_runs"):
        with pytest.raises(ValueError, match="Unexpected fields"):
            af.predict(model, {**visible, key: []})


def test_source_only_outputs_cannot_depend_on_calibration_labels():
    history, donors, visible = examples()
    first = af.predict(af.fit(history, donors), visible)
    changed = copy.deepcopy(donors)
    for row in changed:
        row["future"] = [v + .8 for v in row["future"]]
        row["prefix"] = [v + .7 for v in row["prefix"]]
    second = af.predict(af.fit(history, changed), visible)
    assert all(first[name] == second[name] for name in af.ZERO_METHODS)
    assert first["donor_curve"] != second["donor_curve"]
    no_donors = af.predict(af.fit(history, []), visible)
    assert set(no_donors) == set(af.ZERO_METHODS)
    assert all(no_donors[name] == first[name] for name in af.ZERO_METHODS)


def test_plan_only_methods_ignore_target_prefix_and_calibration_interpolates_log_lr():
    history, donors, visible = examples()
    model = af.fit(history, donors)
    first = af.predict(model, visible)
    second = af.predict(model, {**visible, "prefix": [6., 5.8, 5.4, 5.]})
    for name in ("zero_plan_interp", "zero_plan_nearest", "donor_curve", "donor_middle_residual",
                 "donor_three_residual", "donor_schedule_difference"):
        assert first[name] == second[name]
    assert first["zero_normalized_drop"] != second["zero_normalized_drop"]
    lower = next(r for r in donors if r["lr"] == .0003 and r["schedule"] == "cosine")
    upper = next(r for r in donors if r["lr"] == .0009 and r["schedule"] == "cosine")
    weight = math.log(visible["lr"] / .0003) / math.log(3.)
    np.testing.assert_allclose(first["donor_curve"], (1 - weight) * np.array(lower["future"]) + weight * np.array(upper["future"]))


def test_cross_schedule_method_does_not_read_same_schedule_donor_labels():
    history, donors, visible = examples()
    first = af.predict(af.fit(history, donors), visible)
    changed = copy.deepcopy(donors)
    for r in changed:
        if r["schedule"] == visible["schedule"]:
            r["future"] = [x + .5 for x in r["future"]]
    second = af.predict(af.fit(history, changed), visible)
    assert first["donor_schedule_difference"] == second["donor_schedule_difference"]
    assert first["donor_curve"] != second["donor_curve"]


def test_middle_anchor_uses_only_one_anchor_and_history_interpolates_weight_decay():
    history, donors, visible = examples()
    first = af.predict(af.fit(history, donors), visible)
    changed = copy.deepcopy(donors)
    for r in changed:
        if r["lr"] != .0009:
            r["future"] = [x + .4 for x in r["future"]]
    second = af.predict(af.fit(history, changed), visible)
    assert first["donor_middle_residual"] == second["donor_middle_residual"]
    low = af.source_interpolation(history, visible["lr"], .05, "cosine")
    high = af.source_interpolation(history, visible["lr"], .2, "cosine")
    np.testing.assert_allclose(first["zero_plan_interp"], (low + (high - low) / 6)[4:])


def test_malformed_or_unbracketed_calibration_is_rejected():
    history, donors, visible = examples()
    with pytest.raises(ValueError, match="three matched"):
        af.fit(history, donors[:-1])
    with pytest.raises(ValueError, match="overlapping"):
        af.fit(history, donors + [history[0]])
    model = af.fit(history, donors)
    with pytest.raises(ValueError, match="bracketed"):
        af.predict(model, {**visible, "lr": .004})
    with pytest.raises(ValueError, match="parameter count/WD"):
        af.predict(model, {**visible, "params": 300000})


def test_fits_are_order_independent_and_do_not_retain_mutable_caller_objects():
    history, donors, visible = examples()
    model = af.fit(history, donors)
    expected = af.predict(model, visible)
    reordered = af.fit(list(reversed(history)), list(reversed(donors)))
    assert expected == af.predict(reordered, visible)
    history[0]["future"][0] = 999.
    donors[0]["future"][0] = 999.
    assert expected == af.predict(model, visible)
