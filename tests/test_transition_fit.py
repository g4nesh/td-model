import copy
import json

import numpy as np
import pytest

from tdmodel import transition_fit as tf


def panel():
    rows = []
    for j, rate in enumerate((.0003, .0005, .0009, .0015, .0027)):
        for schedule in ("flat", "cosine"):
            for seed in range(4):
                shift = 15 * seed + 8 * j
                loss = (3.2 - 1 / (1 + np.exp(-(tf.GRID - 300 + shift)/70)) + .1*(schedule == "cosine")*tf.GRID/800).tolist()
                state = [dict(grad_norm=.5 + seed*.1 + i*.02, adam_m=.01*(j+1)*(i+1), loss_mean=loss[i+1], adam_constant=1.) for i in range(4)]
                rows.append(dict(cell="gru_large", lr=rate, schedule=schedule, seed=seed, run_id=f"{j}-{schedule}-{seed}", loss=loss, state=state))
    return rows


def visible(row, cutoff):
    n = cutoff//40
    return {k: (v[:n+1] if k == "loss" else v[:n] if k == "state" else v) for k,v in row.items() if k in tf.VISIBLE}


@pytest.fixture(scope="module")
def fitted():
    rows = panel()
    return rows, tf.fit(rows)


def test_json_roundtrip_and_all_cutoffs(fitted):
    rows, model = fitted
    restored = json.loads(json.dumps(model, allow_nan=False))
    for cutoff in tf.CUTOFFS:
        v = visible(rows[1], cutoff)
        actual = tf.predict(restored, v)
        assert actual == tf.predict(model, v)
        assert set(actual) == set(tf.METHODS)
        assert all(len(x) == 16 and np.isfinite(x).all() and min(x) >= 0 for x in actual.values())
    assert model["query_steps"] == list(range(200, 801, 40))


def test_strict_boundary_and_invalid_inputs(fitted):
    rows, model = fitted
    v = visible(rows[0], 40)
    for key in ("future", "seed", "run_id", "other_runs"):
        with pytest.raises(ValueError, match="Unexpected fields"):
            tf.predict(model, {**v, key: []})
    with pytest.raises(ValueError, match="cutoff"):
        tf.predict(model, visible(rows[0], 80))
    with pytest.raises(ValueError, match="support"):
        tf.predict(model, {**v, "lr": .1})
    bad = copy.deepcopy(v); bad["state"][0]["grad_norm"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        tf.predict(model, bad)
    with pytest.raises(ValueError, match="five-rate"):
        tf.fit(rows[:-1])


def test_masks_and_constant_columns(fitted):
    rows, model = fitted
    v = visible(rows[0], 160); base = tf.predict(model, v)
    grad = copy.deepcopy(v)
    for s in grad["state"]: s["grad_norm"] += 3
    changed = tf.predict(model, grad)
    for method in ("recipe_mean", "timing_loss", "timing_adam", "residual_loss"):
        assert changed[method] == base[method]
    assert changed["timing_grad"] != base["timing_grad"]
    adam = copy.deepcopy(v)
    for s in adam["state"]: s["adam_m"] += 3
    changed = tf.predict(model, adam)
    for method in ("recipe_mean", "timing_loss", "timing_grad", "residual_loss"):
        assert changed[method] == base[method]
    const = copy.deepcopy(v)
    for s in const["state"]: s["adam_constant"] = 1234
    assert tf.predict(model, const) == base


def test_recipe_control_and_log_interpolation(fitted):
    rows, model = fitted
    v = visible(rows[0], 40); v["lr"] = np.sqrt(.0003*.0005).item()
    result = tf.predict(model, v)
    means = [r for r in model["means"] if r["schedule"] == "flat" and r["lr"] in (.0003,.0005)]
    np.testing.assert_allclose(result["recipe_mean"], np.mean([r["loss"][5:] for r in means], 0))
    v["loss"] = [5., 4.]
    assert tf.predict(model, v)["recipe_mean"] == result["recipe_mean"]


def test_determinism_detachment_and_rate_exclusion(fitted):
    rows, model = fitted
    assert tf.fit(list(reversed(rows))) == model
    reduced = copy.deepcopy(model["means"])
    for r in reduced:
        if r["lr"] == .0009: r["loss"] = [999.]*21
    np.testing.assert_array_equal(tf._reference(reduced, .0009, "flat", exclude=.0009),
                                  tf._reference(model["means"], .0009, "flat", exclude=.0009))
    before = tf.predict(model, visible(rows[0], 40))
    rows = copy.deepcopy(rows); rows[0]["loss"][-1] += 100
    assert tf.predict(model, visible(rows[0], 40)) == before


def test_later_development_state_cannot_enter_earlier_cutoff(fitted):
    rows, model = fitted
    changed = copy.deepcopy(rows)
    for row in changed:
        for state in row["state"][1:]:
            for key in state:
                state[key] += 1000
    refitted = tf.fit(changed)
    assert model["cutoffs"]["40"] == refitted["cutoffs"]["40"]
    assert model["shift_labels_steps"] == refitted["shift_labels_steps"]
