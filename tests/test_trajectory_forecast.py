import json

import numpy as np
import pytest

from tdmodel import trajectory_forecast as tf


def rows():
    return [{"run_id": f"r{recipe}-{steps}-{schedule}-{seed}", "recipe": f"r{recipe}",
             "lr": .001 * (recipe + 1), "wd": .01 * recipe, "steps": steps,
             "schedule": schedule, "seed": seed,
             "prefix": [4., 3.8, 3.6, 3.4 + recipe * .02],
             "future": [3.3 - j * .02 + recipe * .04 + seed * .001 for j in range(19)],
             "state": {"grad_norm": .2 + seed * .01, "adam_norm": .001 * seed,
                       "loss_variance": .02 + recipe * .01}}
            for recipe in range(4) for steps in (200, 400)
            for schedule in ("flat", "cosine") for seed in ((7, 11) if steps == 200 else (13, 17))]


def plan(data):
    return [{k: r[k] for k in tf.PLAN_FIELDS} for r in data]


def test_recipe_folds_keep_all_seeds_budgets_and_schedules_together():
    data = rows()
    folds = tf.validate_plan(plan(data))
    assert folds == {"r0": 0, "r1": 1, "r2": 2, "r3": 3}
    assert all(sum(folds[r["recipe"]] == f for r in data) == 8 for f in range(4))
    bad = plan(data)
    bad[0]["recipe"] = "alias"
    with pytest.raises(ValueError, match="recipe identity"):
        tf.validate_plan(bad)


def test_input_requires_complete_consistent_state_and_exact_plan(tmp_path):
    data = rows()
    for row in data:
        (tmp_path / (row["run_id"] + ".json")).write_text(json.dumps(row))
    loaded, keys = tf.load_inputs(plan(data), tmp_path)
    assert len(loaded) == 32 and keys == ("adam_norm", "grad_norm", "loss_variance")
    changed = {**data[0], "prefix": data[0]["prefix"] + [0.]}
    (tmp_path / (changed["run_id"] + ".json")).write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="prefix"):
        tf.load_inputs(plan(data), tmp_path)


def test_features_ignore_future_seed_and_identity_and_state_masks_are_explicit():
    data = rows()[:2]
    keys = tuple(sorted(data[0]["state"]))
    before = tf.visible_features(data, keys)
    altered = [{**r, "future": object(), "seed": -9, "recipe": "hidden", "run_id": "hidden"} for r in data]
    np.testing.assert_array_equal(tf.visible_features(altered, keys), before)
    assert tf.state_mask("progress", keys).tolist() == [1.] * 8 + [0., 0., 0.]
    assert tf.state_mask("progress_loss", keys)[8:].tolist() == [0., 0., 1.]
    assert tf.state_mask("progress_update", keys)[8:].tolist() == [1., 1., 0.]
    assert tf.state_mask("progress_full", keys).tolist() == [1.] * 11


def test_constant_source_features_are_masked_on_unseen_target_values():
    data = rows()
    train = [r for r in data if r["steps"] == 200 and r["schedule"] == "flat"]
    target = [r for r in data if r["steps"] == 400 and r["schedule"] == "cosine"]
    keys = tuple(sorted(train[0]["state"]))
    transform = tf.fit_feature_transform(train, keys, "progress_full")
    assert transform["constant_columns"][2:4] == [True, True]
    assert transform["mask"][2:4] == [0., 0.]
    assert transform["scale"][2:4] == [1., 1.]
    assert transform["mask"][0] == 1.  # Source LR variation remains available.
    x = tf.visible_features(target, keys)
    standardized = (x - transform["mean"]) / transform["scale"] * transform["mask"]
    np.testing.assert_array_equal(standardized[:, 2:4], 0.)
    changed = [{**r, "future": object()} for r in train]
    assert tf.fit_feature_transform(changed, keys, "progress_full") == transform


def test_near_constant_threshold_prevents_float_roundoff_extrapolation():
    data = rows()[:2]
    data[1]["state"]["grad_norm"] = data[0]["state"]["grad_norm"] + 1e-12
    keys = tuple(sorted(data[0]["state"]))
    transform = tf.fit_feature_transform(data, keys, "progress_full")
    index = 8 + keys.index("grad_norm")
    assert transform["constant_columns"][index]
    assert transform["mask"][index] == 0. and transform["scale"][index] == 1.


@pytest.mark.parametrize("transfer,source,target", [("steps", 200, 400), ("schedule", "flat", "cosine")])
def test_transfer_has_neither_target_direction_labels_nor_related_recipe_twins(transfer, source, target):
    data = rows()
    folds = tf.validate_plan(plan(data))
    splits = tf.split_rows(data, folds, transfer)
    assert len(splits) == 4
    tested = []
    for _, train, held in splits:
        assert all(r[transfer] == source for r in train)
        assert all(r[transfer] == target for r in held)
        assert not ({r["recipe"] for r in train} & {r["recipe"] for r in held})
        tested.extend(r["run_id"] for r in held)
        prediction, evidence = tf.lookup(train, {**held[0], "future": object()}, transfer)
        assert prediction.shape == (19,) and evidence["policy"].startswith("source_")
    assert len(tested) == len(set(tested)) == 16


def test_clock_uses_only_known_discrete_schedule_and_has_correct_endpoints():
    data = rows()
    x = tf.clocks(data)
    assert x.shape == (32, 19)
    np.testing.assert_allclose(x[:, -1], 1.)
    assert np.all(np.diff(x, axis=1) > 0)
    for i, row in enumerate(data):
        if row["schedule"] == "flat":
            np.testing.assert_allclose(x[i], (tf.FRACTIONS - .05) / .95, rtol=1e-6)
        else:
            assert x[i, 0] > (tf.FRACTIONS[0] - .05) / .95
    assert tf.lr_multipliers(200, "cosine")[-1] == pytest.approx(.1)
    assert tf.lr_multipliers(200, "flat")[9] == pytest.approx(1.)


def test_lookup_reads_training_labels_only_and_records_fallback():
    data = rows()
    train = [r for r in data if r["recipe"] != "r0"]
    target = {**data[0], "future": object()}
    prediction, meta = tf.lookup(train, target)
    expected = np.mean([r["future"] for r in train if r["lr"] == .002 and r["steps"] == 200 and r["schedule"] == "flat"], axis=0)
    np.testing.assert_allclose(prediction, expected)
    assert "clamped" in meta["policy"]
    assert set(meta["training_run_ids"]).isdisjoint(r["run_id"] for r in data if r["recipe"] == "r0")


def test_swap_changes_only_state_and_matches_both_seeds_within_cell():
    data = rows()[:8]
    swapped, donors = tf.swapped_state(data)
    by_id = {r["run_id"]: r for r in data}
    for original, altered in zip(data, swapped):
        donor = by_id[donors[original["run_id"]]]
        assert donor["seed"] != original["seed"]
        assert all(donor[k] == original[k] for k in ("recipe", "steps", "schedule"))
        assert {k: v for k, v in original.items() if k != "state"} == {k: v for k, v in altered.items() if k != "state"}
        assert altered["state"] == donor["state"]


@pytest.mark.skipif(tf.torch is None, reason="PyTorch training extra unavailable")
def test_capacity_monotone_warp_and_deterministic_blind_prediction():
    torch = tf.torch
    torch.set_num_threads(1)
    data = rows()
    train, held = data[8:], data[:8]
    keys = tuple(sorted(train[0]["state"]))
    nets = [tf.TrajectoryNet(11, method) for method in tf.FIT_METHODS]
    assert len({sum(p.numel() for p in net.parameters()) for net in nets}) == 1
    grid = torch.linspace(0, 1, 31).expand(2, -1)
    _, coordinate, weights = nets[2](torch.zeros(2, 11), grid)
    assert torch.all(torch.diff(coordinate, dim=1) >= 0)
    torch.testing.assert_close(coordinate[:, 0], torch.zeros(2))
    torch.testing.assert_close(coordinate[:, -1], torch.ones(2))
    torch.testing.assert_close(weights.sum(1), torch.ones(2))
    fitted, transform, _ = tf.fit_one(train, keys, "progress_full", 17, "cpu", epochs=3)
    np.testing.assert_allclose(transform["mean"], tf.visible_features(train, keys).mean(0))
    p1 = tf.predict(fitted, transform, held, "cpu")[0]
    poisoned = [{**r, "future": object()} for r in held]
    p2 = tf.predict(fitted, transform, poisoned, "cpu")[0]
    np.testing.assert_array_equal(p1, p2)
    repeated, transform2, _ = tf.fit_one(train, keys, "progress_full", 17, "cpu", epochs=3)
    np.testing.assert_array_equal(p1, tf.predict(repeated, transform2, poisoned, "cpu")[0])


@pytest.mark.skipif(tf.torch is None, reason="PyTorch training extra unavailable")
def test_end_to_end_preserves_every_fit_and_complete_ensembles(tmp_path):
    data = rows()
    source = tmp_path / "input"
    source.mkdir()
    for row in data:
        (source / (row["run_id"] + ".json")).write_text(json.dumps(row))
    binding = tmp_path / "plan.json"
    binding.write_text(json.dumps(plan(data)))
    output = tmp_path / "out"
    result = tf.run(binding, source, output, "cpu", epochs=1)
    assert result["fits"] == 72
    predictions = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert len(predictions) == 32 * 8
    assert len(list(output.glob("*.pt"))) == 72
    assert all(len(r["prediction"]) == 19 for r in predictions)
    assert len({(r["run_id"], r["method"]) for r in predictions}) == len(predictions)
    with pytest.raises(FileExistsError):
        tf.run(binding, source, output, "cpu", epochs=1)
