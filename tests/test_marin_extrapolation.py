from dataclasses import replace
import json

import joblib
import numpy as np
import pytest

from scripts.marin_extrapolation import Extrapolator, METHODS, inputs, run_panel, score
from tdmodel.forecasting_data import ForecastCase


def case(index, size, *, partition="train", truth=True):
    horizon = 1000. + 100 * (index % 3)
    last = 4. - .1 * np.log(size / 1e8)
    queries = tuple(horizon * f for f in (.1, .25, .5, .75, 1.))
    values = tuple(last - .2 - .3 * f for f in (.1, .25, .5, .75, 1.)) if truth else ()
    features = {"model.parameter_count": size, "recipe.training_tokens_billions": 10. + index % 3,
                "recipe.learning_rate": .001 * (1 + index % 2), "recipe.weight_decay": .1,
                "recipe.batch_size": 128, "recipe.optimizer": "adamw", "recipe.lr_schedule": "cosine", "recipe.warmup": 10.}
    return ForecastCase(str(index), f"group-{index}", "ncpl-marin", partition, horizon, int(.05 * horizon),
                        ((0., 6.), (.05 * horizon, last)), queries, values, tuple(sorted(features.items())), "prefix-hash")


def training():
    return [case(i, size) for i, size in enumerate([1e8, 2e8, 4e8] * 4)]


@pytest.mark.parametrize("method", METHODS)
def test_fits_training_only_and_predictions_ignore_future_and_other_targets(method, tmp_path):
    train = training()
    with pytest.raises(ValueError, match="training"):
        Extrapolator(method).fit([replace(train[0], partition="test")])
    model = Extrapolator(method).fit(train)
    target = case(99, 1.2e9, partition="test", truth=False)
    p = model.predict([target])[target.run_id]
    changed = replace(target, truth=(999.,) * 5)
    q = model.predict([case(98, 8e8, partition="test"), changed])[target.run_id]
    np.testing.assert_array_equal(p, q)
    assert len(p) == 5 and np.isfinite(p).all()
    assert set(model.parameters()["training_run_ids"]) == {r.run_id for r in train}
    json.dumps(model.parameters(), allow_nan=False)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(p, joblib.load(path).predict([target])[target.run_id])


def test_cutoff_and_future_query_contract_is_enforced():
    c = case(0, 1e8)
    with pytest.raises(ValueError, match="cutoff"):
        inputs(replace(c, prefix=c.prefix + ((51., 3.),)), c.horizon)
    with pytest.raises(ValueError, match="Invalid"):
        inputs(c, c.cutoff)


def test_normalized_drop_uses_only_available_smaller_training_size():
    c = case(0, 1e8)
    donor = replace(c, truth=tuple(c.prefix[-1][1] * (1 - f) for f in (.1, .2, .3, .4, .5)))
    model = Extrapolator("smaller_normalized_drop").fit([donor])
    target = replace(case(1, 2e8, partition="test", truth=False), horizon=c.horizon,
                     cutoff=c.cutoff, query_steps=c.query_steps, prefix=((0., 5.), (50., 3.)))
    np.testing.assert_allclose(model.predict([target])[target.run_id], 3. * (1 - np.array([.1, .2, .3, .4, .5])))
    with pytest.raises(ValueError, match="No training size"):
        model.predict([case(4, 5e7, partition="test", truth=False)])


def test_literal_perplexity_threshold_and_group_weighting():
    c = case(0, 1e8)
    prediction = np.asarray(c.truth) + np.log(1.04)
    measured = score([c], {c.run_id: prediction.tolist()})
    assert measured["relative_perplexity_hits"]["0.01"]["endpoint_count"] == 0
    assert measured["relative_perplexity_hits"]["0.05"]["all_five_count"] == 1
    with pytest.raises(ValueError, match="inventory"):
        score([c], {})


def test_run_panel_saves_all_models_without_using_test_for_selection(tmp_path):
    cases = {"train": training(), "development": [case(50, 3e8, partition="development")],
             "test": [case(51, 1.2e9, partition="test")]}
    control = {p: {"archived_control": {cases[p][0].run_id: list(cases[p][0].truth)}} for p in ("development", "test")}
    first = run_panel(cases, control, {}, tmp_path / "a")
    cases["test"] = [replace(cases["test"][0], truth=(100.,) * 5)]
    second = run_panel(cases, control, {}, tmp_path / "b")
    assert first["selected_by_development"] == second["selected_by_development"]
    assert len(list((tmp_path / "a").glob("*.joblib"))) == 4
    saved = [json.loads(line) for line in (tmp_path / "a" / "predictions.jsonl").read_text().splitlines()]
    assert len(saved) == 2 * 5
