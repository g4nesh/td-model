"""Fixed-prefix forecasting tests: label isolation, weighting and serialization."""
from dataclasses import replace
import math
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from tdmodel.forecasting_data import ForecastCase
from tdmodel.forecasting_models import BASELINE_NAMES, ForecastBaseline, curve_forecast


def case(index=0, *, partition="train", prefix=True, queries=(20.0, 40.0, 80.0)):
    def loss(step):
        return 1.0 + index*.1 + 3.0 / math.sqrt(1+step)
    visible = tuple((step, loss(step)) for step in (0.0, 2.0, 5.0, 10.0)) if prefix else ()
    return ForecastCase(run_id=f"run-{index}", group_id=f"group-{index}", cohort="test-loss",
                        partition=partition, horizon=80.0, cutoff=10.0 if prefix else 0.0,
                        prefix=visible, query_steps=queries, truth=tuple(loss(q) for q in queries),
                        config_features=(("model.parameter_count", float(100+10*index)), ("recipe.optimizer", "adamw")),
                        prefix_sha256="a"*64)


@pytest.mark.parametrize("name", [name for name in BASELINE_NAMES if name != "mlp_prefix"])
def test_every_baseline_predicts_finite_values_and_ignores_future_truth(name):
    model = ForecastBaseline(name, seed=17).fit([case(i) for i in range(12)])
    query = case(20, partition="test")
    prediction = model.predict([query])
    assert prediction.shape == (3,)
    assert np.isfinite(prediction).all()
    # Even an invalid/missing held-out label cannot enter model inputs.
    poisoned = replace(query, truth=(float("nan"),))
    # Parallel tree reductions can differ at machine precision between calls.
    np.testing.assert_allclose(prediction, model.predict([poisoned]), rtol=1e-13, atol=1e-13)


def test_training_mean_has_equal_run_weight_despite_query_count():
    first = replace(case(0, queries=(80.0,)), truth=(0.0,))
    second = replace(case(1), truth=(10.0, 10.0, 10.0))
    model = ForecastBaseline("train_mean").fit([first, second])
    assert model.target_mean_ == pytest.approx(5.0)
    np.testing.assert_allclose(model.predict([case(2, partition="test")]), [5, 5, 5])


def test_power_curve_extrapolates_known_law_from_prefix_only():
    query = case(3, partition="test")
    actual = np.asarray(query.truth)
    prediction = curve_forecast(query, 99.0)
    np.testing.assert_allclose(prediction, actual, atol=1e-8)
    assert np.mean(np.abs(prediction-actual)) < np.mean(np.abs(query.prefix[-1][1]-actual))


def test_later_queries_do_not_change_earlier_forecasts():
    training = [case(i) for i in range(8)]
    query = case(10, partition="test")
    short = replace(query, query_steps=(20.0,), truth=())
    for name in ("power_curve", "log_curve", "extratrees_prefix", "residual_extratrees"):
        model = ForecastBaseline(name).fit(training)
        np.testing.assert_allclose(model.predict([short]), model.predict([query])[:1])


def test_zero_prefix_curve_forecasts_use_training_mean():
    for name in ("last_value", "log_curve", "power_curve"):
        model = ForecastBaseline(name).fit([case(i) for i in range(3)])
        query = case(10, partition="test", prefix=False)
        np.testing.assert_array_equal(model.predict([query]), np.full(3, model.target_mean_))


def test_fitting_refuses_nontraining_labels_and_mixed_targets():
    model = ForecastBaseline("train_mean")
    with pytest.raises(ValueError, match="training cases"):
        model.fit([case(partition="test")])
    with pytest.raises(ValueError, match="cohort"):
        model.fit([case(), replace(case(1), cohort="other-metric")])
    with pytest.raises(ValueError, match="finite"):
        model.fit([replace(case(), truth=(float("inf"), 2, 3))])
    with pytest.raises(ValueError, match="match"):
        model.fit([replace(case(), truth=(1.0,))])
    with pytest.raises(NotFittedError):
        model.predict([case()])


def test_refuses_postcutoff_observations_and_past_queries():
    model = ForecastBaseline("last_value").fit([case()])
    with pytest.raises(ValueError, match="post-cutoff"):
        model.predict([replace(case(), prefix=case().prefix + ((11.0, 1.0),))])
    with pytest.raises(ValueError, match="strictly beyond"):
        model.predict([replace(case(), query_steps=(5.0, 80.0))])


def test_preprocessing_does_not_fit_on_prediction_examples():
    model = ForecastBaseline("extratrees_prefix").fit([case(i) for i in range(8)])
    old_mean = model.scaler_.mean_.copy()
    old_names = model.vectorizer_.get_feature_names_out().copy()
    query = replace(case(100, partition="test"), config_features=(("unseen_key", 1e12), ("recipe.optimizer", "new-optimizer")))
    model.predict([query])
    np.testing.assert_array_equal(model.scaler_.mean_, old_mean)
    np.testing.assert_array_equal(model.vectorizer_.get_feature_names_out(), old_names)


@pytest.mark.parametrize("name", ["extratrees_config", "mlp_config", "progress_config"])
def test_config_model_does_not_use_prefix_values(name):
    model = ForecastBaseline(name).fit([case(i) for i in range(8)])
    query = case(10, partition="test")
    changed = replace(query, prefix=tuple((step, value+100) for step, value in query.prefix))
    np.testing.assert_allclose(model.predict([query]), model.predict([changed]), rtol=1e-13, atol=1e-13)
    assert not any(name.startswith("prefix.") or name.startswith("curve.") for name in model.vectorizer_.get_feature_names_out())


def test_direct_and_residual_models_use_identical_inputs():
    training = [case(i) for i in range(8)]
    direct = ForecastBaseline("extratrees_prefix").fit(training)
    residual = ForecastBaseline("residual_extratrees").fit(training)
    assert direct._rows(training) == residual._rows(training)


@pytest.mark.parametrize("track", ["config", "prefix"])
def test_relative_query_is_only_new_feature_and_does_not_need_later_queries(track):
    train = [case(i) for i in range(10)]
    raw = ForecastBaseline("extratrees_" + track).fit(train)
    relative = ForecastBaseline("progress_" + track).fit(train)
    short = replace(case(50, partition="test"), query_steps=(20.,), truth=())
    row, = relative._rows([short])
    assert row.pop("query_fraction") == .25
    assert [row] == raw._rows([short])
    np.testing.assert_allclose(relative.predict([short]), relative.predict([case(50, partition="test")])[:1])


def test_models_roundtrip_without_retaining_target_cases():
    training = [case(i) for i in range(8)]
    model = ForecastBaseline("residual_extratrees").fit(training)
    query = case(10, partition="test")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.joblib"
        joblib.dump(model, path)
        restored = joblib.load(path)
    np.testing.assert_allclose(model.predict([query]), restored.predict([query]), rtol=1e-13, atol=1e-13)
    assert not hasattr(model, "cases_")


def test_mlp_is_bounded_and_has_no_random_validation_split():
    model = ForecastBaseline("mlp_prefix").fit([case(i) for i in range(12)])
    assert model.estimator_.max_iter == 200
    assert model.estimator_.early_stopping is False
    assert np.isfinite(model.predict([case(20, partition="test")])).all()


def test_config_mlp_matches_prefix_architecture_and_target_scaling():
    training = [case(i) for i in range(12)]
    config = ForecastBaseline("mlp_config", seed=29).fit(training)
    prefix = ForecastBaseline("mlp_prefix", seed=29).fit(training)
    assert config.estimator_.get_params() == prefix.estimator_.get_params()
    assert config.target_mean_ == prefix.target_mean_
    assert config.target_scale_ == prefix.target_scale_
    assert config.sample_weight_policy_ == prefix.sample_weight_policy_
    assert all(not key.startswith(("prefix.", "curve.")) and key != "prefix_available"
               for key in config.vectorizer_.get_feature_names_out())
