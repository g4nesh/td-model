import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location("audit_marin_poc", Path(__file__).resolve().parents[1]/"scripts/audit_marin_poc.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_cluster_weighting_does_not_count_duplicate_runs_as_independent():
    assert audit.cluster_mean([1., 1., 0.], ["a", "a", "b"]) == .5


def test_perplexity_error_is_literal_relative_error_and_joint_hits_need_every_query():
    cases = [SimpleNamespace(run_id="a", group_id="g", horizon=100., query_steps=(50., 100.), truth=(2., 2.))]
    result = audit.accuracy(cases, {"a": [2.2, 2.+math.log(1.015)]})
    ppl = result["hit_rates"]["relative_perplexity"]
    assert ppl[0]["endpoint"]["hits"] == 0
    assert ppl[1]["endpoint"]["hits"] == 1
    assert ppl[1]["all_logged_future_queries"]["hits"] == 0
    assert result["hit_rates"]["nats_per_token"][1]["endpoint"]["hits"] == 0


def test_uniform_prediction_ties_do_not_get_oracle_tiebreaking():
    result = audit.choice_metrics([1., 1.], [1., 3.])
    assert result["selection_regret_nats"] == 1.
    assert result["oracle_selection_probability"] == .5
    assert result["pairwise_order_accuracy"] == .5
    assert result == audit.choice_metrics([1., 1.], [3., 1.])


def test_true_ties_are_excluded_from_pairwise_order_and_alignment_is_required():
    result = audit.choice_metrics([1., 2.], [3., 3.])
    assert result["selection_regret_nats"] == 0.
    assert result["oracle_selection_probability"] == 1.
    assert result["pairwise_order_accuracy"] is None
    with pytest.raises(ValueError):
        audit.choice_metrics([1.], [1., 2.])


def test_menus_pool_exact_recipes_and_do_not_mix_observed_horizons():
    records, cases, predictions = [], {}, {name: {} for name in audit.MODELS}
    for run, recipe, horizon, outcome in (("a", 1., 100., 1.), ("b", 1., 100., 3.),
                                           ("c", 2., 100., 4.), ("d", 2., 90., 100.)):
        records.append({"run_id": run, "source": {"name": "test"}, "dataset": {}, "metric": {},
                        "model": {"parameter_count": 10},
                        "recipe": {"training_tokens_billions": 1., "batch_size": 8, "learning_rate": recipe}})
        cases[run] = SimpleNamespace(horizon=horizon, query_steps=(horizon,), truth=(outcome,), group_id=run)
        for values in predictions.values():
            values[run] = [3.]
    result = audit.ranking(records, cases, predictions)
    assert result["menus"] == 1
    assert result["raw_runs_in_menus"] == 3
    assert result["distinct_recipe_choices_within_menus"] == 2
    assert result["aggregate"]["extratrees_prefix"]["mean_menu_regret_nats"] == 1.
