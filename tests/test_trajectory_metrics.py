import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tdmodel.trajectory_metrics import METHODS, _accuracy, _plan, evaluate, main


def fixture(tmp_path):
    plan, predictions = [], []
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for recipe, steps, schedule, seed in itertools.product(range(2), (200, 400), ("cosine", "flat"), (7, 31)):
        rid = f"r{recipe}-{steps}-{schedule}-{seed}"
        row = dict(run_id=rid, recipe=f"r{recipe}", lr=.001 * (recipe + 1), wd=.1,
                   steps=steps, schedule=schedule, seed=seed)
        truth = [2 - .02*i + (0 if seed == 7 else .1) for i in range(19)]
        plan.append(row)
        (inputs / f"{rid}.json").write_text(json.dumps(dict(row, prefix=[3., 2.9, 2.8, 2.7], future=truth, state={"norm": 4.})))
        for method in METHODS:
            # progress is exact; all other methods predict the lower-seed trajectory.
            pred = truth if method == "progress" else [v - (0 if seed == 7 else .1) for v in truth]
            predictions.append(dict(run_id=rid, method=method, prediction=pred))
    plan_path, pred_path = tmp_path / "plan.json", tmp_path / "predictions.jsonl"
    plan_path.write_text(json.dumps(plan))
    pred_path.write_text("\n".join(json.dumps(row) for row in predictions))
    return plan_path, inputs, pred_path, plan, predictions


def test_known_errors_pairs_and_recipe_bootstrap(tmp_path):
    pp, inp, pred, _, _ = fixture(tmp_path)
    result = evaluate(pp, inp, pred)
    assert result["cohort"]["runs"] == 16
    assert result["cohort"]["seed_pairs"] == 8
    assert result["methods"]["progress"]["trajectory_mae"] == 0
    assert result["methods"]["time"]["endpoint_mae"] == pytest.approx(.05)
    pair = result["methods"]["progress"]["paired_seed_delta"]
    assert pair["endpoint_mae"] == 0
    assert pair["zero_predictor_endpoint_mae"] == pytest.approx(.1)
    assert pair["endpoint_sign"]["accuracy_nonzero_truth"] == 1
    assert result["methods"]["time"]["paired_seed_delta"]["endpoint_mae"] == pytest.approx(.1)
    comparison = result["comparisons"]["progress_vs_time"]["endpoint"]
    assert comparison["mean_improvement"] == pytest.approx(.05)
    assert comparison["recipe_wins"] == 2
    assert comparison["descriptive_95_percentile_interval"] == pytest.approx([.05, .05])
    assert result["methods"]["progress"]["by_budget"]["200"]["runs"] == 8
    assert result["methods"]["progress"]["by_budget_schedule"]["400/flat"]["runs"] == 4
    assert result["provenance"]["crossfit_verified"] is False


def test_literal_perplexity_asymmetry_and_all_query_requirement():
    y = np.zeros((3, 19))
    p = np.full((3, 19), -.00999)
    p[0] = .00999  # >1% perplexity, though absolute log loss < .01.
    p[2, 0] = .1
    hit = _accuracy(p, y)["relative_perplexity_hits"]["0.01"]
    assert hit["endpoint_count"] == 2
    assert hit["all_queries_count"] == 1
    assert math.expm1(.00999) > .01
    assert abs(math.expm1(-.00999)) < .01


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown_method", "unknown_run", "short", "nan", "bool"])
def test_reject_bad_prediction_coverage_or_values(tmp_path, mutation):
    pp, inp, pred, _, rows = fixture(tmp_path)
    if mutation == "missing": rows.pop()
    elif mutation == "duplicate": rows.append(rows[0])
    elif mutation == "unknown_method": rows[0]["method"] = "new"
    elif mutation == "unknown_run": rows[0]["run_id"] = "missing"
    elif mutation == "short": rows[0]["prediction"].pop()
    elif mutation == "nan": rows[0]["prediction"][0] = float("nan")
    elif mutation == "bool": rows[0]["prediction"][0] = True
    pred.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError): evaluate(pp, inp, pred)


@pytest.mark.parametrize("mutation", ["incomplete_grid", "duplicate_cell", "wrong_recipe", "unsafe_id", "bool_steps"])
def test_reject_invalid_plan(tmp_path, mutation):
    pp, inp, pred, rows, _ = fixture(tmp_path)
    if mutation == "incomplete_grid": rows.pop()
    elif mutation == "duplicate_cell": rows.append(dict(rows[0], run_id="another"))
    elif mutation == "wrong_recipe": rows[0]["lr"] = .9
    elif mutation == "unsafe_id": rows[0]["run_id"] = "../escape"
    else: rows[0]["steps"] = True
    pp.write_text(json.dumps(rows))
    with pytest.raises(ValueError): evaluate(pp, inp, pred)


@pytest.mark.parametrize("mutation", ["wrong_seed", "bad_prefix", "bad_state", "extra_key", "negative_truth"])
def test_reject_invalid_input(tmp_path, mutation):
    pp, inp, pred, plan, _ = fixture(tmp_path)
    path = inp / (plan[0]["run_id"] + ".json")
    row = json.loads(path.read_text())
    if mutation == "wrong_seed": row["seed"] = 123
    elif mutation == "bad_prefix": row["prefix"] = [1.]
    elif mutation == "bad_state": row["state"]["norm"] = float("inf")
    elif mutation == "extra_key": row["later_loss"] = 2.
    else: row["future"][0] = -1.
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError): evaluate(pp, inp, pred)


def test_duplicate_json_keys_and_output_is_immutable(tmp_path):
    pp, inp, pred, _, _ = fixture(tmp_path)
    output = tmp_path / "metrics.json"
    args = ["--plan", str(pp), "--input", str(inp), "--predictions", str(pred), "--output", str(output)]
    assert main(args) == 0
    original = output.read_bytes()
    with pytest.raises(SystemExit) as error: main(args)
    assert error.value.code == 1
    assert output.read_bytes() == original
    pp.write_text('[{"run_id":"a","run_id":"b"}]')
    with pytest.raises(ValueError, match="Duplicate JSON key"): evaluate(pp, inp, pred)


def test_prediction_order_does_not_change_scores(tmp_path):
    pp, inp, pred, _, rows = fixture(tmp_path)
    first = evaluate(pp, inp, pred)
    pred.write_text("\n".join(json.dumps(r) for r in reversed(rows)))
    second = evaluate(pp, inp, pred)
    assert first["methods"] == second["methods"]
    assert first["comparisons"] == second["comparisons"]


def test_actual_generated_plan_allows_budget_specific_seed_pairs(tmp_path):
    from scripts.trajectory_plan import panel

    rows = panel()
    actual = Path(__file__).resolve().parents[1] / "runs/trajectory-gpu-2026-12-26/plan.json"
    if actual.exists():
        assert rows == json.loads(actual.read_text())
    path = tmp_path / "actual-plan.json"
    path.write_text(json.dumps(rows))
    validated = _plan(path)
    assert len(validated) == 192
    seeds = {steps: {r["seed"] for r in validated if r["recipe"] == "r00" and r["steps"] == steps}
             for steps in (200, 400)}
    assert len(seeds[200]) == len(seeds[400]) == 2
    assert seeds[200].isdisjoint(seeds[400])
    rows[0]["seed"] += 10000
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="recipe/budget requires exactly two seeds"):
        _plan(path)
