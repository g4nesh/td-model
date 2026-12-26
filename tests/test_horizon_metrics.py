import itertools
import json
import math

import numpy as np
import pytest

from tdmodel.horizon_metrics import BASELINES, evaluate, main, score


def fixture(tmp_path):
    (tmp_path/"outcomes").mkdir()
    (tmp_path/"forecasts").mkdir()
    plan, predictions = [], []
    methods = [*BASELINES, "learned"]
    for recipe, cohort, seed in itertools.product(range(10), ("short", "long"), (3, 11)):
        rid = f"r{recipe}-{cohort}-{seed}"
        row = dict(run_id=rid, recipe=f"r{recipe}", lr=.001*(recipe+1), wd=.1,
                   steps=200 if cohort == "short" else 400, schedule="cosine", seed=seed, cohort=cohort)
        y = [2-.01*i+(.1 if seed == 11 else 0) for i in range(19)]
        plan.append(row)
        (tmp_path/"outcomes"/(rid+".json")).write_text(json.dumps(dict(row,status="completed",future=y,extra="permitted")))
        for method in methods:
            p = y if method == "learned" else [v-(.1 if seed == 11 else 0) for v in y]
            predictions.append(dict(run_id=rid, method=method, prediction=p))
    (tmp_path/"plan.json").write_text(json.dumps(plan))
    (tmp_path/"forecasts/manifest.json").write_text(json.dumps(dict(methods=methods, extra="permitted")))
    (tmp_path/"forecasts/predictions.jsonl").write_text("\n".join(json.dumps(r) for r in predictions))
    return plan, predictions


def test_known_complete_grid_errors_recipe_blocks_and_gaps(tmp_path):
    fixture(tmp_path)
    result = evaluate(tmp_path)
    assert result["population"]["runs"] == 40
    assert result["population"]["seed_pairs"] == 20
    assert result["methods"]["lookup"]["overall"]["endpoint_mae"] == pytest.approx(.05)
    assert result["methods"]["learned"]["overall"]["trajectory_mae"] == 0
    assert result["methods"]["learned"]["by_cohort"]["short"]["runs"] == 20
    gaps = result["methods"]["learned"]["seed_gaps"]["overall"]
    assert gaps["endpoint_mae"] == 0
    assert gaps["zero_endpoint_mae"] == pytest.approx(.1)
    assert gaps["endpoint_sign"]["accuracy_nonzero_truth"] == 1
    comp = result["comparisons"]["learned_vs_lookup"]["overall"]["endpoint"]
    assert comp["recipe_wins"] == 10
    assert comp["descriptive_95_interval"] == pytest.approx([.05,.05])
    assert len(comp["per_recipe_improvement"]) == 10
    assert result["provenance"]["crossfit_verified"] is False


def test_horizon_windows_bias_and_exact_perplexity_tolerances():
    scored = score(np.arange(19,dtype=float)[None,:], np.zeros((1,19)))
    assert scored["trajectory_mae"] == 9
    assert scored["first_point_mae"] == 0
    assert scored["from_25pct_mae"] == 10.5
    assert scored["last_half_mae"] == 13
    assert scored["endpoint_mae"] == 18
    assert scored["signed_bias"] == 9
    p = np.full((3,19), -.00999)
    p[0] = .00999
    p[2,0] = .1
    hits = score(p, np.zeros_like(p))["relative_perplexity_hits"]["0.01"]
    assert hits["endpoint_count"] == 2 and hits["all_count"] == 1
    assert math.expm1(.00999) > .01 > abs(math.expm1(-.00999))


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unknown", "short", "nonfinite", "bool"])
def test_bad_prediction_rejected_without_case_dropping(tmp_path, kind):
    _, predictions = fixture(tmp_path)
    if kind == "missing": predictions.pop()
    elif kind == "duplicate": predictions.append(predictions[0])
    elif kind == "unknown": predictions[0]["method"] = "unlisted"
    elif kind == "short": predictions[0]["prediction"].pop()
    elif kind == "bool": predictions[0]["prediction"][0] = True
    else: predictions[0]["prediction"][0] = float("nan")
    (tmp_path/"forecasts/predictions.jsonl").write_text("\n".join(json.dumps(r) for r in predictions))
    with pytest.raises(ValueError): evaluate(tmp_path)


@pytest.mark.parametrize("kind", ["missing_cell", "seed_duplicate", "recipe_alias", "cohort_settings", "path_escape"])
def test_invalid_crossed_plan_rejected(tmp_path, kind):
    plan, _ = fixture(tmp_path)
    if kind == "missing_cell": plan.pop()
    elif kind == "seed_duplicate": plan[1]["seed"] = plan[0]["seed"]
    elif kind == "recipe_alias": plan[0]["recipe"] = "alias"
    elif kind == "cohort_settings": plan[0]["steps"] = 900
    else: plan[0]["run_id"] = "../escape"
    (tmp_path/"plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError): evaluate(tmp_path)


def test_incomplete_outcome_and_manifest_baseline_rejected(tmp_path):
    plan, _ = fixture(tmp_path)
    p = tmp_path/"outcomes"/(plan[0]["run_id"]+".json")
    row = json.loads(p.read_text())
    row["status"] = "failed"
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Noncompleted"): evaluate(tmp_path)
    row["status"] = "completed"
    p.write_text(json.dumps(row))
    (tmp_path/"forecasts/manifest.json").write_text(json.dumps(dict(methods=["lookup", "learned"])))
    with pytest.raises(ValueError, match="baselines"): evaluate(tmp_path)


def test_output_immutable_and_duplicate_json_rejected(tmp_path):
    fixture(tmp_path)
    assert main([str(tmp_path)]) == 0
    original = (tmp_path/"metrics.json").read_bytes()
    with pytest.raises(SystemExit) as error: main([str(tmp_path)])
    assert error.value.code == 1 and (tmp_path/"metrics.json").read_bytes() == original
    (tmp_path/"forecasts/manifest.json").write_text('{"methods":[],"methods":[]}')
    with pytest.raises(ValueError, match="Duplicate JSON"): evaluate(tmp_path)
