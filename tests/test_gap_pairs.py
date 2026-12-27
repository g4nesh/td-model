import copy
from itertools import product
import json
import math

import numpy as np
import pytest

from tdmodel.gap_pairs import analyze, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED


def fixture():
    panels, rows, truth, dense = {}, {}, {}, {}
    rankings = {m: {} for m in ("primary", "llm", "clone")}
    for cell, (arch, dataset, width, steps) in enumerate(product(("mixer", "ssm"), ("war", "lesmis"), (128, 192), (4800, 9600))):
        for rep in range(2):
            panel = f"p{cell:02d}r{rep}"
            ids = [panel+letter for letter in "abcd"]
            panels[panel] = ids
            for j, (rid, (lr, schedule)) in enumerate(zip(ids, product((.001, .002), ("flat", "cosine")))):
                rows[rid] = dict(run_id=rid, architecture=arch, dataset=dataset, width=width, steps=steps,
                                 lr=lr, schedule=schedule, seed=1000+2*cell+rep)
                truth[rid] = 1.+j*.1
                dense[rid] = 1.+(3-j)*.2
            rankings["primary"][panel] = ids
            rankings["clone"][panel] = ids
            rankings["llm"][panel] = [ids[1], ids[2], ids[3], ids[0]]
    return panels, rows, rankings, truth, dense


def test_known_pair_sign_wins_ppl_dense_and_formal_rule():
    args = fixture(); before = copy.deepcopy(args)
    result = analyze(*args)
    assert args == before
    m = result["methods"]["primary"]
    assert m["paired"]["mean_delta_nats"] == pytest.approx(-.1)
    assert m["paired"]["wins"] == 32 and m["paired"]["cell_outcomes"]["wins"] == 16
    assert m["paired"]["changed_deployment"] == 32 and m["paired"]["mean_overlap_fraction"] == 0
    assert m["quality"]["method_retained_winner"] == 1
    assert m["quality"]["llm_ppl_penalty"] == pytest.approx(math.expm1(.1))
    assert m["dense"]["mean_delta_nats"] == pytest.approx(.2)  # No selection on dense truth.
    assert result["primary"]["formal_pilot_win"]["clear_pilot_win"]
    assert m["behavior"]["schedule_mismatch"] == 32 and m["behavior"]["lr_mismatch"] == 0
    assert "per_panel" not in m and len(result["primary"]["per_panel"]) == 32
    assert result["methods"]["llm"]["paired"]["ties"] == 32
    json.dumps(result, allow_nan=False)


def test_k2_finalist_semantics_overlap_and_secondary_status():
    args = fixture()
    for panel, ids in args[0].items():
        args[2]["primary"][panel] = [ids[3], ids[0], ids[2], ids[1]]
        args[2]["llm"][panel] = [ids[1], ids[0], ids[2], ids[3]]
    result = analyze(*args, k=2)
    m = result["methods"]["primary"]
    assert m["paired"]["ties"] == 32 and m["paired"]["same_deployment"] == 32
    assert m["paired"]["same_first_choice"] == 0 and m["paired"]["mean_overlap_fraction"] == .5
    assert m["paired"]["identical_finalist_set"] == 0
    assert not result["primary"]["formal_pilot_win"]["applicable"]
    assert not result["primary"]["formal_pilot_win"]["clear_pilot_win"]


def test_exact_tied_oracles_and_dense_tie_break_use_original_ranking():
    args = list(fixture())
    args[3] = {rid: 1. for rid in args[3]}
    result = analyze(*args, k=2)
    m = result["methods"]["primary"]
    assert m["paired"]["ties"] == 32 and m["paired"]["same_deployment"] == 0
    assert m["quality"]["method_retained_winner"] == m["quality"]["llm_retained_winner"] == 1
    assert m["dense"]["deployment_tie_panels"]["method"] == 32
    assert m["dense"]["mean_delta_nats"] == pytest.approx(.2)
    assert not result["primary"]["formal_pilot_win"]["passes_numerical_rule"]


def test_bootstrap_averages_seed_pairs_before_resampling_and_is_order_invariant():
    args = fixture()
    # Opposite replicate differences average to exactly zero in every cell.
    for panel, ids in args[0].items():
        args[3][ids[0]], args[3][ids[1]] = ((0., 2.) if panel.endswith("0") else (2., 0.))
    result = analyze(*args)
    m = result["methods"]["primary"]
    assert m["paired"]["wins"] == m["paired"]["losses"] == 16
    assert m["bootstrap"]["percentile_95"] == [0., 0.]
    assert m["leave_one_cell_out"]["min"] == m["leave_one_cell_out"]["max"] == 0
    assert m["subgroups"]["rep"]["0"]["mean_delta_nats"] == -2
    assert m["subgroups"]["rep"]["1"]["mean_delta_nats"] == 2
    reversed_args = tuple(dict(reversed(list(value.items()))) for value in args)
    assert analyze(*reversed_args) == result


def test_bootstrap_matches_independent_numeric_calculation():
    args = fixture()
    for panel, ids in args[0].items():
        cell = int(panel[1:3]); args[3][ids[0]] = 1.+cell/100; args[3][ids[1]] = 1.1
    result = analyze(*args)
    cells = sorted(result["primary"]["per_cell"])
    delta = np.array([result["primary"]["per_cell"][c]["mean_delta_nats"] for c in cells])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0,16,(BOOTSTRAP_DRAWS,16))
    expected = np.quantile(delta[draws].mean(axis=1), [.025,.975])
    np.testing.assert_allclose(result["methods"]["primary"]["bootstrap"]["percentile_95"], expected)
    assert list(result["primary"]["leave_one_cell_out"].values()) == pytest.approx([(sum(delta)-v)/15 for v in delta])


def test_both_books_rule_can_fail_despite_negative_ci():
    args = fixture()
    for panel, ids in args[0].items():
        args[3][ids[0]] = 0. if args[1][ids[0]]["dataset"] == "war" else 1.101
    rule = analyze(*args)["primary"]["formal_pilot_win"]
    assert rule["conditions"]["lower_mean_loss"] and rule["conditions"]["interval_entirely_below_zero"]
    assert not rule["conditions"]["favorable_on_both_books"] and not rule["clear_pilot_win"]


@pytest.mark.parametrize("change", ["missing", "bad_order", "mixed_seed", "duplicate_seed", "missing_cell", "nan", "negative", "menu", "k_bool"])
def test_invalid_design_or_results_fail(change):
    args = list(fixture()); panel = next(iter(args[0])); ids = args[0][panel]; k = 1
    if change == "missing": args[4].pop(ids[0])
    if change == "bad_order": args[2]["primary"][panel] = [ids[0]]*4
    if change == "mixed_seed": args[1][ids[0]]["seed"] += 1
    if change == "duplicate_seed":
        for rid in args[0]["p00r1"]: args[1][rid]["seed"] = 1000
    if change == "missing_cell":
        for p in ("p00r0", "p00r1"):
            for rid in args[0].pop(p):
                for i in (1,3,4): args[i].pop(rid)
            for method in args[2]: args[2][method].pop(p)
    if change == "nan": args[3][ids[0]] = float("nan")
    if change == "negative": args[4][ids[0]] = -1.
    if change == "menu": args[1][ids[0]]["lr"] = .008
    if change == "k_bool": k = True
    with pytest.raises(ValueError): analyze(*args, k=k)


def test_ppl_overflow_explicit_and_hundred_method_report_compact():
    args = fixture()
    for panel, ids in args[0].items(): args[3][ids[1]] = 1001.
    for i in range(97): args[2][f"diagnostic_{i:02d}"] = copy.deepcopy(args[2]["primary"])
    result = analyze(*args)
    assert result["methods"]["primary"]["quality"]["llm_ppl_penalty"] is None
    assert result["methods"]["primary"]["ppl_overflow_panels"]["llm"] == 32
    assert len(json.dumps(result,allow_nan=False).encode()) < 1_000_000


def test_optional_gap_masked_mechanism_comparison_is_separate():
    args = fixture()
    args[2]["fusion50_gap_masked"] = copy.deepcopy(args[2]["llm"])
    result = analyze(*args)
    secondary = result["secondary_mechanism"]
    assert secondary["reference"] == "fusion50_gap_masked"
    assert secondary["formal_primary_rule_applies"] is False
    assert secondary["comparison"] == result["methods"]["primary"]
    assert "formal_pilot_win" not in secondary and "per_panel" not in secondary
    assert secondary["leave_one_cell_out"] == result["primary"]["leave_one_cell_out"]
