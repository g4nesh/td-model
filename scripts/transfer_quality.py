"""Independent descriptive diagnostics for fixed-prefix transfer forecasts.

``assess(issued, truth, llm)`` performs no fitting, selection or file access.
Historical radii are centered on the issued ``blend_half`` endpoint forecast.
"""
from __future__ import annotations

import itertools
import math


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping(value, name, empty=False):
    _check(isinstance(value, dict) and (value or empty) and all(isinstance(k, str) and k.strip() for k in value),
           f"Invalid {name} mapping")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, n, name):
    _check(isinstance(value, (list, tuple)) and len(value) == n and all(_number(v) for v in value),
           f"{name} needs {n} finite values")


def _mean(values):
    return math.fsum(v/len(values) for v in values) if values and all(v is not None for v in values) else None


def _relative(error):
    try:
        value = abs(math.expm1(error))
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _sign(value):
    return (value > 0)-(value < 0)


def _rank(ids, actual, predicted):
    ties, forecast_ties, correct, credit = 0, 0, 0, 0.
    for a, b in itertools.combinations(ids, 2):
        y, p = _sign(actual[a]-actual[b]), _sign(predicted[a]-predicted[b])
        if y == 0:
            ties += 1
        elif p == 0:
            forecast_ties += 1
            credit += .5
        elif y == p:
            correct += 1
            credit += 1
    total = len(ids)*(len(ids)-1)//2
    eligible = total-ties
    best, pred_best = min(actual[r] for r in ids), min(predicted[r] for r in ids)
    winners = [r for r in ids if predicted[r] == pred_best]
    return dict(total_pairs=total, actual_tied_pairs=ties, eligible_pairs=eligible,
                forecast_tied_eligible_pairs=forecast_ties, correct_pairs=correct, credit_sum=credit,
                accuracy=credit/eligible if eligible else None, predicted_winner_ids=winners,
                predicted_winner_tie_count=len(winners),
                expected_top1_regret_uniform_tie=_mean([actual[r]-best for r in winners]),
                true_winner_probability_uniform_tie=_mean([float(actual[r] == best) for r in winners]))


SCALAR_FIELDS = ("endpoint_mae", "endpoint_bias", "endpoint_relative_ppl_error_mean", "endpoint_ppl_5pct_fraction",
                 "trajectory_mae", "trajectory_bias", "trajectory_relative_ppl_error_mean",
                 "trajectory_all_ppl_5pct_fraction", "trajectory_point_ppl_5pct_fraction")


def _score(ids, predictions, truth, include_rank=True):
    full = len(predictions[ids[0]]) == 16
    rows = [[p-y for p, y in zip(predictions[r], truth[r][5:] if full else truth[r][-1:])] for r in ids]
    _check(all(math.isfinite(v) for row in rows for v in row), "Unrepresentable prediction error")
    endpoints = [r[-1] for r in rows]
    relative = [[_relative(v) for v in row] for row in rows]
    low, high = math.log1p(-.05), math.log1p(.05)
    hits = [[low <= v <= high for v in row] for row in rows]
    return dict(runs=len(ids), endpoint_mae=_mean([abs(v) for v in endpoints]), endpoint_bias=_mean(endpoints),
                endpoint_relative_ppl_error_mean=_mean([r[-1] for r in relative]),
                endpoint_relative_ppl_overflow_count=sum(r[-1] is None for r in relative),
                endpoint_ppl_5pct_count=sum(r[-1] for r in hits), endpoint_ppl_5pct_fraction=_mean([int(r[-1]) for r in hits]),
                trajectory_mae=_mean([abs(v) for row in rows for v in row]) if full else None,
                trajectory_bias=_mean([v for row in rows for v in row]) if full else None,
                trajectory_relative_ppl_error_mean=_mean([v for row in relative for v in row]) if full else None,
                trajectory_relative_ppl_overflow_count=sum(v is None for row in relative for v in row) if full else None,
                trajectory_all_ppl_5pct_fraction=_mean([int(all(row)) for row in hits]) if full else None,
                trajectory_point_ppl_5pct_fraction=_mean([int(v) for row in hits for v in row]) if full else None,
                per_query_mae=[_mean([abs(r[i]) for r in rows]) for i in range(16)] if full else None,
                per_query_bias=[_mean([r[i] for r in rows]) for i in range(16)] if full else None,
                endpoint_rank=_rank(ids, {r: truth[r][-1] for r in ids}, {r: predictions[r][-1] for r in ids}) if include_rank else None)


def _summary(panels, predictions, truth, support=None):
    by_panel = {}
    for panel, members in panels.items():
        ids = [r for r in members if r in predictions and (support is None or r in support)]
        by_panel[panel] = dict(run_ids=ids, covered_runs=len(ids), panel_runs=len(members),
                               metrics=_score(ids, predictions, truth) if ids else None)
    rows = [r["metrics"] for r in by_panel.values() if r["metrics"] is not None]
    all_ids = [r for panel in by_panel.values() for r in panel["run_ids"]]
    complete = all(r["covered_runs"] == r["panel_runs"] for r in by_panel.values())
    macro = {f: _mean([r[f] for r in rows]) for f in SCALAR_FIELDS}
    ranks = [r["endpoint_rank"] for r in rows]
    eligible = sum(r["eligible_pairs"] for r in ranks)
    macro["endpoint_rank"] = dict(accuracy=_mean([r["accuracy"] for r in ranks]),
        defined_panels=sum(r["accuracy"] is not None for r in ranks), total_panels=len(panels),
        pair_weighted_accuracy=sum(r["credit_sum"] for r in ranks)/eligible if eligible else None,
        eligible_pairs=eligible, actual_tied_pairs=sum(r["actual_tied_pairs"] for r in ranks),
        forecast_tied_eligible_pairs=sum(r["forecast_tied_eligible_pairs"] for r in ranks))
    for field in ("per_query_mae", "per_query_bias"):
        macro[field] = [_mean([r[field][i] for r in rows]) for i in range(16)] if rows and all(r[field] is not None for r in rows) else None
    return dict(coverage="full_panels" if complete else "candidate_subset", runs=len(all_ids), panels=len(rows),
                per_panel=by_panel, macro=macro, full_panel_macro=macro if complete else None,
                pooled_metrics=_score(all_ids, predictions, truth, include_rank=False) if all_ids else None)


def _stability(panels, forecasts):
    by_panel = {}
    for panel, members in panels.items():
        ids = [r for r in members if r in forecasts]
        differences = [abs(forecasts[r][0]-forecasts[r][1]) for r in ids]
        credit, exact, reversals, tied_one, count = 0., 0, 0, 0, 0
        for a, b in itertools.combinations(ids, 2):
            first, second = (_sign(forecasts[a][i]-forecasts[b][i]) for i in (0, 1))
            count += 1
            exact += first == second
            credit += 1. if first == second else .5 if 0 in (first, second) else 0.
            reversals += first*second == -1
            tied_one += (first == 0) != (second == 0)
        winners = [{r for r in ids if forecasts[r][i] == min(forecasts[s][i] for s in ids)} for i in (0, 1)]
        by_panel[panel] = dict(runs=len(ids), run_ids=ids, mean_absolute_order_difference=_mean(differences),
            max_absolute_order_difference=max(differences), identical_prediction_fraction=_mean([float(x == 0) for x in differences]),
            total_pairs=count, exact_pair_sign_agreement=exact/count if count else None,
            tie_adjusted_pair_agreement=credit/count if count else None, strict_reversals=reversals, one_order_tied_pairs=tied_one,
            order0_winner_ids=sorted(winners[0]), order1_winner_ids=sorted(winners[1]),
            winner_set_identical=float(winners[0] == winners[1]), winner_set_jaccard=len(winners[0]&winners[1])/len(winners[0]|winners[1]))
    fields = ("mean_absolute_order_difference", "identical_prediction_fraction", "exact_pair_sign_agreement",
              "tie_adjusted_pair_agreement", "winner_set_identical", "winner_set_jaccard")
    return dict(per_panel=by_panel, macro={f: _mean([r[f] for r in by_panel.values()]) for f in fields},
                total_pairs=sum(r["total_pairs"] for r in by_panel.values()), strict_reversals=sum(r["strict_reversals"] for r in by_panel.values()))


def _intervals(panels, predictions, radii, truth):
    records = {r: dict(center=predictions[r][-1], radius=radii[r], lower=predictions[r][-1]-radii[r],
                       upper=predictions[r][-1]+radii[r], actual=truth[r][-1],
                       covered=abs(predictions[r][-1]-truth[r][-1]) <= radii[r]) for members in panels.values() for r in members}
    def score(ids):
        return dict(runs=len(ids), covered=sum(records[r]["covered"] for r in ids),
                    coverage=_mean([float(records[r]["covered"]) for r in ids]), mean_width=_mean([2*radii[r] for r in ids]))
    by_panel = {p: score(ids) for p, ids in panels.items()}
    return dict(center_method="blend_half", nominal_coverage=None, per_run=records, per_panel=by_panel,
                macro={f: _mean([r[f] for r in by_panel.values()]) for f in ("coverage", "mean_width")},
                pooled=score(list(records)))


def _schedule(panels, visible, predictors, truth):
    by_panel = {}
    for panel, ids in panels.items():
        groups = {}
        for rid in ids:
            row = visible[rid]
            groups.setdefault((row["lr"], row["steps"]), {}).setdefault(row["schedule"], []).append(rid)
        pairs, unmatched = [], []
        for (lr, steps), schedules in sorted(groups.items()):
            if len(schedules.get("flat", [])) == len(schedules.get("cosine", [])) == 1:
                flat, cosine = schedules["flat"][0], schedules["cosine"][0]
                pairs.append(dict(lr=lr, steps=steps, flat=flat, cosine=cosine,
                                  actual_endpoint_difference=truth[cosine][-1]-truth[flat][-1]))
            else:
                unmatched.append(dict(lr=lr, steps=steps, members=schedules, reason="missing or ambiguous flat/cosine member"))
        scores = {}
        for key, predicted in predictors.items():
            eligible = [p for p in pairs if p["flat"] in predicted and p["cosine"] in predicted]
            rows = []
            for pair in eligible:
                a, b = pair["flat"], pair["cosine"]
                full = len(predicted[a]) == 16
                actual = [y-x for x, y in zip(truth[a][5:] if full else truth[a][-1:], truth[b][5:] if full else truth[b][-1:])]
                estimate = [y-x for x, y in zip(predicted[a], predicted[b])]
                errors = [p-y for p, y in zip(estimate, actual)]
                rows.append(dict(flat=a, cosine=b, actual_endpoint_difference=actual[-1], predicted_endpoint_difference=estimate[-1],
                                 endpoint_error=errors[-1], trajectory_difference_mae=_mean([abs(v) for v in errors]) if full else None,
                                 sign_credit=None if actual[-1] == 0 else .5 if estimate[-1] == 0 else float(_sign(actual[-1]) == _sign(estimate[-1]))))
            signs = [r["sign_credit"] for r in rows if r["sign_credit"] is not None]
            scores[key] = dict(pairs=len(rows), missing_pairs=len(pairs)-len(rows), per_pair=rows,
                               endpoint_difference_mae=_mean([abs(r["endpoint_error"]) for r in rows]),
                               endpoint_difference_bias=_mean([r["endpoint_error"] for r in rows]),
                               trajectory_difference_mae=_mean([r["trajectory_difference_mae"] for r in rows]),
                               sign_accuracy=_mean(signs), sign_eligible_pairs=len(signs), actual_zero_difference_pairs=len(rows)-len(signs))
        by_panel[panel] = dict(pairs=pairs, unmatched_groups=unmatched, predictors=scores)
    fields = ("endpoint_difference_mae", "endpoint_difference_bias", "trajectory_difference_mae", "sign_accuracy")
    macro = {key: {f: _mean([r["predictors"][key][f] for r in by_panel.values()]) for f in fields} for key in predictors}
    coverage = {key: dict(total_panels=len(panels), paired_panels=sum(r["predictors"][key]["pairs"] > 0 for r in by_panel.values()),
                          matched_pairs=sum(r["predictors"][key]["pairs"] for r in by_panel.values()),
                          candidate_pairs=sum(len(r["pairs"]) for r in by_panel.values())) for key in predictors}
    return dict(difference="cosine minus flat", matching="Exact LR and planned steps within panel; ambiguous duplicate schedules are excluded and listed.",
                per_panel=by_panel, macro=macro, coverage=coverage)


def assess(issued, truth, llm):
    """Assess fixed statistical trajectories and two-order LLM endpoints.

    Full LLM arms cover the entire panel union; arms containing ``short`` cover
    exactly the supplied two-per-panel screen. The LLM mean is descriptive,
    not a retrospectively selected prompt order. All macros weight panels equally.
    """
    _mapping(issued, "issued")
    _mapping(truth, "truth")
    _mapping(llm, "llm", empty=True)
    _check(all(k in issued for k in ("panels", "visible", "predictions", "radii", "screen")), "Missing issued fields")
    panels, visible, statistical, radii, screen = (issued[k] for k in ("panels", "visible", "predictions", "radii", "screen"))
    for value, name in ((panels, "panels"), (visible, "visible"), (statistical, "predictions"), (radii, "radii"), (screen, "screen")):
        _mapping(value, name)
    ids = []
    for panel, members in panels.items():
        _check(isinstance(members, (list, tuple)) and len(members) >= 2 and all(isinstance(r, str) and r.strip() for r in members)
               and len(members) == len(set(members)), "Invalid panel members")
        ids.extend(members)
    _check(len(ids) == len(set(ids)), "Panels must be disjoint")
    _check(set(truth) == set(visible) == set(radii) == set(ids), "Truth, visible and radius coverage must equal panel union")
    _check(set(screen) == set(panels), "Screen must cover every panel")
    selected = set()
    for panel, members in screen.items():
        _check(isinstance(members, (list, tuple)) and len(members) == len(set(members)) == 2 and set(members) <= set(panels[panel]), "Invalid screen members")
        selected.update(members)
    for rid in ids:
        _vector(truth[rid], 21, f"Truth {rid}")
        row = visible[rid]
        _check(isinstance(row, dict) and all(k in row for k in ("lr", "schedule", "steps", "loss")), "Missing visible metadata")
        _vector(row["loss"], 5, f"Prefix {rid}")
        _check(list(row["loss"]) == list(truth[rid][:5]), "Visible prefix does not match truth")
        _check(_number(row["lr"]) and row["lr"] > 0 and type(row["steps"]) is int and row["steps"] > 0 and row["steps"] % 20 == 0
               and isinstance(row["schedule"], str) and row["schedule"], "Invalid visible configuration")
        _check(_number(radii[rid]) and radii[rid] >= 0, "Invalid interval radius")
    _check("blend_half" in statistical, "blend_half is required to center historical intervals")
    predictors, kinds = {}, {}
    for method, forecasts in statistical.items():
        _mapping(forecasts, f"Forecasts {method}")
        _check(set(forecasts) == set(ids), "Statistical forecasts must cover all runs")
        for rid, values in forecasts.items():
            _vector(values, 16, f"Forecast {method}/{rid}")
        predictors["stat:"+method] = forecasts
        kinds["stat:"+method] = dict(kind="trajectory", source_name=method)
    orders = {}
    for arm, forecasts in llm.items():
        _mapping(forecasts, f"LLM {arm}")
        _check(set(forecasts) == (selected if "short" in arm else set(ids)), f"Wrong LLM coverage for {arm}")
        for rid, values in forecasts.items():
            _vector(values, 2, f"LLM {arm}/{rid}")
        averaged = {rid: [_mean(values)] for rid, values in forecasts.items()}
        predictors["llm:"+arm] = averaged
        kinds["llm:"+arm] = dict(kind="endpoint_order_mean", source_name=arm)
        orders[arm] = dict(order0=_summary(panels, {rid: [v[0]] for rid, v in forecasts.items()}, truth),
                           order1=_summary(panels, {rid: [v[1]] for rid, v in forecasts.items()}, truth),
                           stability=_stability(panels, forecasts))
    forecast_metrics = {key: dict(**kinds[key], observed_support=_summary(panels, pred, truth),
                                  screen_matched=_summary(panels, pred, truth, selected)) for key, pred in predictors.items()}
    comparisons = []
    for left, right in itertools.combinations(predictors, 2):
        common = set(predictors[left]) & set(predictors[right])
        a, b = _summary(panels, predictors[left], truth, common), _summary(panels, predictors[right], truth, common)
        by_panel = {}
        for panel in panels:
            am, bm = a["per_panel"][panel]["metrics"], b["per_panel"][panel]["metrics"]
            fields = ("endpoint_mae", "endpoint_relative_ppl_error_mean", "trajectory_mae")
            by_panel[panel] = dict(run_ids=a["per_panel"][panel]["run_ids"], covered_runs=a["per_panel"][panel]["covered_runs"],
                                  panel_runs=len(panels[panel]),
                                  **{f+"_gain_left": bm[f]-am[f] if am[f] is not None and bm[f] is not None else None for f in fields})
        fields = ("endpoint_mae_gain_left", "endpoint_relative_ppl_error_mean_gain_left", "trajectory_mae_gain_left")
        comparisons.append(dict(left=left, right=right, support="full_panels" if len(common) == len(ids) else "candidate_matched_subset",
                                per_panel=by_panel, macro={f: _mean([r[f] for r in by_panel.values()]) for f in fields}))
    return dict(schema_version=1, population=dict(panels=len(panels), runs=len(ids), screened_runs=len(selected),
                visible_points=5, future_points=16, cutoff_fraction=.2, query_fractions=[i/20 for i in range(5, 21)]),
                predictors=forecast_metrics, matched_comparisons=comparisons, llm_order=orders,
                intervals=_intervals(panels, statistical["blend_half"], radii, truth),
                schedule_differences=_schedule(panels, visible, predictors, truth),
                definitions=dict(bias="Prediction minus actual NLL. Relative PPL error is abs(exp(prediction-actual)-1); overflow is null and counted.",
                    trajectories="Sixteen equal-weight queries from 25% through 100%. LLM arms predict endpoints only; no trajectory is reconstructed for them.",
                    aggregation="Macros give panels equal weight. Pooled metric summaries weight runs equally. Candidate-matched comparisons use identical IDs. Screened subsets are selected support, not full-panel performance.",
                    ranking="Unordered run pairs within each panel: actual ties excluded, forecast ties receive half credit. Macro rank accuracy is null if any panel has no eligible pairs; eligible counts and pair-weighted accuracy are retained. Top1 diagnostics average uniformly across exact predicted ties.",
                    llm="The two candidate orders are averaged with equal weights; both order-specific accuracy reports and order-disagreement statistics are retained. No order is selected by outcome accuracy.",
                    stability="Pair sign agreement gets one for equal signs (including both ties), half when exactly one order ties, zero for strict reversal. Winner stability compares full exact argmin sets.",
                    intervals="Historical radii around blend_half endpoints, without clipping. Empirical coverage is descriptive; no nominal level or transfer calibration is asserted.",
                    schedule="Cosine-minus-flat differences match exact LR and planned budget within panel. This is a paired descriptive contrast, not causal identification; hidden seed/data differences cannot be checked from this interface.",
                    gains="Positive matched gain means lower error for the left predictor. No winner, significance claim or tuning choice is inferred."),
                limitations=["Small fixed panels and related candidate configurations do not establish independent samples or calibrated uncertainty.",
                    "Historical interval widths can fail after architecture, data or duration shifts; coverage here is not a guarantee.",
                    "Screened-only arms have selected candidate support; use matched comparisons, not unmatched full-menu rankings.",
                    "Input consistency is checked, but this diagnostic does not verify prospective receipts or fit/calibration provenance."])
