"""Descriptive forecast and shortlist metrics on fully observed simulation panels.

No fitting, selection, missing-outcome imputation, or compute-savings inference.
Forecast coverage may be a declared subset; each method must use one query shape.
"""
from __future__ import annotations

import math


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _names(value, name, nonempty=True):
    _check(isinstance(value, dict) and (bool(value) or not nonempty), f"{name} must be a mapping")
    _check(all(isinstance(k, str) and k.strip() for k in value), f"{name} keys must be nonempty strings")


def _vector(value, sizes, name):
    _check(isinstance(value, (list, tuple)) and len(value) in sizes and
           all(type(v) in (float, int) and math.isfinite(v) for v in value),
           f"{name} must contain {sorted(sizes)} finite loss values")


def _mean(values):
    if not values:
        return None
    # Divide before summing so finite large inputs do not overflow an otherwise
    # representable arithmetic mean.
    return math.fsum(v/len(values) for v in values)


def _metrics(ids, truth, forecasts, full):
    if not ids:
        return None
    delta = [[p-y for p, y in zip(forecasts[rid], truth[rid] if full else truth[rid][-1:])] for rid in ids]
    _check(all(math.isfinite(d) for row in delta for d in row), "Nonfinite prediction error")
    # Exactly equivalent to abs(expm1(delta)) <= .05, without exponential overflow.
    low, high = math.log1p(-.05), math.log1p(.05)
    hits = [[low <= d <= high for d in row] for row in delta]
    endpoints = [row[-1] for row in delta]
    return dict(runs=len(ids), scored_queries_per_run=16 if full else 1,
                endpoint_mae=_mean([abs(v) for v in endpoints]), endpoint_bias=_mean(endpoints),
                suffix_mae=_mean([abs(v) for row in delta for v in row]) if full else None,
                suffix_bias=_mean([v for row in delta for v in row]) if full else None,
                endpoint_ppl_5pct_count=sum(row[-1] for row in hits),
                endpoint_ppl_5pct_fraction=_mean([int(row[-1]) for row in hits]),
                suffix_all_ppl_5pct_count=sum(all(row) for row in hits) if full else None,
                suffix_all_ppl_5pct_fraction=_mean([int(all(row)) for row in hits]) if full else None,
                suffix_point_ppl_5pct_fraction=_mean([int(v) for row in hits for v in row]) if full else None)


_SCORES = ("endpoint_mae", "endpoint_bias", "suffix_mae", "suffix_bias", "endpoint_ppl_5pct_fraction",
           "suffix_all_ppl_5pct_fraction", "suffix_point_ppl_5pct_fraction")
_POLICY_SCORES = ("best_regret", "winner_recall", "winner_fraction", "top1_regret", "top1_winner_hit")


def _macro(rows, fields):
    return {key: _mean([r[key] for r in rows]) if rows and all(r[key] is not None for r in rows) else None for key in fields}


def _random(endpoint_losses, k):
    ordered = sorted(endpoint_losses)
    n, best = len(ordered), ordered[0]
    winners = ordered.count(best)
    combinations = math.comb(n, k)
    # Probability that sorted index i is the minimum in a uniformly sampled k-set.
    expected_regret = math.fsum((value-best)*(math.comb(n-i-1, k-1)/combinations)
                               for i, value in enumerate(ordered[:n-k+1]))
    no_winners = math.comb(n-winners, k) if n-winners >= k else 0
    return dict(best_regret=expected_regret, winner_recall=1-no_winners/combinations,
                winner_fraction=k/n, top1_regret=_mean([v-best for v in ordered]),
                top1_winner_hit=winners/n, unordered_k_subsets=combinations)


def evaluate(panels, truth, predictions, shortlists, k=2):
    """Score endpoint selection and forecast accuracy without assuming common support.

    ``truth`` has exactly 16 queries per run (25%, 30%, ..., 100%). A method
    supplies either 16 queries or one endpoint for every run it covers. Methods
    may cover subsets, but their missing IDs and denominators remain explicit.
    Every policy supplies exactly k distinct ordered members of every panel.
    Panel memberships must be disjoint; otherwise macro groups would overlap.
    """
    _names(panels, "panels")
    _names(truth, "truth")
    _names(predictions, "predictions", nonempty=False)
    _names(shortlists, "shortlists", nonempty=False)
    _check(type(k) is int and k > 0, "k must be a positive integer")
    all_ids = []
    for panel, ids in panels.items():
        _check(isinstance(ids, (list, tuple)) and len(ids) >= k and
               all(isinstance(rid, str) and rid.strip() for rid in ids), f"Invalid panel {panel}")
        _check(len(ids) == len(set(ids)), f"Duplicate run in panel {panel}")
        all_ids.extend(ids)
    _check(len(all_ids) == len(set(all_ids)), "Panels must have disjoint run membership")
    _check(set(truth) == set(all_ids), "Truth must exactly cover the panel union")
    for rid, values in truth.items():
        _vector(values, {16}, f"Truth {rid}")
    for panel, ids in panels.items():
        endpoints = [truth[rid][-1] for rid in ids]
        _check(math.isfinite(max(endpoints)-min(endpoints)), f"Nonfinite endpoint loss range in {panel}")

    methods = {}
    for method, forecasts in predictions.items():
        _names(forecasts, f"Predictions {method}")
        _check(set(forecasts) <= set(truth), f"Unknown predicted runs for {method}")
        for rid, values in forecasts.items():
            _vector(values, {1, 16}, f"Prediction {method}/{rid}")
        shapes = {len(values) for values in forecasts.values()}
        _check(len(shapes) == 1, f"Mixed endpoint-only and full suffix forecasts in {method}")
        full = shapes == {16}
        by_panel = {}
        for panel, ids in panels.items():
            covered = [rid for rid in ids if rid in forecasts]
            missing = [rid for rid in ids if rid not in forecasts]
            by_panel[panel] = dict(coverage="complete" if not missing else "subset" if covered else "none",
                                   panel_runs=len(ids), forecast_runs=len(covered), run_ids=covered, missing_run_ids=missing,
                                   metrics=_metrics(covered, truth, forecasts, full))
        covered_panels = [r["metrics"] for r in by_panel.values() if r["metrics"] is not None]
        missing = [rid for rid in all_ids if rid not in forecasts]
        complete = not missing
        methods[method] = dict(forecast_kind="suffix_16" if full else "endpoint_only",
                              coverage=dict(status="complete" if complete else "subset", forecast_runs=len(forecasts),
                                            total_runs=len(all_ids), fraction=len(forecasts)/len(all_ids),
                                            covered_panels=len(covered_panels), total_panels=len(panels), missing_run_ids=missing),
                              per_panel=by_panel,
                              aggregate=dict(scope="complete_panel_union" if complete else "observed_forecast_subset_only",
                                             macro_observed_panels=_macro(covered_panels, _SCORES),
                                             macro_complete_support=_macro(covered_panels, _SCORES) if complete else None,
                                             pooled_observed_runs=_metrics(list(forecasts), truth, forecasts, full)))

    random_by_panel = {p: _random([truth[r][-1] for r in ids], k) for p, ids in panels.items()}
    costs = {p: dict(panel_runs=len(ids), selected_runs=k, selected_full_runs_fraction=k/len(ids),
                     all_prefix_then_selected_suffix_fraction=.2+.8*k/len(ids),
                     top1_full_run_fraction=1/len(ids), all_prefix_then_top1_suffix_fraction=.2+.8/len(ids))
             for p, ids in panels.items()}
    policies = {}
    for policy, selections in shortlists.items():
        _names(selections, f"Shortlists {policy}")
        _check(set(selections) == set(panels), f"Policy {policy} must cover every panel exactly")
        by_panel = {}
        for panel, ids in panels.items():
            selected = selections[panel]
            _check(isinstance(selected, (list, tuple)) and len(selected) == k and
                   all(isinstance(rid, str) for rid in selected) and len(set(selected)) == k and set(selected) <= set(ids),
                   f"Policy {policy}/{panel} needs exactly k distinct ordered panel members")
            best = min(truth[r][-1] for r in ids)
            winners = [r for r in ids if truth[r][-1] == best]
            selected_best, first = min(truth[r][-1] for r in selected), truth[selected[0]][-1]
            recalled = len(set(selected) & set(winners))
            by_panel[panel] = dict(panel_runs=len(ids), selected_run_ids=list(selected), oracle_best_loss=best,
                                   oracle_winner_ids=winners, shortlist_best_loss=selected_best,
                                   best_regret=selected_best-best, winner_recall=float(recalled > 0),
                                   winner_fraction=recalled/len(winners), top1_loss=first, top1_regret=first-best,
                                   top1_winner_hit=float(selected[0] in winners))
        policies[policy] = dict(per_panel=by_panel, macro=_macro(list(by_panel.values()), _POLICY_SCORES),
                               panels=len(panels), k=k)

    return dict(schema_version=1, population=dict(panels=len(panels), runs=len(all_ids), k=k, truth_queries=16,
                                                query_fractions=[i/20 for i in range(5, 21)]),
                methods=methods, policies=policies,
                random_baseline=dict(per_panel=random_by_panel, macro=_macro(list(random_by_panel.values()), _POLICY_SCORES)),
                conceptual_equal_cost=dict(per_panel=costs, macro=_macro(list(costs.values()),
                    ("selected_full_runs_fraction", "all_prefix_then_selected_suffix_fraction", "top1_full_run_fraction", "all_prefix_then_top1_suffix_fraction"))),
                definitions=dict(loss="Lower endpoint loss is better; regret uses the fully observed panel oracle.",
                    bias="Prediction minus truth. Full suffix MAE gives each of 16 queries equal weight.",
                    winner_recall="One if at least one exact tied endpoint winner is selected, otherwise zero. winner_fraction is the fraction of all tied winners selected.",
                    top1="First member of the supplied ordered shortlist, without reranking from outcomes.",
                    random="Exact uniform k-subset expectation without replacement; top1 is a uniformly random panel member. No Monte Carlo.",
                    aggregation="Equal weight per disjoint panel for macro scores. Observed-subset forecasts are explicitly labeled; complete-support scores are null when any forecast is missing.",
                    perplexity="Literal abs(exp(prediction-truth)-1)<=0.05, evaluated with equivalent asymmetric log bounds. Whole-suffix hit requires all 16 queries.",
                    cost="Conceptual equal-cost full-run step fractions: k/n from scratch, or 0.2+0.8*k/n if all n candidates run to 20% and only k continue. Assumes equal run cost; excludes donor training, fitting, inference, overhead and failures. These are not measured savings.",
                    uncertainty="Descriptive finite-panel evaluation; no independence or generalization claim, confidence interval, or method selection is inferred."))
