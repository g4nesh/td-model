"""Independent descriptive cost/quality evaluation of completed finalist replays.

Choices and complete costs are supplied by the caller; this module neither
selects a policy nor verifies a prospective seal or billing receipt.
"""
from __future__ import annotations

import math

GPU_HOUR_USD = 2.195  # Illustrative $4.39/hour dual-A100 scenario, divided by two.
FIELDS = ("updates", "gpu_s", "input_tokens", "output_tokens", "training_tokens")
WEIGHTS = {
    "primary": {"regret": .6, "gpu_s": .3, "llm_tokens": .1},
    "accuracy_first": {"regret": .8, "gpu_s": .15, "llm_tokens": .05},
    "cost_first": {"regret": .3, "gpu_s": .6, "llm_tokens": .1},
    "no_separate_token_weight": {"regret": .6, "gpu_s": .4, "llm_tokens": 0.},
}
COST_FIELDS = (*FIELDS, "llm_tokens", "combined_tokens", "illustrative_gpu_usd")
QUALITY_FIELDS = ("best_regret_nats", "best_relative_ppl_excess", "winner_retention", "winner_fraction",
                  "top1_regret_nats", "top1_relative_ppl_excess", "top1_winner_hit")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping(value, name):
    _check(isinstance(value, dict) and value and all(isinstance(k, str) and k.strip() for k in value),
           f"{name} must be a nonempty mapping with string keys")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _mean(values):
    return math.fsum(v/len(values) for v in values) if values and all(v is not None for v in values) else None


def _ppl(regret):
    try:
        value = math.expm1(regret)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _ratio(numerator, denominator):
    if denominator == 0:
        return dict(value=0. if numerator == 0 else None, status="both_zero" if numerator == 0 else "positive_over_zero",
                    numerator=numerator, denominator=denominator)
    value = numerator/denominator
    return dict(value=value if math.isfinite(value) else None, status="defined" if math.isfinite(value) else "overflow",
                numerator=numerator, denominator=denominator)


def _savings(value, reference):
    ratio = _ratio(value, reference)
    fraction = (0. if value == 0 else None) if reference == 0 else (1-ratio["value"] if ratio["value"] is not None else None)
    return dict(fraction=fraction, status=ratio["status"])


def _cost(row):
    result = dict(row)
    result["llm_tokens"] = row["input_tokens"]+row["output_tokens"]
    result["combined_tokens"] = row["training_tokens"]+result["llm_tokens"]
    result["illustrative_gpu_usd"] = row["gpu_s"]*(GPU_HOUR_USD/3600)
    return result


def _random(losses, k):
    ordered = sorted(losses)
    n, best = len(ordered), ordered[0]
    regrets = [value-best for value in ordered]
    count = math.comb(n, k)
    terms = [(regret, math.comb(n-i-1, k-1)/count) for i, regret in enumerate(regrets[:n-k+1])]
    ppl = [(_ppl(regret), weight) for regret, weight in terms]
    winners = ordered.count(best)
    missed = math.comb(n-winners, k) if n-winners >= k else 0
    top1_ppl = [_ppl(value) for value in regrets]
    return dict(k=k, unordered_subsets=count,
                best_regret_nats=math.fsum(value*weight for value, weight in terms),
                best_relative_ppl_excess=math.fsum(value*weight for value, weight in ppl) if all(value is not None for value, _ in ppl) else None,
                winner_retention=1-missed/count, winner_fraction=k/n,
                top1_regret_nats=_mean(regrets), top1_relative_ppl_excess=_mean(top1_ppl), top1_winner_hit=winners/n,
                relative_ppl_overflow=any(value is None for value, _ in ppl) or any(value is None for value in top1_ppl))


def _pareto(rows, dimensions):
    dominated = {}
    for policy, row in rows.items():
        dominated[policy] = sorted(other for other, candidate in rows.items() if other != policy and
                                   all(candidate[d] <= row[d] for d in dimensions) and
                                   any(candidate[d] < row[d] for d in dimensions))
    return dict(dimensions=list(dimensions), frontier=sorted(p for p, by in dominated.items() if not by), dominated_by=dominated)


def evaluate(panels, truth, choices, cost, *, baseline="full"):
    """Return JSON-safe descriptive metrics, exact random baselines and frontiers.

    Panels are disjoint fully observed menus. Every policy completes its supplied
    ordered finalists and deploys the lowest true final loss among them. The
    first-list-item result is reported separately. ``gpu_s`` must already sum
    device-seconds for training and local LLM inference, counted exactly once.
    ``cost['qwen_all']`` supplies the all-Qwen LLM-token denominator; it may be
    a cost-only reference when absent from ``choices``.
    """
    for value, name in ((panels, "panels"), (truth, "truth"), (choices, "choices"), (cost, "cost")):
        _mapping(value, name)
    _check(isinstance(baseline, str) and baseline in choices and baseline in cost, "Missing full-execution baseline")
    _check("qwen_all" in cost and set(cost) == set(choices)|{"qwen_all"}, "Cost must match policies plus the qwen_all reference")
    ids = []
    for panel, members in panels.items():
        _check(isinstance(members, (list, tuple)) and members and all(isinstance(r, str) and r.strip() for r in members)
               and len(members) == len(set(members)), f"Invalid panel {panel}")
        ids.extend(members)
    _check(len(ids) == len(set(ids)), "Panels must have disjoint run membership")
    _check(set(truth) == set(ids), "Truth must exactly cover panels")
    _check(all(_number(v) and v >= 0 for v in truth.values()), "Final NLL must be finite and nonnegative")
    for policy, groups in choices.items():
        _mapping(groups, f"Choices {policy}")
        _check(set(groups) == set(panels), f"Policy {policy} must cover every panel")
        for panel, selected in groups.items():
            _check(isinstance(selected, (list, tuple)) and selected and all(isinstance(r, str) for r in selected)
                   and len(selected) == len(set(selected)) and set(selected) <= set(panels[panel]),
                   f"Invalid finalists for {policy}/{panel}")
            if policy == baseline:
                _check(set(selected) == set(panels[panel]), "Full baseline must finish every panel member")
    costs = {}
    for policy, groups in cost.items():
        _mapping(groups, f"Cost {policy}")
        _check(set(groups) == set(panels), f"Cost {policy} must cover every panel")
        costs[policy] = {}
        for panel, row in groups.items():
            _check(isinstance(row, dict) and set(row) == set(FIELDS), f"Wrong cost fields for {policy}/{panel}")
            _check(all(type(row[f]) is int and row[f] >= 0 for f in FIELDS if f != "gpu_s") and
                   _number(row["gpu_s"]) and row["gpu_s"] >= 0, "Costs must be nonnegative; counters must be integers")
            costs[policy][panel] = _cost(row)

    random_cache = {}
    for panel, members in panels.items():
        losses = [truth[r] for r in members]
        _check(math.isfinite(max(losses)-min(losses)), "Unrepresentable NLL regret")
        for k in {1, *(len(groups[panel]) for groups in choices.values())}:
            random_cache[panel, k] = _random(losses, k)
    result = {}
    for policy, groups in choices.items():
        by_panel = {}
        for panel, selected in groups.items():
            members = panels[panel]
            oracle = min(truth[r] for r in members)
            winners = [r for r in members if truth[r] == oracle]
            achieved = min(truth[r] for r in selected)
            retained = [r for r in selected if r in winners]
            best_regret, top1_regret = achieved-oracle, truth[selected[0]]-oracle
            quality = dict(best_regret_nats=best_regret, best_relative_ppl_excess=_ppl(best_regret),
                           winner_retention=float(bool(retained)), winner_fraction=len(retained)/len(winners),
                           top1_regret_nats=top1_regret, top1_relative_ppl_excess=_ppl(top1_regret),
                           top1_winner_hit=float(selected[0] in winners))
            current, full = costs[policy][panel], costs[baseline][panel]
            components = dict(regret=_ratio(best_regret, random_cache[panel, 1]["best_regret_nats"]),
                              gpu_s=_ratio(current["gpu_s"], full["gpu_s"]),
                              llm_tokens=_ratio(current["llm_tokens"], costs["qwen_all"][panel]["llm_tokens"]))
            scores = {}
            for scenario, weights in WEIGHTS.items():
                undefined = [key for key, weight in weights.items() if weight > 0 and components[key]["value"] is None]
                scores[scenario] = dict(value=None if undefined else math.fsum(weight*components[key]["value"] for key, weight in weights.items() if weight),
                                        undefined_components=undefined)
            by_panel[panel] = dict(panel_runs=len(members), k=len(selected), ordered_finalists=list(selected),
                                   deployed_loss=achieved, deployed_tied_ids=[r for r in selected if truth[r] == achieved],
                                   oracle_loss=oracle, oracle_winner_ids=winners, quality=quality,
                                   relative_ppl_overflow=quality["best_relative_ppl_excess"] is None or quality["top1_relative_ppl_excess"] is None,
                                   random_same_k=dict(random_cache[panel, len(selected)]), cost=dict(current),
                                   savings_vs_full={field: _savings(current[field], full[field]) for field in COST_FIELDS},
                                   normalized_components=components, tradeoff_scores=scores)
        rows = list(by_panel.values())
        macro_scores = {scenario: dict(value=_mean([r["tradeoff_scores"][scenario]["value"] for r in rows]),
                                      defined_panels=sum(r["tradeoff_scores"][scenario]["value"] is not None for r in rows),
                                      total_panels=len(rows)) for scenario in WEIGHTS}
        result[policy] = dict(per_panel=by_panel,
            macro=dict(quality={field: _mean([r["quality"][field] for r in rows]) for field in QUALITY_FIELDS},
                       cost={field: _mean([r["cost"][field] for r in rows]) for field in COST_FIELDS},
                       random_same_k={field: _mean([r["random_same_k"][field] for r in rows]) for field in QUALITY_FIELDS},
                       savings_vs_full={field: _mean([r["savings_vs_full"][field]["fraction"] for r in rows]) for field in COST_FIELDS},
                       normalized_components={field: _mean([r["normalized_components"][field]["value"] for r in rows]) for field in ("regret", "gpu_s", "llm_tokens")},
                       tradeoff_scores=macro_scores),
            totals={field: sum(r["cost"][field] for r in rows) for field in COST_FIELDS})
    full_totals = result[baseline]["totals"]
    for policy in result:
        result[policy]["total_savings_vs_full"] = {field: _savings(result[policy]["totals"][field], full_totals[field]) for field in COST_FIELDS}
    def fronts(rows):
        return dict(quality_gpu=_pareto(rows, ("best_regret_nats", "gpu_s")),
                    quality_gpu_llm_tokens=_pareto(rows, ("best_regret_nats", "gpu_s", "llm_tokens")))
    pareto = dict(per_panel={panel: fronts({policy: {**value["per_panel"][panel]["quality"], **value["per_panel"][panel]["cost"]}
                                          for policy, value in result.items()}) for panel in panels},
                  macro=fronts({policy: {**value["macro"]["quality"], **value["macro"]["cost"]} for policy, value in result.items()}))
    return dict(schema_version=1, baseline=baseline, population=dict(panels=len(panels), runs=len(ids), policies=len(choices)),
                policies=result, pareto=pareto, weights={k: dict(v) for k, v in WEIGHTS.items()},
                dollar_scenario=dict(illustrative=True, hardware="dual A100", dual_gpu_usd_per_hour=4.39,
                                     usd_per_gpu_hour=GPU_HOUR_USD, rate_verified_by_evaluator=False,
                                     formula="gpu_s * 2.195 / 3600", local_llm_token_charge_usd=0.),
                normalization_references=dict(gpu_policy=baseline, token_policy="qwen_all", token_cost_only_reference="qwen_all" not in choices),
                definitions=dict(quality="Every selected finalist is completed; deployment uses its minimum actual final NLL. First-list-item regret is a separate diagnostic. Exact tied winners all count.",
                    random="Exact uniform k-subset sampling without replacement, matched to that policy's finalist count in each panel. Expected PPL excess averages exp(regret)-1, not exp(expected regret)-1.",
                    cost="Caller-provided total costs per policy/panel, including completed finalists, screening and local LLM inference once. gpu_s is summed GPU-device seconds, not wall seconds. No extra token-based dollar charge is applied to local Qwen.",
                    tokens="llm_tokens=input_tokens+output_tokens; combined_tokens=training_tokens+llm_tokens. Different tokenizers/workloads make combined token counts an accounting sum, not FLOP equivalents.",
                    aggregation="Macro gives every disjoint panel equal weight; costs also have summed totals. Macro savings averages panel fractions; total savings compares summed costs. Undefined values are never silently dropped.",
                    score="Lower is better. Primary=0.6*(best regret/random-one expected regret)+0.3*(GPU seconds/full GPU seconds)+0.1*(LLM tokens/all-Qwen LLM tokens). Scores are not clipped at one; alternative weights are explicit sensitivity scenarios.",
                    zero="Normalization 0/0 is 0 with status both_zero; positive/0 or overflow is null. A positive-weight null component makes the score null; zero-weight components are ignored. Zero-vs-zero cost savings is 0, not 100%.",
                    pareto="A policy is dominated only if another is no worse on every listed dimension and strictly better on at least one. Exact ties remain on the frontier. Macro frontiers use mean regret and mean costs, not weighted tradeoff scores.",
                    overflow="Unrepresentable relative PPL excess is null and flagged; finite NLL quality remains available.",
                    scope="Descriptive evaluation of supplied complete outcomes and costs. Prospective ordering, hardware rate, measured billing and policy generalization are not verified here."))
