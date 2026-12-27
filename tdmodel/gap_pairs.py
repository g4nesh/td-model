"""Descriptive paired analysis for the paired gap pilot and separate high-reuse challenge.

No fitting, file access, cost inference or prospective-order certification.
Differences are method minus LLM: negative favors the method. k=2 is secondary.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import math

import numpy as np

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261227
CELL_FIELDS = ("architecture", "dataset", "width", "steps")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _mean(values):
    values = list(values)
    if not values or any(v is None for v in values):
        return None
    return math.fsum(v/len(values) for v in values)


def _ppl(regret):
    try:
        value = math.expm1(regret)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _counts(values):
    return {"wins": sum(v < 0 for v in values), "losses": sum(v > 0 for v in values),
            "ties": sum(v == 0 for v in values)}


def _validate(panels, rows, rankings, truth, dense, k, reuse, fields):
    _check(type(k) is int and k in (1, 2), "k must be 1 or 2")
    for name, value in (("panels", panels), ("rows", rows), ("rankings", rankings), ("truth", truth), ("dense", dense)):
        _check(isinstance(value, dict) and value and all(isinstance(key, str) and key for key in value), f"Invalid {name} mapping")
    _check({"primary", "llm"} <= set(rankings), "Rankings need primary and llm")
    ids = []
    info, cells = {}, defaultdict(list)
    recipe_menu = None
    for panel, members in sorted(panels.items()):
        _check(isinstance(members, (list, tuple)) and len(members) == 4 and all(isinstance(r, str) for r in members)
               and len(set(members)) == 4, "Each panel needs four unique IDs")
        _check(all(r in rows for r in members), "Missing row")
        group = [rows[r] for r in members]
        _check(all(isinstance(r, dict) and set((*fields, "seed", "lr", "schedule", "run_id")) <= set(r) for r in group), "Missing row metadata")
        for rid, row in zip(members, group):
            _check(row["run_id"] == rid and all(isinstance(row[f], str) and row[f] for f in fields[:2]), "Bad row identity")
            _check(all(type(row[f]) is int and row[f] > 0 for f in ("width", "steps")) and type(row["seed"]) is int and row["seed"] >= 0, "Invalid numeric metadata")
            _check(_number(row["lr"]) and row["lr"] > 0 and row["schedule"] in ("flat", "cosine"), "Invalid recipe")
        cell = tuple(group[0][f] for f in fields)
        seed = group[0]["seed"]
        _check(all(tuple(r[f] for f in fields) == cell and r["seed"] == seed for r in group), "Panel metadata or shared seed differs")
        menu = {(r["lr"], r["schedule"]) for r in group}
        rates = {r["lr"] for r in group}
        if reuse:
            _check(len(rates) == 4 and all(r["schedule"] == "cosine" and r["steps"] == 3200
                   and r["width"] == 128 and r["train_bytes"] in (65536,524288) for r in group), "Invalid reuse cell")
        else:
            _check(len(rates) == 2 and menu == set(product(rates, ("flat", "cosine"))), "Panel must cross two rates and two schedules")
        if recipe_menu is None:
            recipe_menu = menu
        _check(menu == recipe_menu, "Recipe menus differ across panels")
        info[panel] = dict(zip(fields, cell), seed=seed, cell=cell)
        cells[cell].append(panel)
        ids.extend(members)
    _check(len(ids) == len(set(ids)) and set(rows) == set(truth) == set(dense) == set(ids), "Rows and outcomes must exactly cover disjoint panels")
    _check(all(_number(v) and v >= 0 for source in (truth, dense) for v in source.values()), "Losses must be finite nonnegative numbers")
    levels = [sorted({cell[i] for cell in cells}) for i in range(len(fields))]
    _check(all(len(values) == 2 for values in levels) and set(cells) == set(product(*levels)), "Expected the full two-level factorial grid")
    for cell, members in cells.items():
        _check(len(members) == 2 and len({info[p]["seed"] for p in members}) == 2, "Every cell needs two distinct seed replicates")
        for rep, panel in enumerate(sorted(members, key=lambda p: info[p]["seed"])):
            info[panel]["rep"] = rep
    for method, groups in rankings.items():
        _check(isinstance(groups, dict) and set(groups) == set(panels), f"Incomplete ranking panels for {method}")
        for panel, order in groups.items():
            _check(isinstance(order, (list, tuple)) and len(order) == 4 and all(isinstance(r, str) for r in order)
                   and len(set(order)) == 4 and set(order) == set(panels[panel]), f"Ranking must be a full permutation: {method}/{panel}")
    return info, dict(cells), levels, sorted(recipe_menu)


def _deploy(order, truth, k):
    # Stable min preserves ranking order when original validation losses tie.
    return min(order[:k], key=truth.__getitem__)


def _macro(records, info, key):
    groups = defaultdict(list)
    for panel, record in records.items():
        groups[info[panel]["cell"]].append(record[key])
    return _mean(_mean(values) for values in groups.values())


def _summary(records, info):
    values = [r["delta_nats"] for r in records.values()]
    return dict(panels=len(records), cells=len({info[p]["cell"] for p in records}),
                mean_delta_nats=_macro(records, info, "delta_nats"), **_counts(values),
                method_regret_nats=_macro(records, info, "method_regret_nats"),
                llm_regret_nats=_macro(records, info, "llm_regret_nats"),
                method_winner_retention=_macro(records, info, "method_retained_winner"),
                llm_winner_retention=_macro(records, info, "llm_retained_winner"),
                dense_delta_nats=_macro(records, info, "dense_delta_nats"))


def analyze(panels, rows, rankings, truth, dense, k=1, *, reuse=False):
    """Compare every supplied ranking with LLM under equal-k completion semantics.

    Input plan rows define the grouping cells. Two seed replicates are averaged
    before resampling cells. Full panel/cell details are retained only for primary.
    """
    fields = ("architecture", "dataset", "train_bytes") if reuse else CELL_FIELDS
    info, cells, levels, menu = _validate(panels, rows, rankings, truth, dense, k, reuse, fields)
    axes = [(f, "horizon" if f == "steps" else f) for f in fields] + [("rep", "rep")]
    cell_order = sorted(cells)
    cell_names = {c: f"cell_{i:02d}" for i, c in enumerate(cell_order)}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(cells), size=(BOOTSTRAP_DRAWS, len(cells)))
    methods, primary = {}, {}
    for method in sorted(rankings):
        records = {}
        behavior = {key: Counter() for key in ("method_first_schedule", "llm_first_schedule", "method_deployed_schedule", "llm_deployed_schedule",
                                              "method_first_lr", "llm_first_lr", "method_deployed_lr", "llm_deployed_lr", "schedule_switch_llm_to_method", "lr_direction")}
        for panel, members in sorted(panels.items()):
            order, reference = rankings[method][panel], rankings["llm"][panel]
            chosen, other = _deploy(order, truth, k), _deploy(reference, truth, k)
            oracle = min(truth[r] for r in members)
            winners = {r for r in members if truth[r] == oracle}
            dense_oracle = min(dense[r] for r in members)
            a, b = truth[chosen], truth[other]
            delta = a-b
            _check(math.isfinite(delta), "Unrepresentable paired difference")
            records[panel] = dict(method_finalists=list(order[:k]), llm_finalists=list(reference[:k]),
                method_deployed=chosen, llm_deployed=other, method_loss=a, llm_loss=b, oracle_loss=oracle,
                delta_nats=delta, method_regret_nats=a-oracle, llm_regret_nats=b-oracle,
                method_ppl_penalty=_ppl(a-oracle), llm_ppl_penalty=_ppl(b-oracle),
                method_retained_winner=int(bool(winners & set(order[:k]))), llm_retained_winner=int(bool(winners & set(reference[:k]))),
                same_first_choice=int(order[0] == reference[0]), same_deployment=int(chosen == other),
                identical_finalist_set=int(set(order[:k]) == set(reference[:k])), overlap_fraction=len(set(order[:k]) & set(reference[:k]))/k,
                method_dense_loss=dense[chosen], llm_dense_loss=dense[other], dense_delta_nats=dense[chosen]-dense[other],
                method_dense_regret_nats=dense[chosen]-dense_oracle, llm_dense_regret_nats=dense[other]-dense_oracle,
                method_deployment_ties=sum(truth[r] == a for r in order[:k]), llm_deployment_ties=sum(truth[r] == b for r in reference[:k]),
                schedule_mismatch=int(rows[chosen]["schedule"] != rows[other]["schedule"]),
                lr_mismatch=int(rows[chosen]["lr"] != rows[other]["lr"]),
                method_oracle_schedule_mismatch=int(all(rows[chosen]["schedule"] != rows[r]["schedule"] for r in winners)),
                method_oracle_lr_mismatch=int(all(rows[chosen]["lr"] != rows[r]["lr"] for r in winners)))
            for prefix, rid in (("method_first", order[0]), ("llm_first", reference[0]), ("method_deployed", chosen), ("llm_deployed", other)):
                behavior[prefix+"_schedule"][rows[rid]["schedule"]] += 1
                behavior[prefix+"_lr"][format(rows[rid]["lr"], ".12g")] += 1
            behavior["schedule_switch_llm_to_method"][rows[other]["schedule"]+"->"+rows[chosen]["schedule"]] += 1
            behavior["lr_direction"]["lower" if rows[chosen]["lr"] < rows[other]["lr"] else "higher" if rows[chosen]["lr"] > rows[other]["lr"] else "same"] += 1
        per_cell = {cell_names[c]: _summary({p: records[p] for p in cells[c]}, info) for c in cell_order}
        cell_delta = np.array([per_cell[cell_names[c]]["mean_delta_nats"] for c in cell_order])
        # Divide before adding to avoid overflow when summing large finite values.
        sampled = (cell_delta[draws]/len(cells)).sum(axis=1)
        lower, upper = np.quantile(sampled, [.025, .975], method="linear").tolist()
        loco = {cell_names[c]: _mean(v for j, v in enumerate(cell_delta.tolist()) if j != i) for i, c in enumerate(cell_order)}
        subgroups = {}
        for field, name in axes:
            subgroups[name] = {str(value): _summary({p: r for p, r in records.items() if info[p][field] == value}, info)
                               for value in sorted({row[field] for row in info.values()})}
        aggregate = _summary(records, info)
        methods[method] = dict(
            paired={**{key: aggregate[key] for key in ("mean_delta_nats", "wins", "losses", "ties")},
                    "cell_outcomes": _counts(cell_delta.tolist()),
                    **{key: sum(r[key] for r in records.values()) for key in ("same_first_choice", "same_deployment", "identical_finalist_set")},
                    "changed_deployment": sum(not r["same_deployment"] for r in records.values()),
                    "mean_overlap_fraction": _macro(records, info, "overlap_fraction")},
            quality={key: _macro(records, info, key) for key in ("method_loss", "llm_loss", "method_regret_nats", "llm_regret_nats",
                    "method_ppl_penalty", "llm_ppl_penalty", "method_retained_winner", "llm_retained_winner")},
            ppl_overflow_panels={side: sum(r[side+"_ppl_penalty"] is None for r in records.values()) for side in ("method", "llm")},
            dense={"mean_delta_nats": _macro(records, info, "dense_delta_nats"),
                   **_counts([r["dense_delta_nats"] for r in records.values()]),
                   **{key: _macro(records, info, key) for key in ("method_dense_regret_nats", "llm_dense_regret_nats")},
                   "deployment_tie_panels": {side: sum(r[side+"_deployment_ties"] > 1 for r in records.values()) for side in ("method", "llm")}},
            bootstrap={"percentile_95": [lower, upper]},
            leave_one_cell_out={"min": min(loco.values()), "max": max(loco.values()), "negative": sum(v < 0 for v in loco.values()),
                                "positive": sum(v > 0 for v in loco.values()), "zero": sum(v == 0 for v in loco.values())},
            subgroups=subgroups,
            behavior={**{key: dict(sorted(value.items())) for key, value in behavior.items()},
                      **{key: sum(r[key] for r in records.values()) for key in ("schedule_mismatch", "lr_mismatch", "method_oracle_schedule_mismatch", "method_oracle_lr_mismatch")},
                      "schedule_and_lr_mismatch": sum(r["schedule_mismatch"] and r["lr_mismatch"] for r in records.values())})
        if method == "primary":
            books = {book: value["mean_delta_nats"] for book, value in subgroups["dataset"].items()}
            conditions = dict(lower_mean_loss=aggregate["mean_delta_nats"] < 0,
                              interval_entirely_below_zero=upper < 0,
                              favorable_on_both_books=all(value < 0 for value in books.values()))
            primary = dict(per_panel={p: {**records[p], "cell": cell_names[info[p]["cell"]], "rep": info[p]["rep"]} for p in records},
                           per_cell={cell_names[c]: {**dict(zip(fields, c)), **per_cell[cell_names[c]]} for c in cell_order},
                           leave_one_cell_out=loco,
                           formal_pilot_win={"applicable": k == 1, "conditions": conditions,
                               "book_mean_deltas": books, "passes_numerical_rule": all(conditions.values()),
                               "clear_pilot_win": k == 1 and all(conditions.values()),
                               "status": "primary_rule" if k == 1 else "secondary_k2_not_primary",
                               "scope": "Conditional on the caller verifying the frozen primary and complete execution audit; descriptive small-grid stability only."})
    if reuse:
        primary["formal_pilot_win"] = dict(applicable=False, status="separate_reuse_challenge", clear_pilot_win=False)
    result = dict(schema_version=1, k=k, reference="llm",
        design={"panels": len(panels), "cells": len(cells), "replicates_per_cell": 2, "candidates_per_panel": 4,
                "methods": len(rankings), "levels": dict(zip(fields, levels)), "menu": [[lr, schedule] for lr, schedule in menu]},
        resampling={"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "unit": " × ".join(fields)+" cell",
                    "interval": "2.5% and 97.5% percentile, linear quantiles; same paired cell draws for every method",
                    "weighting": "average both seed replicates within a cell, then equal weight over cells"},
        definitions={"difference": "method original-validation deployed NLL minus llm; negative is a method win; exact equality is a tie",
                     "deployment": "complete top k; take the lowest original validation NLL, breaking exact ties by supplied ranking order",
                     "dense": "evaluate the same original-validation deployed IDs on dense validation; never reselect using dense labels",
                     "regret": "deployed NLL minus minimum NLL among all four candidates; PPL penalty is exp(regret)-1 before averaging",
                     "winner_retention": "a selected set contains at least one exact tied original-validation oracle winner",
                     "overlap": "intersection size divided by k; identity, first-choice agreement and equal outcomes are separate",
                     "rep": "0/1 by ascending seed within each metadata-defined cell; candidate IDs do not define cells",
                     "subgroups": "same cell-first weighting within each subgroup; rep subgroups have one seed observation per cell",
                     "behavior": "first-choice and original-validation deployed schedule/LR counts are separate; switches are llm to method",
                     "oracle_mismatch": "deployed schedule or rate matches none of the exact tied primary-validation oracle winners",
                     "overflow": "unrepresentable PPL penalties are null; any such panel makes its aggregate null, never silently excluded",
                     "scope": f"{len(cells)} related cells share two books, architectures and a recipe menu. Intervals are descriptive; secondary methods and k=2 need fresh confirmation."},
        methods=methods, primary=primary)
    if "fusion50_gap_masked" in rankings:
        ablation = analyze(panels, rows, {"primary": rankings["primary"], "llm": rankings["fusion50_gap_masked"]}, truth, dense, k, reuse=reuse)
        result["secondary_mechanism"] = dict(
            method="primary", reference="fusion50_gap_masked", formal_primary_rule_applies=False,
            definition="Primary minus supplied matched gap-masked fusion; same Qwen and masked-model provenance must be verified by caller.",
            comparison=ablation["methods"]["primary"], per_cell=ablation["primary"]["per_cell"],
            leave_one_cell_out=ablation["primary"]["leave_one_cell_out"])
    return result
