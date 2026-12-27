"""Descriptive endpoint and masked-fusion diagnostics; no fitting or file access."""
from __future__ import annotations

import itertools
import math
import statistics

EPS = 1e-12
WIDTH_BY_PARAMETERS = {346880: 128, 708608: 192, 429312: 128, 914304: 192}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _mean(values):
    return math.fsum(v/len(values) for v in values) if values else None


def _errors(predicted, actual, ids):
    errors = [predicted[r]-actual[r] for r in ids if predicted[r] is not None]
    _check(all(math.isfinite(v) for v in errors), "Unrepresentable error")
    if not errors:
        return None
    scale = max(abs(v) for v in errors)
    rmse = scale*math.sqrt(_mean([(v/scale)**2 for v in errors])) if scale else 0.
    return dict(n=len(errors), mae=_mean([abs(v) for v in errors]), bias=_mean(errors), rmse=rmse)


def _ordering(predicted, actual, ids):
    if any(predicted[r] is None for r in ids):
        return None
    tied, pred_tied, correct, credit = 0, 0, 0, 0.
    for a, b in itertools.combinations(ids, 2):
        truth = (actual[a] > actual[b])-(actual[a] < actual[b])
        forecast = (predicted[a] > predicted[b])-(predicted[a] < predicted[b])
        if truth == 0:
            tied += 1
        elif forecast == 0:
            pred_tied += 1
            credit += .5
        elif truth == forecast:
            correct += 1
            credit += 1.
    pairs = len(ids)*(len(ids)-1)//2
    return dict(pairs=pairs, actual_ties=tied, eligible_pairs=pairs-tied, forecast_ties=pred_tied,
                correct_pairs=correct, credit=credit, accuracy=credit/(pairs-tied) if pairs > tied else None)


def _standardize(values):
    mean, sd = statistics.mean(values.values()), statistics.pstdev(values.values())
    return {r: (v-mean)/sd if sd > EPS else 0. for r, v in values.items()}, sd


def _fusion(panels, forecasts, gate, fixed, dense):
    raw = gate["scores"]["raw"]
    panels_out = {}
    for panel, ids in panels.items():
        a, raw_sd = _standardize({r: raw[r] for r in ids})
        b, primary_sd = _standardize({r: forecasts["gap_ensemble"][r]["validation"] for r in ids})
        c, masked_sd = _standardize({r: forecasts["gap_masked"][r]["validation"] for r in ids})
        scores = {r: .5*a[r]-.5*b[r] for r in ids}
        masked = {r: .5*a[r]-.5*c[r] for r in ids}
        rank = lambda values: sorted(ids, key=lambda r: (-values[r], -raw[r], r))
        primary_rank, masked_rank = rank(scores), rank(masked)
        _check(primary_rank == gate["rankings"]["primary"][panel] and
               masked_rank == gate["rankings"]["fusion50_gap_masked"][panel], "Gate fusion ranking differs")
        first, second = primary_rank[0], masked_rank[0]
        panels_out[panel] = dict(raw_sd=raw_sd, primary_forecast_sd=primary_sd, masked_forecast_sd=masked_sd,
            primary_flat=primary_sd <= EPS, masked_flat=masked_sd <= EPS,
            scores={r: dict(raw_z=a[r], primary_loss_z=b[r], masked_loss_z=c[r], primary=scores[r], masked=masked[r]) for r in ids},
            primary_rank=primary_rank, masked_rank=masked_rank, top1_changed=first != second,
            top2_set_changed=set(primary_rank[:2]) != set(masked_rank[:2]),
            rank_positions_changed=sum(x != y for x, y in zip(primary_rank, masked_rank)),
            mean_absolute_score_change=_mean([abs(scores[r]-masked[r]) for r in ids]),
            selected_fixed_difference=fixed[first]-fixed[second], selected_dense_difference=dense[first]-dense[second])
    rows = list(panels_out.values())
    return dict(per_panel=panels_out, aggregate=dict(panels=len(rows), top1_changed=sum(r["top1_changed"] for r in rows),
            top2_set_changed=sum(r["top2_set_changed"] for r in rows),
            selected_fixed_difference=_mean([r["selected_fixed_difference"] for r in rows]),
            selected_dense_difference=_mean([r["selected_dense_difference"] for r in rows])),
            difference_definition="Unmasked 50% fusion selected loss minus masked 50% fusion selected loss; negative favors unmasked.",
            standardized_sd_threshold=EPS, rankings_reproduced=True)


def analyze(issued, gate, train, validation, dense):
    """Summarize supplied completed outcomes against already-issued endpoints.

    Width is taken from context when present, otherwise from the four exact
    parameter counts of the locked two-layer pilot. No fresh labels tune or
    select a predictor. The extra estimate arm is separate from raw Qwen calls.
    """
    _check(isinstance(issued, dict) and isinstance(gate, dict), "Expected issued/gate mappings")
    panels, inputs, context, forecasts = (issued[k] for k in ("panels", "inputs", "context", "forecasts"))
    _check(isinstance(panels, dict) and panels and set(context) == set(panels), "Invalid panel/context coverage")
    ids = []
    for panel, members in panels.items():
        _check(isinstance(members, list) and len(members) >= 2 and all(isinstance(r, str) and r for r in members)
               and len(members) == len(set(members)), "Invalid panel members")
        ids += members
    _check(len(ids) == len(set(ids)), "Panels must be disjoint")
    for mapping in (inputs, train, validation, dense):
        _check(isinstance(mapping, dict) and set(mapping) == set(ids), "Outcome/input coverage differs")
    for r in ids:
        for series, key in ((train, "train"), (validation, "validation")):
            _check(isinstance(series[r], list) and len(series[r]) == 21 and all(_number(v) for v in series[r]), "Expected 21 finite outcomes")
            _check(isinstance(inputs[r][key], list) and len(inputs[r][key]) == 5 and series[r][:5] == inputs[r][key], "Visible prefix differs")
        _check(_number(dense[r]), "Nonfinite dense endpoint")
    _check(isinstance(forecasts, dict) and {"gap_ensemble", "gap_masked"} <= set(forecasts), "Missing gap/masked forecasts")
    predictions = {}
    for name, rows in forecasts.items():
        _check(isinstance(name, str) and name and isinstance(rows, dict) and set(rows) == set(ids), "Forecast coverage differs")
        for row in rows.values():
            _check(isinstance(row, dict) and set(row) == {"validation", "train", "gap"} and _number(row["validation"]), "Invalid numeric forecast")
            _check((row["train"] is None and row["gap"] is None) or
                   (_number(row["train"]) and _number(row["gap"]) and abs(row["validation"]-row["train"]-row["gap"]) < 1e-9), "Inconsistent train/gap forecast")
        predictions[name] = {r: dict(rows[r]) for r in ids}
    for key in ("raw", "estimate"):
        _check(isinstance(gate["scores"][key], dict) and set(gate["scores"][key]) == set(ids) and
               all(_number(v) for v in gate["scores"][key].values()), "Gate score coverage or values differ")
    _check(all(0 <= v <= 1 for v in gate["scores"]["raw"].values()), "Raw Qwen scores must be probabilities")
    for key in ("primary", "fusion50_gap_masked"):
        _check(set(gate["rankings"][key]) == set(panels), "Gate ranking panel coverage differs")
    names = list(predictions)
    added = {"llm_endpoint", "gap_prefix_carry", *("average_"+m for m in names)}
    _check(not set(names)&added, "Diagnostic method-name collision")
    predictions["llm_endpoint"] = {r: dict(validation=gate["scores"]["estimate"][r], train=None, gap=None) for r in ids}
    for name in names:
        predictions["average_"+name] = {r: dict(validation=.5*forecasts[name][r]["validation"]+.5*gate["scores"]["estimate"][r],
                                                 train=None, gap=None) for r in ids}
    predictions["gap_prefix_carry"] = {r: dict(validation=None, train=None, gap=validation[r][4]-train[r][4]) for r in ids}
    actual = dict(validation={r: validation[r][-1] for r in ids}, train={r: train[r][-1] for r in ids},
                  gap={r: validation[r][-1]-train[r][-1] for r in ids}, validation_dense=dense)
    methods = {}
    for name, rows in predictions.items():
        values = {field: {r: rows[r]["validation" if field == "validation_dense" else field] for r in ids} for field in actual}
        scores = lambda members: {field: _errors(values[field], actual[field], members) for field in actual}
        order = {p: _ordering(values["validation"], actual["validation"], members) for p, members in panels.items()}
        valid = [r for r in order.values() if r is not None]
        eligible = sum(r["eligible_pairs"] for r in valid)
        defined = [r["accuracy"] for r in valid if r["accuracy"] is not None]
        methods[name] = dict(all=scores(ids), per_panel={p: scores(members) for p, members in panels.items()},
            ordering=dict(per_panel=order, eligible_pairs=eligible, actual_ties=sum(r["actual_ties"] for r in valid),
                          forecast_ties=sum(r["forecast_ties"] for r in valid),
                          pair_weighted_accuracy=sum(r["credit"] for r in valid)/eligible if eligible else None,
                          panel_macro_accuracy=_mean(defined) if len(defined) == len(panels) else None,
                          defined_panels=len(defined), total_panels=len(panels)),
            kind="issued_numeric" if name in names else "gap_only_control" if name == "gap_prefix_carry" else "extra_estimate_arm_diagnostic")
    records = {}
    for panel, members in panels.items():
        c = context[panel]
        for rid in members:
            x = inputs[rid]
            width = c.get("width", WIDTH_BY_PARAMETERS.get(x["parameters"]))
            _check(type(width) is int and width > 0, "Width absent and parameter count is outside locked pilot")
            _check(x["steps"] == c["steps"] and x["parameters"] == c["parameters"], "Context/visible metadata differ")
            _check(type(x["steps"]) is int and x["steps"] > 0 and _number(x["lr"]) and x["lr"] > 0
                   and x["schedule"] in ("flat", "cosine"), "Invalid run metadata")
            _check(type(x["train_bytes"]) is int and x["train_bytes"] > 0 and
                   x["train_bytes"] == c["train_bytes"], "Invalid or inconsistent train_bytes")
            records[rid] = dict(panel=panel, architecture=c["architecture"], dataset=c["dataset"], steps=x["steps"], width=width,
                               schedule=x["schedule"], lr=x["lr"], train_bytes=x["train_bytes"], train_change=train[rid][-1]-train[rid][4],
                               validation_change=validation[rid][-1]-validation[rid][4],
                               gap_change=(validation[rid][-1]-train[rid][-1])-(validation[rid][4]-train[rid][4]))
    def changes(members):
        out = dict(n=len(members))
        for field in ("train_change", "validation_change", "gap_change"):
            values = [records[r][field] for r in members]
            out[field] = dict(mean=_mean(values), median=statistics.median(values), min=min(values), max=max(values),
                              positive=sum(v > 0 for v in values), zero=sum(v == 0 for v in values), negative=sum(v < 0 for v in values))
        return out
    by = {}
    for field in ("architecture", "dataset", "steps", "width", "schedule", "lr", "train_bytes"):
        groups = {}
        for rid, row in records.items():
            groups.setdefault(str(row[field]), []).append(rid)
        by[field] = {value: changes(members) for value, members in sorted(groups.items())}
    return dict(schema_version=1, population=dict(runs=len(ids), panels=len(panels), numeric_methods=len(names)),
        methods=methods, true_changes=dict(all=changes(ids), by=by),
        fusion_masking=_fusion(panels, forecasts, gate, actual["validation"], dense),
        definitions=dict(error="Predicted endpoint minus observed endpoint; bias is signed. MAE/RMSE pool equally weighted runs, with per-panel values retained.",
            gap="Validation minus training NLL. Gap carry-forward predicts the final gap equals the observed 20% gap; it has no invented validation/train forecast.",
            changes="Final minus 20% observation; negative train/validation change means improvement, positive gap change means widening.",
            ordering="Pairs are compared only within panels using fixed-window validation. Actual ties excluded; predicted ties earn half credit. Macro accuracy is null if any panel is undefined.",
            averages="llm_endpoint uses the separate estimate-arm mean. average_name is 50% that endpoint plus 50% the numerical validation endpoint; neither has a train/gap prediction.",
            dense="Same issued numerical endpoint scored on dense validation; fused choices remain the fixed-window gate decisions, never reranked using dense labels.",
            masking="Same raw Qwen probabilities and 50% standardization; masked numeric forecasts were issued after replacing train prefix with validation prefix. Zero SD threshold is 1e-12.",
            scope="Descriptive diagnostics, not additional primary tests or evidence of calibrated uncertainty. Estimate-arm calls are additional inference, separate from the shared primary raw-Qwen calls."))
