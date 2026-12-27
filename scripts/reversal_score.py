"""Pure replay of sealed rankings under matched 20% observation and completion budgets.

score(plan, gate, trajectories) returns JSON-compatible descriptive results.
The caller verifies artifact hashes and sealing order before supplying outcomes.
Only the supplied order decides which suffixes are visible to a policy.
"""
from collections import defaultdict
from itertools import permutations, product
import math

import numpy as np

from tdmodel.reversal import METHODS, MARGIN, PRIMARY, is_reversal

FIELDS = ("dataset", "architecture", "steps", "passes")
CONTROLS = ("gap_ratio", "fusion75_gap_ratio", "llm", "early", "exposure")
DRAWS, SEED = 10_000, 20261227


def _check(value, message):
    if not value:
        raise ValueError(message)


def _loss(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _mean(values):
    values = list(values)
    return math.fsum(x/len(values) for x in values)


def _validate(plan, gate, trajectories):
    rows, panels = plan["rows"], plan["panels"]
    rankings, predictions = gate["rankings"], gate["predictions"]
    _check({PRIMARY, *CONTROLS} <= rankings.keys() and "uniform" not in rankings, "Missing or reserved policy")
    _check(rows.keys() == predictions.keys() == trajectories.keys(), "Prediction or outcome coverage")
    _check(all(mapping.keys() == panels.keys() for mapping in rankings.values()), "Incomplete panel rankings")
    all_ids, rates, metadata, cells = set(), None, {}, defaultdict(list)
    for panel, ids in sorted(panels.items()):
        _check(len(ids) == len(set(ids)) == 4 and set(ids) <= rows.keys() and not set(ids) & all_ids,
               "Expected four disjoint candidates per panel")
        all_ids.update(ids)
        group = [rows[r] for r in ids]
        base = group[0]
        fields = ("architecture", "dataset", "width", "steps", "train_bytes", "seed")
        _check(all(all(row.get(key) == base.get(key) for key in fields) for row in group), "Mixed panel cells or seeds")
        _check(type(base.get("seed")) is int and base["width"] == 128 and base["steps"] in (2560, 5120)
               and type(base["train_bytes"]) is int and base["train_bytes"] > 0, "Invalid recipe")
        passes, remainder = divmod(512*base["steps"], base["train_bytes"])
        _check(passes in (5, 20) and remainder == 0, "Invalid exposure")
        menu = {r["lr"] for r in group}
        _check(all(r["schedule"] == "cosine" and _loss(r["lr"]) and r["lr"] > 0 for r in group)
               and len(menu) == 4 and (rates is None or rates == menu), "Invalid rate menu")
        rates = menu
        cell = (base["dataset"], base["architecture"], base["steps"], passes)
        cells[cell].append(panel)
        metadata[panel] = dict(zip(FIELDS, cell), seed=base["seed"])
        for rid in ids:
            actual, forecast = trajectories[rid], predictions[rid]
            _check(rows[rid]["run_id"] == rid and _loss(actual.get("dense")), "Missing dense validation or ID mismatch")
            for field in ("train", "validation"):
                curve = actual.get(field)
                _check(isinstance(curve, list) and len(curve) == 21 and all(map(_loss, curve)), "Invalid trajectory")
            _check(set(forecast) == set(METHODS) and all(_loss(p.get("validation")) and _loss(p.get("risk"))
                   and p["risk"] <= 1 for p in forecast.values()), "Incomplete or invalid prediction")
        for name, mapping in rankings.items():
            order = mapping[panel]
            _check(len(order) == 4 and set(order) == set(ids), f"Invalid ranking for {name}/{panel}")
            if name == "early":
                values = [trajectories[r]["validation"][4] for r in order]
                _check(values == sorted(values), "Early ranking inconsistent with prefix")
            if name in METHODS:
                values = [predictions[r][name]["validation"] for r in order]
                _check(values == sorted(values), f"Numerical ranking inconsistent with predictions for {name}")
    levels = [sorted({m[key] for m in metadata.values()}) for key in FIELDS]
    _check(all_ids == rows.keys() and all(len(a) == 2 for a in levels)
           and set(cells) == set(product(*levels)), "Incomplete factorial design")
    _check(all(len(p) == 2 and len({metadata[i]["seed"] for i in p}) == 2 for p in cells.values()),
           "Expected two distinct seed replicates per cell")
    subsets = {key: {str(level): [p for p, m in metadata.items() if m[key] == level] for level in axis}
               for key, axis in zip(FIELDS, levels)}
    return [cells[c] for c in sorted(cells)], subsets


def _by(subsets, summary):
    return {key: {level: summary(panels) for level, panels in groups.items()} for key, groups in subsets.items()}


def _panel(ids, order, k, trajectories):
    final = {r: trajectories[r]["validation"][-1] for r in ids}
    dense = {r: trajectories[r]["dense"] for r in ids}
    best = {r: min(trajectories[r]["validation"]) for r in ids}
    prefix = min(min(trajectories[r]["validation"][:5]) for r in ids)
    oracle = min(final.values())
    dense_oracle, checkpoint_oracle = min(dense.values()), min(best.values())
    # Enumerate ordered shortlists so exact terminal ties use a fair tie-break.
    options = [order[:k]] if order is not None else permutations(ids, k)
    measures = []
    for selected in options:
        deployed = min(selected, key=final.__getitem__)
        observed = min(prefix, min(best[r] for r in selected))
        loss = final[deployed]
        measures.append(dict(mean_loss=loss, regret=loss-oracle, retention=int(loss == oracle),
                             dense_loss=dense[deployed], dense_regret=dense[deployed]-dense_oracle,
                             checkpoint_loss=observed, checkpoint_regret=observed-checkpoint_oracle))
    if order is not None:
        return measures[0]
    return {key: _mean(m[key] for m in measures) for key in measures[0]}


def _quality(records, subset):
    # Complete, balanced design makes the panel mean identical to equal cell weighting.
    result = {key: _mean(records[p][key] for p in subset) for key in records[subset[0]]}
    return dict(panels=len(subset), retained=sum(records[p]["retention"] for p in subset), **result)


def _paired(primary, control, cells, draws):
    result = {}
    for key, prefix in (("mean_loss", ""), ("dense_loss", "dense_"), ("checkpoint_loss", "checkpoint_")):
        delta = {p: primary[p][key]-control[p][key] for p in primary}
        cells_delta = np.array([_mean(delta[p] for p in group) for group in cells])
        sampled = (cells_delta[draws] / len(cells)).sum(axis=1)
        result[prefix+"delta"] = _mean(cells_delta.tolist())
        result[prefix+"ci95"] = np.quantile(sampled, [.025, .975]).tolist()
        if key == "mean_loss":
            result.update(wins=sum(v < 0 for v in delta.values()), ties=sum(v == 0 for v in delta.values()),
                          losses=sum(v > 0 for v in delta.values()))
    return result


def _classify(labels, scores, decisions):
    """Average precision uses all equal scores together at each distinct threshold."""
    counts = defaultdict(list)
    for y, s in zip(labels, scores):
        counts[s].append(y)
    pos = sum(labels)
    seen = hits = 0
    ap = 0.
    for score in sorted(counts, reverse=True):
        ys = counts[score]
        seen += len(ys)
        hits += sum(ys)
        ap += sum(ys) * (hits/seen)
    tp = sum(y and d for y, d in zip(labels, decisions))
    fp = sum(decisions)-tp
    fn, tn = pos-tp, len(labels)-pos-fp
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(labels), ap=ap/pos if pos else None)


def _classification(panels, subsets, early, predictions, trajectories):
    ordered = sorted(panels)
    ids = [r for p in ordered for r in panels[p]]
    v = {r: trajectories[r]["validation"] for r in ids}
    t = {r: trajectories[r]["train"] for r in ids}
    event = {r: is_reversal(t[r][4], v[r][4], t[r][-1], v[r][-1]) for r in ids}
    leaders = {p: early[p][0] for p in ordered}
    best = {p: min(v[r][-1] for r in panels[p]) for p in ordered}
    flip = {p: v[leaders[p]][-1] > best[p]+MARGIN for p in ordered}

    def frequency(values):
        return dict(n=len(values), positives=sum(values), prevalence=sum(values)/len(values))

    def event_summary(group):
        chosen = [r for p in group for r in panels[p]]
        return dict(**frequency([event[r] for r in chosen]),
                    validation_worse=sum(v[r][-1] > v[r][4]+MARGIN for r in chosen))

    def leader_summary(group):
        return dict(**frequency([flip[p] for p in group]),
                    displaced=sum(v[leaders[p]][-1] > best[p] for p in group),
                    joint_events=sum(event[leaders[p]] for p in group))

    events = dict(**event_summary(ordered), by=_by(subsets, event_summary), methods={})
    changes = dict(**leader_summary(ordered), by=_by(subsets, leader_summary), methods={})
    for name in METHODS:
        estimates = {r: predictions[r][name]["validation"] for r in ids}
        risks = [predictions[r][name]["risk"] for r in ids]
        labels = [event[r] for r in ids]
        stats = _classify(labels, risks, [s >= .5 for s in risks])
        stats["brier"] = _mean((s-y)**2 for s, y in zip(risks, labels))
        stats["endpoint_mae"] = _mean(abs(estimates[r]-v[r][-1]) for r in ids)
        events["methods"][name] = stats
        oracle = {p: min(estimates[r] for r in panels[p]) for p in ordered}
        margins = [estimates[leaders[p]]-oracle[p] for p in ordered]
        decisions = [estimates[leaders[p]] > oracle[p]+MARGIN for p in ordered]
        changes["methods"][name] = _classify([flip[p] for p in ordered], margins, decisions)
    return events, changes


def score(plan, gate, trajectories):
    """Analyze a complete balanced experiment without fitting or file access."""
    cells, subsets = _validate(plan, gate, trajectories)
    panels, rankings = plan["panels"], gate["rankings"]
    draws = np.random.default_rng(SEED).integers(0, len(cells), size=(DRAWS, len(cells)))
    result = dict(schema_version=1, primary=PRIMARY, paired={},
        design=dict(cells=len(cells), panels=len(panels), runs=len(trajectories), draws=DRAWS, seed=SEED,
                    margin=MARGIN, risk_threshold=.5),
        definitions=dict(
            replay="Observe 20% of four runs. Complete top k. Choose the lowest terminal validation, breaking ties by ranking order.",
            retention="Fraction of panels retaining any exact terminal winner. Uniform averages every ordered k-subset.",
            dense="Dense validation of the same deployed ID. Dense regret uses the lowest dense endpoint in the panel.",
            checkpoint="Best logged validation over every prefix and selected suffixes. Regret uses the minimum over all four full curves. No checkpoint recovery assumed.",
            paired="Primary minus control loss in nats per byte. Negative favors primary. Average seeds within cells and bootstrap 16 related cells. Descriptive percentile intervals only.",
            events="Final validation > 20% validation + margin and final train < 20% train. Risk >= 0.5 predicts positive.",
            leaders="20% leader ends above best final validation + margin. Predicted endpoint margin ranks alerts. Displaced counts all strict losses.",
            ap="Average precision groups equal scores. Null if no positives. Only numerical methods issue risks."))
    result["events"], result["leaders"] = _classification(
        panels, subsets, rankings["early"], gate["predictions"], trajectories)
    for k in (1, 2):
        key = f"k{k}"
        raw, result[key] = {}, {}
        for name, order in sorted({**rankings, "uniform": None}.items()):
            raw[name] = {p: _panel(panels[p], order[p] if order is not None else None, k, trajectories)
                         for p in sorted(panels)}
            table = raw[name]
            result[key][name] = dict(**_quality(table, sorted(panels)), by=_by(subsets, lambda ps: _quality(table, ps)))
        result["paired"][key] = {c: _paired(raw[PRIMARY], raw[c], cells, draws) for c in (*CONTROLS, "uniform")}
    return result
