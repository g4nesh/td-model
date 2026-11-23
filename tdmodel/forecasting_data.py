"""Fixed-observation retrospective forecasting cases for the two NCPL targets.

The declared horizon defaults to the last *observed* curve coordinate, never
certified planned completion. Every query for a case sees the same prefix.
Reported outcome.value is deliberately not the trajectory endpoint target.

Grouping joins existing groups, seed/budget-free configurations, explicit
parent references, and exact first-five-point signatures within source, metric
and dataset identity. Prefix matches suggest shared lineage; they do not prove
it. These conservative connected components are split units, not independent
recipe families. No source files are modified and no source IDs enter features.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import statistics
from typing import Mapping

from .schema import canonical_hash, validate_record

COHORT_METRICS = {
    'ncpl-marin': {'name': 'c4_en_loss', 'split': 'validation', 'unit': 'nats_per_token', 'direction': 'min'},
    'ncpl-steplaw': {'name': 'smoothed_training_loss', 'split': 'train', 'unit': 'nats_per_token', 'direction': 'min'},
}
RECIPE_FIELDS = frozenset({
    'optimizer', 'learning_rate', 'adam_lr', 'batch_size', 'beta1', 'beta2',
    'epsilon', 'lr_schedule', 'min_lr', 'min_lr_ratio', 'max_grad_norm',
    'warmup', 'weight_decay', 'training_tokens_billions',
})
MODEL_FIELDS = ('parameter_count', 'layers', 'hidden_dimension', 'heads')
GROUP_IGNORED = frozenset({
    'seed', 'random_seed', 'rng_seed', 'run_id', 'trial_id', 'replicate',
    'training_tokens_billions', 'total_steps', 'max_steps', 'planned',
})


@dataclass(frozen=True)
class ForecastCase:
    run_id: str
    group_id: str
    cohort: str
    partition: str | None
    horizon: float
    cutoff: int
    prefix: tuple[tuple[float, float], ...]
    query_steps: tuple[float, ...]
    truth: tuple[float, ...]
    config_features: tuple[tuple[str, float | str], ...]
    prefix_sha256: str


class Cohorts(dict):
    """Source-keyed lists of copied records, with explicit exclusion diagnostics."""

    def __init__(self, values, diagnostics):
        super().__init__(values)
        self.diagnostics = diagnostics


def _clean_group_config(value):
    if isinstance(value, dict):
        return {k: _clean_group_config(v) for k, v in value.items() if k.lower() not in GROUP_IGNORED}
    if isinstance(value, list):
        return [_clean_group_config(v) for v in value]
    return value


def _config_key(record):
    return canonical_hash({'source': record['source']['name'], 'dataset': record['dataset'],
                           'model': _clean_group_config(record['model']),
                           'recipe': _clean_group_config(record['recipe'])})


def _shared_prefix_key(record):
    if len(record['curve']) < 5:
        return None
    return canonical_hash({'source': record['source']['name'], 'dataset': record['dataset'],
                           'metric': record['metric'], 'axis': record['budget']['axis'],
                           'prefix': record['curve'][:5]})


def load_cohorts(path: str | Path) -> Cohorts:
    """Load measured NCPL trajectories, retaining exclusion/grouping counts.

    Unknown completion is admitted only with observed-endpoint semantics. Failed,
    censored, wrong-metric and short records remain counted rather than relabeled.
    Source IDs, existing groups and known parent links are never model features.
    """
    records, seen, excluded = [], Counter(), Counter()
    with Path(path).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            source = record.get('source', {}).get('name', 'missing')
            seen[source] += 1
            if source not in COHORT_METRICS:
                excluded[f'{source}:unsupported_source'] += 1
                continue
            validate_record(record)
            records.append(record)

    # Join all relevant NCPL records before exclusions, preserving possible
    # lineage bridges through another metric or an unsuccessful related run.
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[max(a, b)] = min(a, b)
            return 1
        return 0

    index = {}
    joins = Counter()
    for i, record in enumerate(records):
        source = record['source']['name']
        tokens = [('existing_group', source, record['group_id']),
                  ('configuration', source, _config_key(record)),
                  ('run', source, record['run_id'])]
        parent = record.get('parent_run_id')
        if parent:
            tokens.append(('run', source, parent))
        for token in tokens:
            if token in index:
                joins[token[0]] += union(i, index[token])
            else:
                index[token] = i
    before_prefix = len({find(i) for i in range(len(records))})
    signatures = {}
    collision_groups = {}
    for i, record in enumerate(records):
        signature = _shared_prefix_key(record)
        if signature is None:
            continue
        collision_groups.setdefault(signature, set()).add(record['group_id'])
        if signature in signatures:
            joins['exact_five_point_prefix'] += union(i, signatures[signature])
        else:
            signatures[signature] = i
    members = {}
    for i, record in enumerate(records):
        members.setdefault(find(i), set()).add(f"{record['source']['name']}:{record['run_id']}")
    group_names = {root: 'forecast:' + canonical_hash(sorted(ids)) for root, ids in members.items()}
    result = {source: [] for source in COHORT_METRICS}
    retained, original_groups = Counter(), {}
    for i, record in enumerate(records):
        source = record['source']['name']
        original_groups.setdefault(source, set()).add(record['group_id'])
        reason = None
        if record['metric'] != COHORT_METRICS[source] or record['budget']['axis'] != 'steps':
            reason = 'incompatible_metric_or_axis'
        elif record['provenance']['kind'] != 'measured':
            reason = 'not_measured'
        elif record['outcome']['status'] in ('failed', 'censored'):
            reason = record['outcome']['status']
        elif len(record['curve']) < 2 or record['curve'][-1]['step'] <= 0:
            reason = 'no_positive_trajectory_horizon'
        if reason:
            excluded[f'{source}:{reason}'] += 1
            continue
        copied = deepcopy(record)
        copied.setdefault('metadata', {})['forecasting_original_group_id'] = record['group_id']
        copied['group_id'] = group_names[find(i)]
        result[source].append(copied)
        retained[source] += 1
    for rows in result.values():
        rows.sort(key=lambda record: record['run_id'])
    diagnostics = {
        'seen_records_by_source': dict(seen), 'retained_records_by_source': dict(retained),
        'excluded_records_by_reason': dict(excluded), 'successful_component_joins': dict(joins),
        'components_before_prefix_join': before_prefix, 'components_after_prefix_join': len(members),
        'cross_group_five_point_signatures': sum(len(g) > 1 for g in collision_groups.values()),
        'original_group_counts': {s: len(g) for s, g in original_groups.items()},
        'retained_component_counts': {s: len({r['group_id'] for r in rows}) for s, rows in result.items()},
        'completion_semantics': 'observed_endpoint_only; unknown is not certified completed',
        'grouping_limit': 'Conservative related-run components; exact shared prefixes suggest but do not prove lineage. Unrecorded ancestry can remain.',
    }
    return Cohorts(result, diagnostics)


def _features(record: Mapping) -> tuple[tuple[str, float | str], ...]:
    features = {}
    for section, keys in (('recipe', RECIPE_FIELDS), ('model', MODEL_FIELDS)):
        for key in sorted(keys):
            value = record.get(section, {}).get(key)
            if type(value) in (int, float) and math.isfinite(value):
                features[f'{section}.{key}'] = float(value)
            elif isinstance(value, str) and len(value) <= 128:
                features[f'{section}.{key}'] = value
    return tuple(sorted(features.items()))


def materialize(record: dict, prefix_fraction: float, query_fractions,
                *, horizon: float | None = None, partition: str | None = None) -> ForecastCase | None:
    """Create one immutable observation context, then attach suffix labels.

    Positive-prefix cases without any allowed observation return None. Zero
    prefix never sees even initialization loss. Queries select the first measured
    coordinate at/after each requested fraction, deduplicate, and include the
    horizon if measured. With an explicit horizon and removed future labels,
    missing queries are omitted; the observation context and its hash are fixed.
    No interpolation or padding invents observations.
    """
    source = record['source']['name']
    if source not in COHORT_METRICS or record['metric'] != COHORT_METRICS[source]:
        raise ValueError('Unsupported forecasting metric cohort')
    if type(prefix_fraction) not in (float, int) or not math.isfinite(prefix_fraction) or not 0 <= prefix_fraction < 1:
        raise ValueError('prefix_fraction must be finite in [0,1)')
    if partition not in (None, 'train', 'development', 'validation', 'calibration', 'test'):
        raise ValueError('Unknown partition')
    curve = tuple((float(p['step']), float(p['value'])) for p in record['curve'])
    if any(not math.isfinite(x) for point in curve for x in point) or any(p[0] < 0 for p in curve) or any(a[0] >= b[0] for a, b in zip(curve, curve[1:])):
        raise ValueError('Curve coordinates and values must be finite and strictly ordered')
    if horizon is None:
        if not curve:
            raise ValueError('An explicit horizon is required without future observations')
        horizon = curve[-1][0]
    if type(horizon) not in (int, float) or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError('horizon must be finite and positive')
    horizon = float(horizon)
    cutoff = math.floor(Decimal(str(prefix_fraction)) * Decimal(str(horizon)))
    prefix = tuple(p for p in curve if p[0] <= cutoff) if prefix_fraction > 0 else ()
    if prefix_fraction > 0 and not prefix:
        return None
    fractions = tuple(query_fractions)
    if any(type(f) not in (int, float) or not math.isfinite(f) or not 0 < f <= 1 for f in fractions):
        raise ValueError('query fractions must be finite in (0,1]')
    future = tuple(p for p in curve if cutoff < p[0] <= horizon)
    steps = [p[0] for p in future]
    indices = set()
    for fraction in sorted(set(fractions) | {1.0}):
        requested = fraction * horizon
        if requested <= cutoff:
            continue
        i = bisect_left(steps, requested)
        if i < len(steps):
            indices.add(i)
    selected = [future[i] for i in sorted(indices)]
    config = _features(record)
    prefix_hash = canonical_hash({'horizon': horizon, 'cutoff': cutoff, 'prefix': prefix,
                                  'config_features': config})
    return ForecastCase(record['run_id'], record['group_id'], source, partition, horizon,
                        cutoff, prefix, tuple(p[0] for p in selected), tuple(p[1] for p in selected),
                        config, prefix_hash)


def feature_row(case: ForecastCase, query_step: float) -> dict[str, float | str]:
    """Expose a query and the same frozen observation context, never truth."""
    if type(query_step) not in (int, float) or not math.isfinite(query_step) or not case.cutoff < query_step <= case.horizon:
        raise ValueError('Query must be after the fixed cutoff and no later than horizon')
    if any(step > case.cutoff for step, _ in case.prefix):
        raise ValueError('Prefix contains future observations')
    result = dict(case.config_features)
    result.update(total_horizon=case.horizon, query_budget=float(query_step),
                  query_horizon=float(query_step), remaining_horizon=float(query_step - case.cutoff),
                  observation_cutoff=float(case.cutoff), prefix_available=float(bool(case.prefix)))
    result['prefix.count'] = float(len(case.prefix))
    result['prefix.has_slope'] = float(len(case.prefix) > 1)
    if case.prefix:
        steps, values = zip(*case.prefix)
        mean_step, mean_value = statistics.fmean(steps), statistics.fmean(values)
        denominator = sum((x - mean_step) ** 2 for x in steps)
        result.update({
            'prefix.first': values[0], 'prefix.last': values[-1],
            'prefix.mean': mean_value, 'prefix.std': statistics.pstdev(values),
            'prefix.min': min(values), 'prefix.max': max(values),
            'prefix.first_step': steps[0], 'prefix.last_step': steps[-1],
            'prefix.elapsed_fraction': steps[-1] / case.horizon,
            'prefix.slope': sum((x - mean_step) * (y - mean_value) for x, y in case.prefix) / denominator if denominator else 0.,
            'prefix.last_slope': (values[-1] - values[-2]) / (steps[-1] - steps[-2]) if len(values) > 1 else 0.,
        })
    return result
