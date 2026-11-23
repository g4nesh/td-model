#!/usr/bin/env python3
"""Audit existing normalized records; never train, relabel, or download data.

Print JSON by default. --output creates a new file exclusively and refuses to
overwrite an existing result. Counts describe metric records, not independent runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import statistics

FRACTIONS = (0.01, 0.05, 0.1, 0.25, 0.5)
ROOT = Path(__file__).resolve().parents[1]


def audit_records(path: Path) -> dict:
    by, all_groups, digest = {}, set(), hashlib.sha256()
    for raw in path.open('rb'):
        digest.update(raw)
        if not raw.strip():
            continue
        r = json.loads(raw)
        source = r['source']['name']
        if source not in by:
            by[source] = {
                'records': 0, 'groups': set(), 'curve_points': 0,
                'curves_ge_2': 0, 'groups_with_curves_ge_2': set(),
                'planned_positive': 0, 'planned_and_curve_ge_2': 0,
                'last_ge_planned': 0, 'last_close_planned': 0,
                'completed_planned_curve_ge_2_last_close_planned': 0,
                'status': Counter(), 'metric_definitions': Counter(),
                'budget_axes': Counter(), 'checkpoint_state': Counter(),
                'parameter_count_known': 0, 'tokenizer_known': 0,
                'dataset_version_known': 0, 'nonempty_observed_telemetry': 0,
                'source_final_differs_from_curve_endpoint': 0,
                'source_revisions': set(), '_endpoint_errors': [],
                'prefix_eligibility': {str(f): {
                    'one_or_more_points': 0, 'two_or_more_points': 0,
                    'two_or_more_points_nonfailed': 0} for f in FRACTIONS},
            }
        a = by[source]
        c, status, planned = r['curve'], r['outcome']['status'], r['budget'].get('planned')
        a['records'] += 1
        a['groups'].add(r['group_id'])
        all_groups.add(r['group_id'])
        a['curve_points'] += len(c)
        a['status'][status] += 1
        a['source_revisions'].add(r['source']['revision'])
        a['metric_definitions'][json.dumps(r['metric'], sort_keys=True)] += 1
        a['budget_axes'][r['budget']['axis']] += 1
        a['checkpoint_state'][r['provenance'].get('checkpoint_state', 'unspecified')] += 1
        a['parameter_count_known'] += r['model'].get('parameter_count') is not None
        a['tokenizer_known'] += r['dataset']['tokenizer'] not in ('unknown', 'unspecified')
        a['dataset_version_known'] += r['dataset']['version'] not in ('unknown', 'unspecified')
        a['nonempty_observed_telemetry'] += bool(r.get('metadata', {}).get('observed_telemetry'))
        if len(c) >= 2:
            a['curves_ge_2'] += 1
            a['groups_with_curves_ge_2'].add(r['group_id'])
        valid_planned = type(planned) in (float, int) and math.isfinite(planned) and planned > 0
        if valid_planned:
            a['planned_positive'] += 1
            a['planned_and_curve_ge_2'] += len(c) >= 2
            if c:
                close = math.isclose(c[-1]['step'], planned, rel_tol=1e-8, abs_tol=1e-8)
                a['last_ge_planned'] += c[-1]['step'] >= planned
                a['last_close_planned'] += close
                a['completed_planned_curve_ge_2_last_close_planned'] += (
                    status == 'completed' and len(c) >= 2 and close)
        if c and r['outcome'].get('value') is not None:
            error = abs(c[-1]['value'] - r['outcome']['value'])
            a['_endpoint_errors'].append(error)
            a['source_final_differs_from_curve_endpoint'] += not math.isclose(
                c[-1]['value'], r['outcome']['value'], rel_tol=1e-10, abs_tol=1e-10)
        if len(c) >= 2 and c[-1]['step'] > 0:
            for f in FRACTIONS:
                n = sum(p['step'] <= f * c[-1]['step'] and p['step'] < c[-1]['step'] for p in c)
                row = a['prefix_eligibility'][str(f)]
                row['one_or_more_points'] += n >= 1
                row['two_or_more_points'] += n >= 2
                row['two_or_more_points_nonfailed'] += n >= 2 and status not in ('failed', 'censored')
    for a in by.values():
        for key in ('groups', 'groups_with_curves_ge_2'):
            a[key] = len(a[key])
        a['source_revisions'] = sorted(a['source_revisions'])
        a['metric_definitions'] = [{'definition': json.loads(k), 'records': v}
                                   for k, v in sorted(a['metric_definitions'].items())]
        values = a.pop('_endpoint_errors')
        a['outcome_minus_last_curve_abs'] = (
            {'median': statistics.median(values), 'max': max(values)} if values else None)
    return {'corpus_sha256': digest.hexdigest(), 'record_count': sum(a['records'] for a in by.values()),
            'group_count': len(all_groups), 'per_source': dict(sorted(by.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, default=ROOT / 'data/consortium-v2/records.jsonl')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit-date', default=date.today().isoformat())
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('--output already exists; choose a fresh file')
    result = audit_records(args.records)
    catalog = ROOT / 'catalog/collected_snapshot.json'
    expected = json.loads(catalog.read_text())['corpus_sha256']
    result.update({
        'audit_date': args.audit_date, 'kind': 'read_only_corpus_capability_audit',
        'corpus_path': str(args.records.resolve().relative_to(ROOT)) if args.records.resolve().is_relative_to(ROOT) else str(args.records.resolve()),
        'matches_catalog_sha256': result['corpus_sha256'] == expected,
        'input_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (catalog, ROOT / 'tdmodel/schema.py', ROOT / 'tdmodel/baselines.py', Path(__file__).resolve())},
        'method': {
            'reproduce': 'python3 scripts/audit_forecasting_readiness.py --audit-date 2026-11-22 --output /tmp/fresh-forecast-audit.json',
            'streaming': 'Every nonempty JSONL row parsed; SHA256 includes original bytes. Source artifacts are unchanged.',
            'groups': 'Existing group_id: conservative split key, not verified independent recipe family.',
            'planned': 'Finite positive numeric budget.planned; raw >= and math.isclose(rel_tol=abs_tol=1e-8) reported separately.',
            'strict_structural_terminal_candidate': 'Completed AND >=2 curve points AND positive planned budget AND last point close to planned; necessary structural condition only.',
            'prefix': 'Observed-endpoint query: cutoff=fraction*last step; count points <= cutoff and < endpoint. Initial step zero counts. Nonfailed excludes failed/censored, retains explicitly unknown completion.',
            'final_difference': 'outcome.value versus last curve value; math.isclose(rel_tol=abs_tol=1e-10). Disagreement requires an explicit target choice.',
            'axis_warning': 'LCBench nominal budget=50 and source labels through 51 are not automatically equivalent terminal points.',
            'target_warning': 'StepLaw smoothed training loss differs from Marin validation loss; reported final values can differ from stored curve endpoints.',
        },
    })
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.output is None:
        print(text, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as f:
            f.write(text)
        print(f'Wrote {args.output}: {result["record_count"]} records, {result["group_count"]} groups')


if __name__ == '__main__':
    main()
