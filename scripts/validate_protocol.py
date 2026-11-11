#!/usr/bin/env python3
"""Check protocol arithmetic and structural completeness; never launch training.

Default mode accepts unresolved null bindings in a design template. Frozen mode
requires explicit bindings and integrity results, but does not read their files,
verify scientific adequacy, approve spending, or establish checkpoint correctness.
Confirmation split counts are assigned/launched independent families, including
the fixed test launch cohort N_launch. They are never overwritten by achieved
checkpoint eligibility G or by completed-outcome counts; those belong in results.
"""

import argparse
from datetime import date
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys


def validate_protocol(data, require_frozen=False):
    """Return human-readable errors without modifying the supplied design."""
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    def obj(value, path, keys):
        if not isinstance(value, dict):
            errors.append(f"{path}: expected an object")
            return {}
        check(set(value) == set(keys.split()), f"{path}: required keys are {keys}")
        return value

    def number(value, path, *, integer=False, minimum=0, strict=False, nullable=False):
        if value is None and nullable:
            return None
        valid = type(value) is int if integer else type(value) in (int, float)
        if valid and isinstance(value, float):
            valid = math.isfinite(value)
        if valid:
            valid = value > minimum if strict else value >= minimum
        check(valid, f"{path}: expected {'integer' if integer else 'finite number'} "
              f"{'>' if strict else '>='} {minimum}")
        return value if valid else None

    def text(value, path, nullable=False):
        if value is None and nullable:
            return
        check(isinstance(value, str) and bool(value.strip()), f"{path}: expected nonempty text")

    def grid(value, path, fraction=False):
        if not isinstance(value, list) or not value:
            errors.append(f"{path}: expected a nonempty numeric list")
            return []
        valid = [number(v, f"{path}[{i}]", strict=True) for i, v in enumerate(value)]
        if any(v is None for v in valid):
            return []
        check(all(a < b for a, b in zip(valid, valid[1:])), f"{path}: values must be unique and increasing")
        if fraction:
            check(all(v < 1 for v in valid), f"{path}: fractions must be strictly between 0 and 1")
        else:
            check(1 in valid, f"{path}: must contain the unchanged multiplier 1")
        return valid

    d = obj(data, 'protocol', 'schema_version protocol_id status design_date pilot bindings integrity budget confirmation')
    check(type(d.get('schema_version')) is int and d.get('schema_version') == 1, 'schema_version: only integer version 1 is supported')
    text(d.get('protocol_id'), 'protocol_id')
    status = d.get('status')
    check(status in ('design_template', 'frozen'), 'status: expected design_template or frozen')
    if require_frozen:
        check(status == 'frozen', 'status: must be frozen for --require-frozen')
    frozen = require_frozen or status == 'frozen'
    try:
        parsed_date = date.fromisoformat(d.get('design_date'))
        if parsed_date.isoformat() != d.get('design_date'):
            raise ValueError('non-canonical date')
    except (ValueError, TypeError):
        errors.append('design_date: expected an ISO YYYY-MM-DD date')

    p = obj(d.get('pilot'), 'pilot', 'stage parent_count independent_family_count checkpoint_fractions lr_multipliers weight_decay_multipliers control reuse_verified_control expected_branch_outcomes normalized_parent_work')
    check(p.get('stage') == 'E2', 'pilot.stage: expected E2')
    parents = number(p.get('parent_count'), 'pilot.parent_count', integer=True, strict=True)
    families = number(p.get('independent_family_count'), 'pilot.independent_family_count', integer=True, strict=True, nullable=True)
    if parents is not None and families is not None:
        check(families <= parents, 'pilot.independent_family_count: cannot exceed parents')
    checkpoints = grid(p.get('checkpoint_fractions'), 'pilot.checkpoint_fractions', fraction=True)
    lr = grid(p.get('lr_multipliers'), 'pilot.lr_multipliers')
    wd = grid(p.get('weight_decay_multipliers'), 'pilot.weight_decay_multipliers')
    control = p.get('control')
    check(isinstance(control, list) and len(control) == 2 and
          all(type(v) in (int, float) and v == 1 for v in control), 'pilot.control: must be numeric [1, 1]')
    reuse = p.get('reuse_verified_control')
    check(type(reuse) is bool, 'pilot.reuse_verified_control: expected boolean')
    outcomes = number(p.get('expected_branch_outcomes'), 'pilot.expected_branch_outcomes', integer=True, strict=True)
    work = number(p.get('normalized_parent_work'), 'pilot.normalized_parent_work', strict=True)
    if parents is not None and checkpoints and lr and wd:
        actions = len(lr) * len(wd)
        check(lr == [0.5, 1, 2] and wd == [0.5, 1, 2],
              'pilot: schema version 1 requires the full {0.5, 1, 2} x {0.5, 1, 2} grid')
        check(outcomes == parents * len(checkpoints) * actions, 'pilot.expected_branch_outcomes: inconsistent factorial count')
        remainder = sum(Fraction(1) - Fraction(str(f)) for f in checkpoints)
        expected = parents * (1 + (actions - int(reuse is True)) * remainder)
        check(work is not None and Fraction(str(work)) == expected, 'pilot.normalized_parent_work: inconsistent token-work estimate')

    b = obj(d.get('bindings'), 'bindings', 'code_revision model_manifest_sha256 tokenizer_manifest_sha256 dataset_manifest_sha256 runtime_manifest_sha256 baseline_recipe_sha256 parent_lineage_manifest_sha256 split_manifest_sha256 failure_rules_sha256 total_optimizer_updates tokens_per_update')
    integrity = obj(d.get('integrity'), 'integrity', 'cpu_exact_restore_pass sibling_isolation_pass branch_order_invariance_pass scheduler_semantics_pass gpu_restore_tolerance_report_sha256')
    budget = obj(d.get('budget'), 'budget', 'profile_report_sha256 gpu_hour_cap usd_cap estimated_gpu_hours estimated_usd reserve_fraction')
    c = obj(d.get('confirmation'), 'confirmation', 'stage independent_unit primary_estimand primary_comparator total_parent_count total_independent_groups split_group_counts practical_loss_tie_epsilon minimum_practical_effect failure_noninferiority_margin alpha power_target power_analysis_ref inference_plan_sha256 disposition')

    for section, values in [('bindings', b), ('integrity', integrity), ('budget', budget), ('confirmation', c)]:
        for key, value in values.items():
            path = f'{section}.{key}'
            if key.endswith('_sha256') and value is not None:
                check(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None, f'{path}: expected lowercase SHA-256')
            if frozen and value is None:
                errors.append(f'{path}: unresolved; required before freezing')
    if frozen and families is None:
        errors.append('pilot.independent_family_count: unresolved; required before freezing')
    revision = b.get('code_revision')
    if revision is not None:
        check(isinstance(revision, str) and re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', revision) is not None, 'bindings.code_revision: expected a full Git commit hash')
    updates = number(b.get('total_optimizer_updates'), 'bindings.total_optimizer_updates', integer=True, strict=True, nullable=True)
    number(b.get('tokens_per_update'), 'bindings.tokens_per_update', integer=True, strict=True, nullable=True)
    if updates is not None:
        for f in checkpoints:
            check((updates * Fraction(str(f))).denominator == 1, 'bindings.total_optimizer_updates: checkpoint must fall on an optimizer-update boundary')
    for key, value in integrity.items():
        if key.endswith('_pass'):
            check(value is None or type(value) is bool, f'integrity.{key}: expected boolean or null')
            if frozen:
                check(value is True, f'integrity.{key}: must be true before freezing')

    values = {key: number(budget.get(key), f'budget.{key}', strict=True, nullable=True)
              for key in ('gpu_hour_cap', 'usd_cap', 'estimated_gpu_hours', 'estimated_usd')}
    reserve = number(budget.get('reserve_fraction'), 'budget.reserve_fraction', nullable=True)
    if reserve is not None:
        check(reserve < 1, 'budget.reserve_fraction: must be less than 1')
    for estimate, cap in [('estimated_gpu_hours', 'gpu_hour_cap'), ('estimated_usd', 'usd_cap')]:
        if values[estimate] is not None and values[cap] is not None:
            available = Fraction(str(values[cap])) * (1 - Fraction(str(reserve if reserve is not None else 0)))
            check(Fraction(str(values[estimate])) <= available, f'budget.{estimate}: exceeds cap after reserved capacity')

    check(c.get('stage') == 'E3', 'confirmation.stage: expected E3')
    check(c.get('independent_unit') == 'family', 'confirmation.independent_unit: expected family')
    check(c.get('primary_estimand') == 'family_weighted_paired_win_score', 'confirmation.primary_estimand: expected family_weighted_paired_win_score')
    for key in ('primary_comparator', 'power_analysis_ref'):
        text(c.get(key), f'confirmation.{key}', nullable=True)
    check(c.get('disposition') in (None, 'proceed', 'revise', 'stop'), 'confirmation.disposition: expected proceed, revise, stop, or null')
    if frozen:
        check(c.get('disposition') == 'proceed', 'confirmation.disposition: frozen study must explicitly proceed')
    counts = obj(c.get('split_group_counts'), 'confirmation.split_group_counts', 'train development calibration test')
    allocations = [number(counts.get(k), f'confirmation.split_group_counts.{k}', integer=True, strict=True, nullable=True) for k in ('train', 'development', 'calibration', 'test')]
    if frozen:
        check(all(v is not None for v in allocations), 'confirmation.split_group_counts: all independent-group allocations must be frozen')
    total = number(c.get('total_independent_groups'), 'confirmation.total_independent_groups', integer=True, strict=True, nullable=True)
    cp = number(c.get('total_parent_count'), 'confirmation.total_parent_count', integer=True, strict=True, nullable=True)
    if total is not None:
        check(sum(v for v in allocations if v is not None) <= total, 'confirmation.split_group_counts: exceeds total independent groups')
        if all(v is not None for v in allocations):
            check(sum(allocations) == total, 'confirmation.split_group_counts: must account for every independent group')
        if cp is not None:
            check(cp >= total, 'confirmation.total_parent_count: cannot be smaller than independent groups')
    number(c.get('practical_loss_tie_epsilon'), 'confirmation.practical_loss_tie_epsilon', nullable=True)
    effect = number(c.get('minimum_practical_effect'), 'confirmation.minimum_practical_effect', nullable=True)
    if effect is not None:
        check(effect < 0.5, 'confirmation.minimum_practical_effect: excess above 0.5 must be below 0.5')
    margin = number(c.get('failure_noninferiority_margin'), 'confirmation.failure_noninferiority_margin', nullable=True)
    if margin is not None:
        check(margin < 1, 'confirmation.failure_noninferiority_margin: must be below 1')
    for key in ('alpha', 'power_target'):
        value = number(c.get(key), f'confirmation.{key}', strict=True, nullable=key == 'power_target')
        if value is not None:
            check(value < 1, f'confirmation.{key}: must be below 1')
    return errors


def reject_constant(value):
    raise ValueError(f'Non-finite JSON number: {value}')


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', type=Path, default=Path(__file__).resolve().parents[1] / 'protocols/study-template.json')
    parser.add_argument('--require-frozen', action='store_true', help='Reject unresolved full-study preregistration fields; does not authorize execution')
    args = parser.parse_args()
    try:
        data = json.loads(args.path.read_text(), parse_constant=reject_constant, object_pairs_hook=unique_keys)
        errors = validate_protocol(data, args.require_frozen)
    except (OSError, ValueError) as exc:
        print(f'Invalid protocol: {exc}', file=sys.stderr)
        return 1
    if errors:
        print('\n'.join(f'- {error}' for error in errors), file=sys.stderr)
        return 1
    print(f'Valid {data["status"]}: arithmetic and structural checks passed. No training launched or spending authorized.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
