"""Locate mistakes within fixed four-rate panels using only final validation.

This secondary diagnostic reads every full curve after selection. It cannot
change a decision or charge. The groups in the factorial cohort use the
three fixed bundles only, so the gate always receives the same candidates.
"""
from __future__ import annotations

import argparse
import json
from statistics import fmean

from scripts import scale_report as report
from scripts.scale_plan import read, check

FIXED = ('reuse_32', 'two_low', 'early', 'blend50', 'qwen', 'qwen_both', 'blend_both')
FACTOR = ('fixed_reuse_32', 'fixed_blend50', 'fixed_qwen')


def assess(validation, seen):
    """Account ties as retaining a winner if any minimum remains."""
    check(len(validation) == 4 and sorted(seen) in ([0, 0, 100, 100], [20, 20, 60, 100]),
          'Unexpected gate allocation')
    original = min(validation)
    pair = min(x for x, p in zip(validation, seen) if p >= 60)
    final = min(x for x, p in zip(validation, seen) if p == 100)
    return dict(pair_hit=int(pair == original), final_hit=int(final == original),
                gate1_regret=pair-original, gate2_regret=final-pair,
                panel_regret=final-original)


def panels(module):
    module.audit()
    factor = module == report.factor
    root = module.ROOT
    ids = module.policy.FIXED if factor else range(3)
    for key, context in module.ITEMS.items():
        acts = read(root/'actions'/(key+'.json'))
        for panel in ids:
            positions = range(4*panel, 4*panel+4)
            val = [read(root/'curves'/f'{key}-s{i:02d}.json')['validation'][-1] for i in positions]
            for name in FACTOR if factor else FIXED:
                seen = [acts[name]['seen'][i] for i in positions]
                yield dict(key=key, tier=context['tier'], dataset=context['dataset'],
                           train_bytes=context['train_bytes'], panel=panel, policy=name,
                           **assess(val, seen))


def summaries(rows):
    result = {}
    for tier in report.TIERS:
        names = FACTOR if tier == 'factor' else FIXED
        result[tier] = {}
        for size in ('all', '60000', '180000'):
            subset = [r for r in rows if r['tier'] == tier and
                      (size == 'all' or str(r['train_bytes']) == size)]
            tab = result[tier][size] = {}
            for name in names:
                records = [r for r in subset if r['policy'] == name]
                n = len(records)
                pair = sum(r['pair_hit'] for r in records)
                final = sum(r['final_hit'] for r in records)
                check(n > 0 and 0 <= final <= pair <= n, 'Incomplete panel')
                tab[name] = dict(panels=n, pair_hits=pair, full_hits=final,
                                 lost_at_pair=n-pair, lost_at_60=pair-final,
                                 **{k:fmean(r[k] for r in records) for k in
                                    ('gate1_regret','gate2_regret','panel_regret')})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    rows = [r for m in (report.scale, report.factor) for r in panels(m)]
    check(len(rows) == 52*3*len(FIXED) + 8*3*len(FACTOR), 'Missing panels')
    outputs = {'panels.csv': report.ledger(rows),
               'gates.json': json.dumps(summaries(rows), indent=2, sort_keys=True)+'\n'}
    for filename, contents in outputs.items():
        path = report.OUT/filename
        if args.write and not path.exists():
            path.write_text(contents)
        check(path.read_text() == contents, f'Gate diagnostic mismatch for {filename}')
    print('Checked 156 fixed novel panels and 24 fixed nonfiction panels')


if __name__ == '__main__':
    main()
