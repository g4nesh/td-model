"""Validation-only replay after observing 60% gate failures.

Keep the same first gate and paid prefixes. On the heavily reused texts
finish the lower-rate survivor in place of the current validation leader.
No new deployments or Qwen proposals. No adaptive history is replayed.
"""
from __future__ import annotations

import argparse
from statistics import fmean

from scripts import scale_report as r
from scripts.scale_plan import read, check


def compare(cfg, seen, losses):
    check(sorted(seen) == [20, 20, 60, 100] and len(cfg) == len(losses) == 4, 'Bad allocation')
    old = seen.index(100)
    new = min((j for j, v in enumerate(seen) if v >= 60), key=lambda j: cfg[j]['lr'])
    best = min(losses)
    return dict(old=old, new=new, old_hit=int(losses[old] == best),
                new_hit=int(losses[new] == best), changed=int(old != new),
                old_regret=losses[old]-best, new_regret=losses[new]-best)


def collect(module):
    module.audit()
    factor = module == r.factor
    groups = module.policy.FIXED if factor else range(3)
    for key, c in module.ITEMS.items():
        if c['train_bytes'] != 60000:
            continue
        a = read(module.ROOT/'actions'/f'{key}.json')['fixed_blend50' if factor else 'blend50']
        for group in groups:
            start = 4*group
            loss = [read(module.ROOT/'curves'/f'{key}-s{i:02d}.json')['validation'][-1]
                    for i in range(start, start+4)]
            pair = slice(start, start+4)
            yield dict(tier=c['tier'], key=key, group=group,
                       **compare(c['configs'][pair], a['seen'][pair], loss))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    rows = [row for m in (r.scale, r.factor) for row in collect(m)]
    dest = r.OUT/'posthoc-validation.csv'
    text = r.ledger(rows)
    check(len(rows) == 90, 'Missing group')
    if ap.parse_args().write and not dest.exists():
        dest.write_text(text)
    check(dest.read_text() == text, 'Replay changed')
    for tier in r.TIERS:
        items = [row for row in rows if row['tier'] == tier]
        print(tier, len(items), 'groups', *(sum(row[k] for row in items)
              for k in ('old_hit', 'new_hit', 'changed')),
              *(fmean(row[k] for row in items) for k in ('old_regret', 'new_regret')))


if __name__ == '__main__':
    main()
