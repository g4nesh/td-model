"""Write or check the preprint's six-fit rows directly against decisions.csv."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from scripts import scale_report as report
from scripts.scale_plan import check, read, file_sha

PAPER = Path('paper/main.tex')
TITLES = {
    'reuse_32': r'\textbf{Six-fit rule}', 'blend50': r'\textbf{Frozen hybrid}',
    'qwen': 'Qwen ranking', 'qwen_direct': 'Qwen direct',
    'qwen_both': 'Qwen both gates', 'grid': 'Original grid',
    'balanced_grid': 'Balanced grid', 'two_low': 'Always low',
    'early': 'Early validation', 'successive_halving': 'Successive halving',
    'hyperband': 'Hyperband variant', 'gp_ei': 'GP with EI', 'random': 'Random',
    'fixed_reuse_32': 'Fixed bundles, rule', 'fixed_blend50': 'Fixed bundles, hybrid',
    'fixed_qwen': 'Fixed bundles, Qwen'
}
NOVELS = list(TITLES)[:13]
COSTS = ['reuse_32', 'blend50', 'qwen', 'qwen_direct', 'balanced_grid', 'gp_ei']
ADAPTIVE = [*COSTS, 'fixed_reuse_32', 'fixed_blend50', 'fixed_qwen']


def render(summary):
    def mean(t, name, size='all'):
        return summary['tiers'][t][size][name]['mean']

    def line(group, name, entries):
        return ' & '.join([TITLES[name], *entries]) + r' \\ % scale:' + group + ':' + name

    loss = []
    for name in NOVELS:
        cells = [f"{mean(t, name)['test']:.5f}" for t in report.TIERS[:-1]]
        loss.append(line('novels', name, cells))
    cost = []
    for name in COSTS:
        cells = []
        for tier in ('rates', 'large', 'stress'):
            stats = mean(tier, name)
            cells.extend([f"{stats['tokens']:,.0f}", f"{stats['usd']:.4f}"])
        cost.append(line('costs', name, cells))
    cross = []
    for name in ADAPTIVE:
        stats = mean('factor', name)
        cells = [f"{mean('factor', name, size)['test']:.5f}" for size in ('60000', '180000', 'all')]
        cells.extend([f"{stats['tokens']:,.0f}", f"{stats['usd']:.4f}"])
        cross.append(line('adaptive', name, cells))
    # Scale each comparator separately. Print signed differences beside every bar.
    values = summary['tiers']['rates']['all']['reuse_32']['contrasts']
    pairs = [values[n]['by_book'] for n in ('qwen_direct', 'gp_ei')]
    paired = []
    for j, name in enumerate(report.scale.books.CORPORA):
        cells = [str(6-j), report.scale.books.TITLES[name]]
        for comp in pairs:
            d = comp[name]
            denom = max(abs(x) for x in comp.values()) or 1
            cells.extend([f"{d:+.5f}", f"{(.78)*d/denom:.6f}"])
        paired.append('/'.join(cells))
    return dict(paired=',\n'.join(paired), novels='\n'.join(loss), costs='\n'.join(cost), adaptive='\n'.join(cross))


def update(tex, tables):
    for section, data in tables.items():
        start = '% begin six-fit ' + section + '\n'
        end = '% end six-fit ' + section + '\n'
        check(tex.count(start) == tex.count(end) == 1, 'Missing or duplicate table markers')
        before, rest = tex.split(start)
        check(end in rest, 'Misordered table markers')
        tex = before + start + data + '\n' + end + rest.split(end)[1]
    return tex


def sensitivity(rows, tier, first, second):
    """Remove one paired search at a time, preserving all observations in the paper."""
    def losses(policy):
        return {r['key']: r['test'] for r in rows
                if r['tier'] == tier and r['policy'] == policy}

    a, b = losses(first), losses(second)
    check(a.keys() == b.keys() and len(a) > 1, 'Missing paired search')
    differences = {k: a[k] - b[k] for k in a}
    best = min(differences, key=differences.get)
    omitted = fmean(v for k, v in differences.items() if k != best)
    return best, fmean(differences.values()), omitted


def check_prose(text, s, rows):
    """Check rounded contrasts where subtracting printed means would mislead."""
    tail = text.split(r'\section{Six fits on fresh books and wider models}')[-1]
    for tier, comparator in (('rates', 'gp_ei'), ('large', 'qwen_direct'),
                             ('stress', 'qwen_direct')):
        key, full, omitted = sensitivity(rows, tier, 'reuse_32', comparator)
        print(f'{tier} vs {comparator}: {full:+.8f}, omitting {key}: {omitted:+.8f}')
        for d in (full, omitted):
            check(f'{abs(d):.5f}' in tail, 'Paper sensitivity differs')
    for size in ('all', '60000', '180000'):
        delta = s['tiers']['rates'][size]['reuse_32']['contrasts']['qwen_direct']['delta']
        check(f'{delta:.5f}' in tail, 'Rate contrast differs')
    factor = s['tiers']['factor']['all']
    hybrid = factor['blend50']['mean']
    for other in ('qwen', 'qwen_direct'):
        ref = factor[other]['mean']
        check(f"{abs(hybrid['test']-ref['test']):.5f}" in tail, 'Nonfiction loss differs')
        for k in ('tokens', 'usd'):
            pct = abs(100 * (hybrid[k] / ref[k] - 1))
            check(f'{pct:.1f}' + r'\%' in tail, 'Nonfiction cost or token change differs')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    dest = report.OUT/'decisions.csv'
    rows = report.parse(dest)
    s = report.analyze(rows)
    s['ledger_sha256'] = file_sha(dest)
    check(s == read(report.OUT/'summary.json'), 'Summary mismatch')
    tables = render(s)
    text = PAPER.read_text()
    new = update(text, tables)
    if args.write:
        PAPER.write_text(new)
    check(PAPER.read_text() == new, 'Paper and report differ')
    check_prose(new, s, rows)
    print('Verified 28 table rows and six paired book comparisons')


if __name__ == '__main__':
    main()
