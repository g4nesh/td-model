"""Write or check the preprint's six-fit rows directly against decisions.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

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
    return dict(novels='\n'.join(loss), costs='\n'.join(cost), adaptive='\n'.join(cross))


def update(tex, tables):
    for section, data in tables.items():
        start = '% begin six-fit ' + section + '\n'
        end = '% end six-fit ' + section + '\n'
        check(tex.count(start) == tex.count(end) == 1, 'Missing or duplicate table markers')
        before, rest = tex.split(start)
        check(end in rest, 'Misordered table markers')
        tex = before + start + data + '\n' + end + rest.split(end)[1]
    return tex


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    dest = report.OUT/'decisions.csv'
    s = report.analyze(report.parse(dest))
    s['ledger_sha256'] = file_sha(dest)
    check(s == read(report.OUT/'summary.json'), 'Summary mismatch')
    tables = render(s)
    text = PAPER.read_text()
    new = update(text, tables)
    if args.write:
        PAPER.write_text(new)
    check(PAPER.read_text() == new, 'Paper and report differ')
    print('Verified', sum(len(x.splitlines()) for x in tables.values()), 'six-fit preprint rows')


if __name__ == '__main__':
    main()
