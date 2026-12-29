"""Rebuild the paper's diagnostic examples from locked validation panel records."""
import argparse
from collections import Counter
from scripts import scale_report as r
from scripts.scale_plan import read, check


def source_rows(module):
    fixed = module == r.factor
    groups = module.policy.FIXED if fixed else range(3)
    for key, c in module.ITEMS.items():
        a = read(module.ROOT/'actions'/f'{key}.json')
        for panel in groups:
            for j in range(4):
                i = 4*panel+j
                path = module.ROOT/'curves'/f'{key}-s{i:02d}.json'
                v = read(path)['validation']
                yield dict(key=key, group=panel, index=i, rank=j+1, lr=c['configs'][i]['lr'],
                           val20=v[4], val60=v[12], final=v[20], **{
                               n:a[('fixed_' if fixed else '')+n]['seen'][i]
                               for n in ('reuse_32', 'blend50', 'qwen')})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', action='store_true')
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    dest = r.OUT/'examples.csv'
    if args.raw or args.write:
        text = r.ledger([x for mod in (r.scale,r.factor) for x in source_rows(mod)])
        if args.write and not dest.exists():
            dest.write_text(text)
        check(dest.read_text() == text, 'Examples differ from raw records')
    import csv
    with dest.open() as f:
        data = list(csv.DictReader(f))
    rows = {(x['key'],int(x['index'])):x for x in data}
    check(len(data) == len(rows) == 720, 'Incomplete examples')
    winners = Counter()
    decisions = r.parse(r.OUT/'decisions.csv')
    for mod in (r.scale, r.factor):
        fixed = mod == r.factor
        for key,c in mod.ITEMS.items():
            for g in mod.policy.FIXED if fixed else range(3):
                panel = [rows[key,4*g+i] for i in range(4)]
                for i, x in enumerate(panel):
                    check(int(x['group']) == g and int(x['rank']) == i+1 and
                          float(x['lr']) == c['configs'][4*g+i]['lr'], 'Changed panel')
                best = min(panel,key=lambda x:float(x['final']))
                winners[c['tier'],c['train_bytes'],int(best['rank'])] += 1
                for n in ('reuse_32','blend50','qwen'):
                    paid = [int(x[n]) for x in panel]
                    check(sorted(paid) == ([0,0,100,100] if n=='reuse_32' else [20,20,60,100]),
                          'Changed gate')
            for n in ('reuse_32','blend50','qwen'):
                paid = [x for (k,i),x in rows.items() if k==key and x[n]=='100']
                chosen = min(paid,key=lambda x:(float(x['final']),int(x['index'])))
                policy = ('fixed_' if fixed else '')+n
                decision, = [x for x in decisions if x['key']==key and x['policy']==policy]
                check(decision['choice']==int(chosen['index']) and
                      decision['validation']==float(chosen['final']), 'Changed selection')
    for tier in ('rates','factor'):
        for size in (60000,180000):
            print(tier,size,'winners from lowest through highest rate',
                  [winners[tier,size,i] for i in range(1,5)])
    for i in (1,2):
        print(rows['stress-littlewomen-60k-0',i])


if __name__ == '__main__':
    main()
