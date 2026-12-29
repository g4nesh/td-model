"""Declare the search cohorts before collecting any candidate metrics."""
from pathlib import Path
import os
import sys

from scripts import scale_kernel as kernel, scale_policy as policy, scale_text as books
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

ROOT = Path('runs/scale-2026-12-29')
# width, independent books, paired search seeds, joint search, warm search seconds
TIERS = {'rates': (320, 6, 2, False, 360), 'bridge': (320, 4, 1, True, 360),
         'large': (1152, 4, 2, True, 1200), 'stress': (2432, 2, 1, True, 3600)}
SOURCES = ('scripts/scale_kernel.py', 'scripts/scale_policy.py', 'scripts/scale_text.py',
           'scripts/scale_controls.py', 'scripts/scale_plan.py')
PRIOR = Path('reports/retrieval-2026-12-29/pair0/freeze.json')
HISTORY = 'runs/retrieval-2026-12-29/pair0/history.json'
WEIGHTS = 'runs/retrieval-2026-12-29/pair0/weights.json'


def contexts(tier):
    width, n, replicas, joint, cap = TIERS[tier]
    result = {}
    for b, book in enumerate(books.CORPORA[:n]):
        for size in books.TRAIN_BYTES:
            for rep in range(replicas):
                key = f"{tier}-{book}-{size//1000}k-{rep}"
                result[key] = dict(key=key, tier=tier, dataset=book, seed=910000+2*b+rep,
                                   deploy_seed=920000+2*b+rep, train_bytes=size, width=width,
                                   parameters=kernel.parameters(width), gpu=(b+rep+size//180000)%2,
                                   configs=policy.configs(joint, b % 3), cap=cap, reserve=cap/4)
    return result


def recipe(c, i, deploy=False):
    p = c['configs'][i]
    return dict(run_id=f"{c['key']}-{'d' if deploy else 's'}{i:02d}",
                architecture='causal_mixer', schedule='cosine', dataset=c['dataset'],
                seed=c['deploy_seed' if deploy else 'seed'], steps=policy.FULL//(64*p['batch']),
                parameters=c['parameters'], width=c['width'], train_bytes=c['train_bytes'], **p)


def check_sources():
    prior = read(PRIOR)
    for k, sha in prior['sha256'].items():
        if k.endswith('.py'):
            check(file_sha(k) == sha, 'Prior source drift: '+k)
    check(file_sha(HISTORY) == prior['history'], 'Changed historical predictors')
    policy.frozen.build(read(HISTORY))
    return {path: file_sha(path) for path in SOURCES}


def preflight(gpu):
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == str(gpu), 'Wrong GPU')
    sources = check_sources()
    path = ROOT/'profile'/str(gpu)
    path.mkdir(parents=True, exist_ok=True)
    for width in (320, 1152, 2432):
        for j, (wd, batch, optimizer) in enumerate(policy.JOBS):
            row = dict(width=width, steps=policy.FULL//(batch*64), batch=batch, optimizer=optimizer,
                       wd=wd, lr=.00062, schedule='cosine')
            dest = path/f'{width}-{j}.json'
            if not dest.exists():
                receipt = kernel.preflight(row)
                write_json(dest,dict(row=row,sources=sources,**receipt))
            r = read(dest)
            check(r['status'] == 'passed' and r['row'] == row and r['sources'] == sources and
                  r['runtime']['gpu'] == str(gpu) and r['rtol'] == r['atol'] == 0, 'Invalid restoration')
            print(gpu, width, j, r['projected_fit_s'], r['profile_validation'], flush=True)


if __name__ == '__main__':
    preflight(int(sys.argv[1]))
