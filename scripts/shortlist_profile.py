"""Profile the four GPU workload types before unlocking any new search."""
from pathlib import Path
import os
import sys

from scripts import shortlist_fit as fit, regret_policy as prior
from scripts.scale_plan import check, file_sha, write_json, read

ROOT = Path('runs/shortlist-2026-12-30')
CODE = ('scripts/shortlist_fit.py', 'scripts/shortlist_profile.py', 'scripts/agent_train.py',
        'scripts/retrieval_fast.py', 'scripts/scale_kernel.py', 'scripts/regret_policy.py',
        'tdmodel/branching.py', 'configs/branch_smoke.json', 'tdmodel/transfer_engine.py')


def spec():
    for j, (wd, batch, opt) in enumerate(prior.BUNDLES):
        yield j, dict(width=320 if not j else 1152, steps=prior.FULL//(batch*64),
                      batch=batch, optimizer=opt, lr=.00062, wd=wd, schedule='cosine')


def run(gpu):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == str(gpu), 'Device mismatch')
    for j, row in spec():
        p = ROOT/'profile'/str(gpu)/f'{j}.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            write_json(p, dict(row=row, sources={k:file_sha(k) for k in CODE}, **fit.preflight(row)))
        r = read(p)
        print(gpu, j, r['status'], r['projected_fit_s'], r['profile_validation'], flush=True)


def verify():
    hashes = {}
    for j, row in spec():
        ref = None
        for gpu in (0, 1):
            p = ROOT/'profile'/str(gpu)/f'{j}.json'
            r = read(p)
            check(r['row'] == row and r['status'] == 'passed' and r['runtime']['gpu'] == str(gpu)
                  and r['sources'] == {k:file_sha(k) for k in CODE} and r['rtol'] == r['atol'] == 0
                  and 0 < r['profile_validation'] < 5.55 and 0 < r['projected_fit_s'] < 40
                  and len(set(r['live_digests'])) == 6, 'Bad preflight')
            check(ref is None or ref == r['profile_validation'], 'Unequal development losses')
            ref = r['profile_validation']
            hashes[str(p)] = file_sha(p)
    return hashes


if __name__ == '__main__':
    run(int(sys.argv[1]))
