"""Predict the validation loss paid for eliminating each finalist at 60%.

For finalists A and B, dropping A costs max(V_B - V_A, 0) at the final
validation measurement. Keep the finalist whose elimination would cost
more. These are within-pair costs, independent of any other finished runs.
All fits use only the previous two search banks. Inference needs only the
JSON artifact, two purchased prefixes and NumPy.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np


METHODS = ('cost_ridge', 'cost_residual', 'cost_knn', 'cost_kernel',
           'cost_shrink', 'cost_plan', 'cost_ensemble')
PRIMARY = 'cost_ensemble'
VERSION = 'elimination-60-v1'
_STATIC = ('train_bytes', 'width', 'batch', 'steps', 'optimizer', 'wd')
_FIELDS = (*_STATIC, 'lr')
_HISTORY = {
    'scale-2026-12-29': 'bd834475ea8b7b96bed016fb22abede1de9500ef3a7ceaa3be03e1a4f16ec481',
    'factor-2026-12-29': 'c8c7fc8a5a7ff9ae5463e3eefbe6f40b213c1547c180954c013475299c262f8c',
}
_MANIFEST = Path('catalog/artifact_snapshots/scale-search-2026-12-29.files.json')
_MANIFEST_SHA = 'bce651b132912640c9e0ecec31ba2d6f71d954d0b56e827838cd8216c656daf3'
_PLAN = 7


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _load(path, digest):
    raw = path.read_bytes()
    _check(sha256(raw).hexdigest() == digest, f'Historical record changed: {path}')
    return json.loads(raw)


def _groups():
    """Read only predeclared search fits. No deployment outcomes or test text."""
    hashes = {r['path']: r['sha256'] for r in _load(_MANIFEST, _MANIFEST_SHA)['files']}
    for tag, digest in _HISTORY.items():
        folder = Path('runs')/tag
        plan = _load(folder/'freeze.json', digest)
        for key, c in sorted(plan['items'].items()):
            for j in range(0, len(c['configs']), 4):
                group = []
                for i in range(j, j+4):
                    ident = f'{key}-s{i:02d}'
                    path = folder/'curves'/(ident+'.json')
                    d = _load(path, hashes[path.as_posix()])
                    row = d['row']
                    _check(d['binding'] == digest and d['status'] == 'completed' and
                           row['run_id'] == ident and d['targets'] == 3276800 and
                           d['grid'] == [row['steps']*k//20 for k in range(21)] and
                           all(row[k] == c[k] for k in ('dataset','seed','train_bytes','width')) and
                           all(row[k] == v for k,v in c['configs'][i].items()) and
                           len(d['train']) == len(d['validation']) == 21, 'Historical fit mismatch')
                    # Match the precision visible to the selection policies.
                    sample = {k: row[k] for k in _FIELDS}
                    for k in ('train','validation'):
                        sample[k] = [round(x, 5) for x in d[k][:13]]
                    group.append((sample, d['validation'][-1]))
                yield c['dataset'], group


def _features(row):
    _check(all(k in row for k in (*_FIELDS, 'train', 'validation')), 'Incomplete prefix')
    _check(row['optimizer'] in ('adam', 'adamw') and
           all(math.isfinite(row[k]) and row[k] > 0 for k in
               ('lr', 'steps', 'batch', 'width', 'train_bytes')) and
           0 <= row['wd'] < math.inf, 'Bad recipe')
    t, v = (np.asarray(row[k], dtype=float) for k in ('train','validation'))
    _check(t.shape == v.shape == (13,) and np.isfinite([t,v]).all() and
           min(t.min(), v.min()) >= 0, 'Expected exactly 13 finite losses through 60%')
    gap = v - t
    # The first seven values form the plan-only control.
    return np.array([
        math.log(row['lr'] * 1000), math.log(row['steps'] * row['batch'] * 64 / row['train_bytes']),
        math.log(row['width']), math.log(row['batch']), float(row['optimizer']=='adamw'),
        math.log1p(10000 * row['wd']), row['lr'] * row['steps'] * row['wd'],
        t[12], v[12], gap[12], gap[8], gap[12]-gap[8], v[8]-v[4],
        v[12]-v[8], v[12]-v[10], v[12]-v[4:13].min(), t[12]-t[8],
    ])


def _design(x):
    """Degree-two ridge features, including interactions between plan and curves."""
    a,b = np.triu_indices(x.shape[1])
    return np.column_stack((x, x[:,a] * x[:,b]))


def _drop(d):
    """d is higher-rate loss minus lower-rate loss. Columns index dropped candidate."""
    return np.maximum(np.stack([d, -d], axis=-1), 0.)


def _ridge(x, y, weights):
    weighted = x.T * weights
    return np.linalg.solve(weighted @ x + 5.0*np.eye(x.shape[1]), weighted @ y)


def _fit(groups):
    pairs, x, losses, books = [], [], [], []
    for book, group in groups:
        _check(len(group)==4, 'Incomplete historical group')
        start = len(x)
        for r, loss in sorted(group, key=lambda item: item[0]['lr']):
            _check(all(r[k] == group[0][0][k] for k in _STATIC) and
                   math.isfinite(loss) and loss >= 0, 'Invalid historical pair')
            books.append(book)
            x.append(_features(r))
            losses.append(loss)
        pairs.extend(combinations(range(start, start+4), 2))
    counts = Counter(books)
    weights = np.array([len(books)/len(counts)/counts[b] for b in books])
    features = np.asarray(x)
    final = np.asarray(losses)
    residual = final - features[:,8]
    center, scale = features.mean(0), features.std(0).clip(min=1e-6)
    z = (features-center) / scale
    lo, hi = np.asarray(pairs).T
    phi = _design(z)
    delta = phi[hi]-phi[lo]
    # Two one-sided penalties, each a separate column. Canonical LR order
    # lets both columns use a shared intercept and shared recipe features.
    joint = np.column_stack((np.ones(len(lo)), z[lo], z[hi], delta))
    ridge = _ridge(joint, _drop(final[hi]-final[lo]), weights[lo])
    future = _ridge(delta, residual[hi]-residual[lo], weights[lo])
    static = _design(z[:, :_PLAN])
    plan = _ridge(static[hi]-static[lo], final[hi]-final[lo], weights[lo])
    # Smooth a candidate's remaining validation change with kernel ridge.
    norm = (z*z).sum(axis=1)
    dist = norm[:,None]+norm[None,:]-2*z @ z.T
    kernel = np.exp(-dist/z.shape[1])
    alpha = np.linalg.solve(kernel+np.diag(.02/weights), residual)
    arrays = dict(center=center, scale=scale, z=z, costs=_drop(final[hi]-final[lo]),
                  weights=weights, lo=lo, hi=hi, ridge=ridge, future=future, plan=plan, alpha=alpha)
    return dict(version=VERSION, book_counts=dict(sorted(counts.items())),
                **{k:v.round(10).tolist() for k,v in arrays.items()})


def train():
    """Fit the frozen JSON artifact using 880 historical fits on eight works."""
    groups = list(_groups())
    _check(len(groups)==220 and len({b for b,_ in groups})==8, 'Incomplete source history')
    return dict(_fit(groups), source_manifest=_MANIFEST_SHA, freezes=dict(_HISTORY))


def predict(model, pair):
    """Return nonnegative drop costs in the caller's order for every variant."""
    _check(model['version']==VERSION and len(pair)==2, 'Wrong version or pair length')
    raw = np.stack([_features(r) for r in pair])
    _check(all(pair[0][k] == pair[1][k] for k in _STATIC) and
           pair[0]['lr'] != pair[1]['lr'], 'Expected distinct rates under one recipe')
    reverse = pair[0]['lr'] > pair[1]['lr']
    if reverse:
        raw = raw[::-1]
    z = (raw-model['center'])/model['scale']
    prefix = raw[1,8]-raw[0,8]
    phi = _design(z)
    delta = phi[1]-phi[0]
    joint = np.concatenate(([1.], z[0], z[1], delta))
    direct = np.maximum(joint @ model['ridge'], 0.)
    future = prefix + delta @ model['future']
    static = _design(z[:, :_PLAN])
    plan = (static[1]-static[0]) @ model['plan']
    # Distance to candidate prefixes, then to matched pairs from one group.
    bank = np.asarray(model['z'])
    dist = np.mean((z[:,None,:]-bank)**2, axis=2)
    lo, hi = np.asarray(model['lo']), np.asarray(model['hi'])
    pair_dist = (dist[0,lo] + dist[1,hi]).round(12)
    close = np.argsort(pair_dist, kind='stable')[:12]
    weights = np.asarray(model['weights'])[lo[close]]/(pair_dist[close]+.02)
    local = np.average(np.asarray(model['costs'])[close], weights=weights, axis=0)
    residual = np.exp(-dist) @ model['alpha']
    kernel = prefix + residual[1]-residual[0]
    costs = dict(cost_ridge=direct, cost_residual=_drop(future), cost_knn=local,
                 cost_kernel=_drop(kernel), cost_shrink=_drop((kernel+prefix)/2),
                 cost_plan=_drop(plan))
    costs[PRIMARY] = .5*costs['cost_kernel'] + .25*costs['cost_residual'] + .25*local
    _check(all(np.isfinite(v).all() for v in costs.values()), 'Nonfinite estimate')
    return {k: (v[::-1] if reverse else v).round(8).tolist() for k,v in costs.items()}


def development():
    """Leave a whole historical work out of preprocessing and fitting.

    This checks all six rate pairs in each panel, a broader distribution
    than pairs retained by the first gate. Pairs are correlated. Report
    work means and the equal-work average purely as development evidence.
    """
    groups = list(_groups())
    results = {}
    for book in sorted({b for b,_ in groups}):
        model = _fit([(b,g) for b,g in groups if b != book])
        rows = {name: [] for name in (*METHODS, 'current')}
        for b, group in groups:
            if b != book:
                continue
            for pair in combinations(sorted(group, key=lambda item: item[0]['lr']), 2):
                data, final = zip(*pair)
                costs = predict(model, data)
                costs['current'] = _drop(data[1]['validation'][-1]-data[0]['validation'][-1])
                truth = _drop(final[1]-final[0])
                for name, values in costs.items():
                    keep = int(values[1] > values[0])
                    rows[name].append((final[keep]-min(final), float(np.mean(abs(values-truth)))))
        results[book] = {name: dict(pairs=len(v), mean_regret=fmean(a for a,_ in v),
                                    cost_mae=fmean(b for _,b in v))
                         for name,v in rows.items()}
    mean = {name:{metric:fmean(work[name][metric] for work in results.values())
                  for metric in ('mean_regret','cost_mae')} for name in (*METHODS,'current')}
    return dict(by_work=results, work_average=mean)


if __name__ == '__main__':
    print(json.dumps(development(), sort_keys=True, indent=2))
