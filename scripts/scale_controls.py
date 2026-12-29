"""Search controls for a twelve-recipe menu with six full fits of target work.

Only observe(index, percent) may reveal a validation loss. Percent is cumulative
progress on the candidate's original schedule. The caller records the cost of
each increment, including discarded trials, and handles deployment separately.
All methods choose by validation at 100%, breaking ties by lower menu index.

The Hyperband control uses three disjoint, equal-work brackets. As in successive
halving, the reduction factor is two and promotions resume the same trajectory.
The first bracket costs 4*.25 + 2*.25 + 1*.50 = 2. The second costs 3*.50 +
1*.50 = 2, rounding the survivor count down. Two full trials consume the
remaining budget. This finite-menu adaptation sizes the last bracket by actual
incremental work, rather than charging the prefix again at each promotion.
"""
from __future__ import annotations

import math
import random

import numpy as np


CONTROLS = ("successive_halving", "hyperband", "gp_ei", "random")


def _distances(configs):
    """Range-scaled log rate, linear decay, log batch, and optimizer mismatch."""
    values = np.array([[c["lr"], c["wd"], c["batch"]] for c in configs], dtype=float)
    if (not np.isfinite(values).all() or (values[:, (0, 2)] <= 0).any()
            or (values[:, 1] < 0).any()):
        raise ValueError("Expected positive rates/batches and nonnegative weight decay")
    values[:, (0, 2)] = np.log(values[:, (0, 2)])
    span = np.ptp(values, axis=0)
    values = (values - values.min(axis=0)) / np.where(span > 0., span, 1.)
    optimizers = [c["optimizer"] for c in configs]
    mismatch = np.not_equal.outer(optimizers, optimizers)
    return ((values[:, None] - values[None, :]) ** 2).sum(axis=2) + mismatch


def _expected_improvement(delta, sigma):
    """E[max(incumbent - Y, 0)] where delta = incumbent - E[Y]."""
    if sigma == 0:
        return max(0., delta)
    z = delta / sigma
    cdf = 0.5 * math.erfc(-z / math.sqrt(2.))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2. * math.pi)
    return max(0., delta * cdf + sigma * pdf)


def _bayes(d2, first, observe):
    """Seeded farthest-first triple, then three sequential GP-EI acquisitions.

    The GP uses standardized completed losses, a unit-variance squared exponential
    kernel with length scale 0.6, and diagonal variance 1e-6. These are fixed
    before any observations. No hyperparameters are tuned on held-out books.
    """
    kernel = np.exp(-0.5 * d2 / 0.6**2)
    used = [first]
    remaining = [i for i in range(len(d2)) if i != first]
    for _ in range(2):
        i = max(remaining, key=lambda j: d2[j, used].min())
        used.append(i)
        remaining.remove(i)
    losses = [observe(i, 100) for i in used]
    for _ in range(3):
        y = np.asarray(losses)
        z = (y - y.mean()) / max(float(y.std()), 1e-12)
        cov = kernel[np.ix_(used, used)] + 1e-6 * np.eye(len(used))
        cross = kernel[np.ix_(used, remaining)]
        weights = np.linalg.solve(cov, cross)
        delta = z.min() - z @ weights
        sigma = np.sqrt(np.maximum(0., 1. - (cross * weights).sum(axis=0)))
        i = remaining.pop(max(range(len(remaining)), key=lambda j: _expected_improvement(
            float(delta[j]), float(sigma[j]))))
        losses.append(observe(i, 100))
        used.append(i)


def _halve(indices, first_pct, observe):
    """Rank only at the current rung and carry forward the top half."""
    pool = list(indices)
    pct = first_pct
    while pct < 100:
        ranked = sorted((observe(i, pct), i) for i in pool)
        pool = [i for _, i in ranked[:len(pool) // 2]]
        pct *= 2
    for i in pool:
        observe(i, 100)


def choose(name, configs, observe, seed=0):
    """Return a menu index using only the validation observations purchased here."""
    if name not in CONTROLS or len(configs) != 12:
        raise ValueError("Expected a supported policy and exactly twelve configurations")
    order = list(range(12))
    random.Random(seed).shuffle(order)
    progress, final = {}, {}

    def request(index, pct):
        previous = progress.get(index, 0)
        if (not previous < pct <= 100 or sum(progress.values()) + pct - previous > 600):
            raise ValueError("Invalid promotion or training budget exceeded")
        loss = float(observe(index, pct))
        if not math.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        progress[index] = pct
        if pct == 100:
            final[index] = loss
        return loss

    if name == "successive_halving":
        _halve(order, 25, request)
    elif name == "hyperband":
        _halve(order[:4], 25, request)
        _halve(order[4:7], 50, request)
        _halve(order[7:9], 100, request)
    elif name == "gp_ei":
        _bayes(_distances(configs), order[0], request)
    else:
        for i in order[:6]:
            request(i, 100)
    if sum(progress.values()) != 600 or not final:
        raise ValueError("Incomplete search")
    return min(final, key=lambda i: (final[i], i))
