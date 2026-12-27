"""Four-rate selectors at a single 20% cutoff, fitted on three completed studies.

The regression target is variation *within* matched panels. For squared loss,
centering X and y gives the same objective up to scale as fitting pairwise
differences, before feature clipping. This removes common offsets from
the labels. Absolute loss across books need not be predictable to choose
a useful rate. Scores are for ranking only.

The retrieval policies transfer the shape of a historical four-rate response
by rate order. The hedge policies explicitly minimize the expected loss of
the better of two finishers. Their first entry is the better singleton in
that pair, which can differ from the global best singleton. All policies
are exploratory. Parallel queries on the same panel are correlated.

Inputs are matched byte-LM runs at 512 training targets per update, with
five observations at 0/5/10/15/20%. predict() never opens a file.
"""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from . import gap_forecast

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SOURCES = {
    "gap-match-2026-12-27/plan.json": "4e8f9f3c75e693e346148a51401149f9247ca2eaa19a74deaa6c9e1b9ff0c163",
    "gap-match-2026-12-27/trajectories.json": "2bbae3c61e43db2a73ddd6e2bc9a21d7782a001ef946f1f9f63783510d3284a6",
    "gap-reuse-2026-12-27/plan.json": "0d63fc727307c3c61b1738d3b14368f97499bcc4b74bca810e38cd6b324e9562",
    "gap-reuse-2026-12-27/trajectories.json": "0d04327e6cd5ce5d92bd681f817429e9424a51274f510f90bf10b91e0114ad11",
    "reversal-2026-12-27/plan.json": "01d144e0fad1d3826b3c23ca55c03ec2258d23916476bfdc8fdf20c656cae2bc",
    "reversal-2026-12-27/trajectories.json": "4486f6cbd3597aafb403ce5e4a31f01011991f6b43394ea683b217125c89f366",
}
PAIRS = tuple(combinations(range(4), 2))
FIXED = {f"rp_fixed_{i+1}{j+1}": (i, j) for i, j in PAIRS}

# Each ablation uses the same 80 historical panels. The split model
# separately estimates remaining training gain and remaining gap growth.
# Its gap head omits validation levels and its train head omits gap slopes.
RIDGES = {
    # name: (feature blocks, target, ridge penalty)
    "rp_recipe": ("base recipe", "end", 10.),
    "rp_point": ("base recipe level", "end", 10.),
    "rp_validation": ("base recipe level speed", "end", 10.),
    "rp_paired": ("base recipe level speed gap", "end", 10.),
    "rp_no_reuse": ("base level speed gap", "end", 10.),
    "rp_shape": ("rates contrast speed gap", "end", 10.),
    "rp_shrink": ("base recipe level speed gap", "end", 100.),
    "rp_rank": ("base recipe level speed gap", "rank", 10.),
    "rp_relative": ("base recipe level speed gap", "relative", 10.),
    "rp_gain": ("base recipe level speed gap", "gain", 10.),
    "train": ("base recipe progress", "train", 10.),
    "gap": ("base recipe gap", "growth", 10.),
}
STATIC = (*FIXED, "rp_high", "rp_recipe", "rp_local_recipe", "rp_recipe_hedge")
METHODS = (*FIXED, "rp_high", "rp_log_time", "rp_gap_growth",
           *(key for key in RIDGES if key.startswith("rp_")), "rp_split",
           "rp_local_recipe", "rp_local_curves", "rp_local", "rp_recipe_hedge",
           "rp_local_hedge", "rp_blend", "rp_hedge", "rp_vote")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _history():
    files = {}
    for name, expected in SOURCES.items():
        raw = (REPORTS / name).read_bytes()
        _check(hashlib.sha256(raw).hexdigest() == expected, f"Historical hash mismatch for {name}")
        files[name] = json.loads(raw)
    panels = []
    for study, n in (("gap-match", 32), ("gap-reuse", 16), ("reversal", 32)):
        plan = files[f"{study}-2026-12-27/plan.json"]
        curves = files[f"{study}-2026-12-27/trajectories.json"]
        rows = plan["rows"]
        ids = [i for group in plan["panels"].values() for i in group]
        _check(len(plan["panels"]) == n and len(ids) == len(rows) == n*4 and set(ids) == set(rows),
               "Historical panel coverage")
        for group, members in sorted(plan["panels"].items()):
            # gap-match used two rates crossed with two schedules. Include
            # those contrasts in the ridge but never in positional retrieval.
            panel, targets = {}, {}
            for i in members:
                item = {k: rows[i][k] for k in gap_forecast.INPUT_KEYS - {"train", "validation"}}
                losses = curves[i] if study == "reversal" else {k: curves[k][i] for k in ("train", "validation")}
                for key in ("train", "validation"):
                    values = losses[key]
                    _check(len(values) == 21 and np.isfinite(values).all() and min(values) >= 0,
                           "Invalid historical losses")
                    item[key] = values[:5]
                panel[i] = item
                targets[i] = (losses["validation"][-1], losses["train"][-1])
            order, features = _panel(panel, mixed=(study == "gap-match"))
            features["corpus"] = rows[order[0]]["dataset"]  # Fold assignment only.
            panels.append((group, features, np.array([targets[i] for i in order])))
    return panels


def _panel(panel, *, mixed=False):
    _check(isinstance(panel, dict) and len(panel) == 4, "Expected four candidates")
    for x in panel.values():
        gap_forecast._input(x)
    _check(len({(x["steps"], x["parameters"], x["train_bytes"]) for x in panel.values()}) == 1,
           "Panel must share horizon, parameter count and data size")
    keys = {i: (x["lr"], x["schedule"]) for i, x in panel.items()}
    _check(len(set(keys.values())) == 4 and (mixed or len({s for _, s in keys.values()}) == 1),
           "Expected four distinct rates and a shared schedule")
    order = sorted(keys, key=keys.__getitem__)
    x = [panel[i] for i in order]
    r = np.log([a["lr"] / .0026 for a in x])
    cosine = np.array([a["schedule"] == "cosine" for a in x], dtype=float)
    passes = np.log(512*x[0]["steps"] / x[0]["train_bytes"] / 10)
    size = np.log(x[0]["parameters"] / 400000)
    horizon = np.log(x[0]["steps"] / 3200)
    v = np.array([a["validation"] for a in x], dtype=float)
    t = np.array([a["train"] for a in x], dtype=float)
    g = v - t
    recent = v[:, 2] - v[:, 4]
    growth = g[:, 4] - g[:, 2]
    # Multiplying a panel descriptor by log LR lets a whole panel's
    # learning speed or saturation change its preferred rate.
    blocks = dict(
        base=[r, r*r, cosine, r*cosine, r*horizon, r*size, cosine*horizon],
        rates=[r, r*r, cosine, r*cosine],
        recipe=[r*passes, r*r*passes, r*passes*size, r*passes*horizon],
        level=[v[:, 4], r*(v[:, 4]-2), r*v[:, 4].std()],
        contrast=[v[:, 4], r*_center(v[:, 4]), r*v[:, 4].std()],
        speed=[v[:, 1]-v[:, 2], recent, v[:, 3]-v[:, 4], r*recent, r*recent.mean()],
        gap=[g[:, 4], growth, g[:, 4]-g[:, 3], r*g[:, 4], r*growth, r*g[:, 4].mean()],
        progress=[t[:, 4], t[:, 2]-t[:, 4], r*(t[:, 4]-2)],
    )
    # Fixed Gaussian bandwidths. Query a bank of entire matched panels.
    # The dynamic descriptor uses changes, gaps and rate contrasts, and
    # is invariant to an additive shift in both losses for the entire book.
    static = [passes/.55, size/.18, horizon/.55]
    dynamic = [g[:, 4].mean()/.07, growth.mean()/.07, (g[-1, 4]-g[0, 4])/.04,
               (v[0, 4]-v[-1, 4])/.12, recent[0]/.12, recent[-1]/.12]
    return order, dict(blocks=blocks, static=list(map(float, static)), dynamic=list(map(float, dynamic)),
                       level=v[:, 4], train=t[:, 4], gap=g[:, 4], growth=growth, recent=recent,
                       scale=max(.05, np.mean(abs(recent))), mixed=mixed)


def _center(x):
    return x - x.mean(axis=0)


def _matrix(features, blocks):
    return _center(np.column_stack([z for b in blocks.split() for z in features["blocks"][b]]))


def _target(f, labels, target):
    final, train = labels.T
    if target == "rank":
        return _center(np.sign(final[:, None] - final).sum(axis=1))
    if target == "relative":
        return _center(final) / max(.015, final.std())
    if target == "gain":
        # Normalize remaining improvement by *observed* learning speed.
        return _center(f["level"] - final) / f["scale"]
    if target == "growth":
        return _center(final - train - f["gap"])
    if target == "train":
        return _center(f["train"] - train)
    _check(target == "end", "Unknown training target")
    return _center(final)


def _fit_ridge(panels, blocks, target, alpha):
    x = np.vstack([_matrix(f, blocks) for _, f, _ in panels])
    y = np.concatenate([_target(f, labels, target) for _, f, labels in panels])
    scale = np.maximum(.02, x.std(axis=0))
    x = np.clip(x / scale, -4., 4.)
    beta = np.linalg.solve(x.T @ x + alpha*np.eye(x.shape[1]), x.T @ y)
    return dict(blocks=blocks, target=target, alpha=alpha, scale=scale.tolist(), beta=beta.tolist())


def _fit(panels):
    bank = [dict(group=group, static=f["static"], dynamic=f["dynamic"],
                 loss=_center(labels[:, 0]).tolist())
            for group, f, labels in panels if not f["mixed"]]
    fitted = {key: _fit_ridge(panels, *spec) for key, spec in RIDGES.items()}
    return dict(schema_version=1, methods=list(METHODS), static=list(STATIC),
                training=dict(panels=len(panels), runs=4*len(panels), retrieval_panels=len(bank),
                              groups=[g for g, _, _ in panels], source_sha256=dict(SOURCES),
                              implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              contract_sha256=hashlib.sha256(Path(gap_forecast.__file__).read_bytes()).hexdigest()),
                cutoff=[0, 5, 10, 15, 20], targets_per_step=512, bank=bank, fitted=fitted)


def fit():
    """Fit from six pinned reports and return a JSON-serializable model."""
    return _fit(_history())


def _distances(bank, f, field):
    distance = np.array([a[field] for a in bank]) - f[field]
    return np.sum(distance**2, axis=1)


def _kernel(d2):
    w = np.exp(-.5*(d2 - d2.min()))
    return w/w.sum()


def _order(score):
    _check(np.shape(score) == (4,) and np.isfinite(score).all(), "Invalid panel forecast")
    return sorted(range(4), key=lambda i: (score[i], i))


def _pair(loss, w):
    """Choose a pair together, since two good candidates can fail together."""
    priority = _order(w @ loss)
    keep = min(PAIRS, key=lambda p: (w @ np.min(loss[:, p], axis=1),
                                      sum(priority.index(i) for i in p), p))
    return sorted(priority, key=lambda i: i not in keep)


def _rank(model, f):
    choices = {name: [*pair, *(i for i in range(4) if i not in pair)] for name, pair in FIXED.items()}
    choices["rp_high"] = [3, 2, 1, 0]
    # Two unfitted controls. Extend the last validation gain linearly in
    # log time, or charge one further interval of observed gap growth.
    score = {"rp_log_time": f["level"] - np.log2(5)*f["recent"],
             "rp_gap_growth": f["level"] + f["growth"]}
    for name, (blocks, _, _) in RIDGES.items():
        spec = model["fitted"][name]
        z = np.clip(_matrix(f, blocks) / spec["scale"], -4., 4.)
        score[name] = z @ spec["beta"]
    score["rp_gain"] = _center(f["level"]) - f["scale"]*score["rp_gain"]
    score["rp_split"] = _center(f["level"]) - score.pop("train") + score.pop("gap")

    bank = model["bank"]
    loss = np.array([a["loss"] for a in bank])
    recipe = _distances(bank, f, "static")
    curves = _distances(bank, f, "dynamic")
    local = _kernel(recipe + curves)
    score["rp_local_recipe"] = _kernel(recipe) @ loss
    score["rp_local_curves"] = _kernel(curves) @ loss
    score["rp_local"] = local @ loss
    choices["rp_recipe_hedge"] = _pair(loss, _kernel(recipe))
    choices["rp_local_hedge"] = _pair(loss, local)

    # Split the mass equally between nearby outcomes and three linear
    # scenarios in nats/byte. Both selectors use identical scenarios.
    heads = ("rp_paired", "rp_no_reuse", "rp_split")
    scenarios = np.vstack([loss, *[score[name] for name in heads]])
    weights = np.r_[.5*local, np.full(len(heads), .5/len(heads))]
    score["rp_blend"] = weights @ scenarios
    choices["rp_hedge"] = _pair(scenarios, weights)
    choices.update({name: _order(values) for name, values in score.items()})
    voters = (*heads, "rp_recipe", "rp_rank", "rp_relative", "rp_gain", "rp_local", "rp_local_curves")
    choices["rp_vote"] = _order(np.argsort([choices[name] for name in voters], axis=1).sum(axis=0))
    return choices


def predict(model, panel):
    """Return ordered IDs. Inference never reads files, outcomes or identity features."""
    _check(model.get("schema_version") == 1 and model.get("methods") == list(METHODS)
           and model.get("static") == list(STATIC) and model.get("cutoff") == [0, 5, 10, 15, 20]
           and model.get("targets_per_step") == 512 and len(model.get("bank", [])) == 48
           and set(model.get("fitted", {})) == set(RIDGES)
           and model.get("training", {}).get("source_sha256") == SOURCES, "Unsupported portfolio")
    ids, f = _panel(panel)
    choices = _rank(model, f)
    return {name: [ids[i] for i in choices[name]] for name in METHODS}
