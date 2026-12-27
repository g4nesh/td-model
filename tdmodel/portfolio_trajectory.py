"""Forecast all sixteen future validation losses from a single 20% prefix.

Each call takes one run, independent of the other learning rates in a panel.
The target is the fixed validation probe in nats per byte at 25, 30, ..., 100%.
The bank contains historical training examples only. No dense or test score
enters either fitting or prediction. The observed gap can change sign.

The error bands summarize leave-one-book-out errors on the four development
books. Shared texts, seeds and models limit their interpretation. They have
no guaranteed coverage, especially under a domain or architecture shift.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import gap_forecast, rate_portfolio

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SOURCES = dict(rate_portfolio.SOURCES)
FUTURE_PERCENT = tuple(range(25, 101, 5))
PRIMARY = "traj_blend"
METHODS = (
    "traj_last", "traj_log", "traj_power", "traj_mean_gain",
    "traj_neighbors", "traj_neighbor_gain", "traj_recipe",
    "traj_validation", "traj_paired", "traj_no_reuse", "traj_progress",
    "traj_split", "traj_pca", "traj_shape", "traj_analog",
    "traj_analog_no_reuse", "traj_local_linear", PRIMARY,
)
STATIC = ("traj_neighbors", "traj_recipe")
MEMBERS = ("traj_paired", "traj_no_reuse", "traj_analog", "traj_shape", "traj_local_linear")

BASE = ("rate", "rate2", "size", "duration", "cosine", "rate_duration", "rate_cosine")
REUSE = ("passes", "passes_rate", "passes_size", "passes_duration")
VALIDATION = ("v", "v_early", "v_recent", "v_last", "v_rate", "v_recent2")
GAP = ("gap", "gap_growth", "gap_rate", "gap_v", "gap_growth_rate")
TRAIN = ("t", "t_early", "t_recent", "t_last", "t_rate")
FIELDS = {
    "traj_recipe": BASE + REUSE,
    "traj_validation": BASE + REUSE + VALIDATION,
    "traj_paired": BASE + REUSE + VALIDATION + GAP,
    "traj_no_reuse": BASE + VALIDATION + GAP,
    "traj_progress": BASE + REUSE + VALIDATION + GAP,
    "train": BASE + REUSE + TRAIN,
    "gap": BASE + REUSE + GAP,
}
# Smooth changes in the validation trajectory, the generalization gap
# and the recipe. All scales are fixed before the new experiments.
WIDTHS = dict(rate=.40, size=.32, duration=.38, cosine=.5, passes=.55,
              v_early=.07, v_recent=.12, v_last=.065, gap=.08, gap_growth=.055)


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _features(x):
    gap_forecast._input(x)
    _check(max(x[k] for k in ("parameters", "train_bytes", "steps")) < 2**63,
           "Counts must fit a signed 64-bit integer")
    t, v = x["train"], x["validation"]
    _check(max(*t, *v) <= 1e3, "Loss outside numerical support")
    r = math.log(x["lr"]) - math.log(.0026)
    s = math.log(x["parameters"]/400000)
    h = math.log(x["steps"]/3200)
    p = math.log(512*x["steps"]/x["train_bytes"]/10)
    c = float(x["schedule"] == "cosine")
    g = v[4]-t[4]
    growth = g-(v[2]-t[2])
    return dict(rate=r, rate2=r*r, size=s, duration=h, cosine=c, rate_duration=r*h,
                rate_cosine=r*c, passes=p, passes_rate=p*r, passes_size=p*s,
                passes_duration=p*h, v=v[4], v_early=v[1]-v[2], v_recent=v[2]-v[4],
                v_last=v[3]-v[4], v_rate=(v[4]-2)*r, v_recent2=(v[2]-v[4])**2,
                gap=g, gap_growth=growth, gap_rate=g*r, gap_v=g*(v[4]-2),
                gap_growth_rate=growth*r, t=t[4], t_early=t[1]-t[2],
                t_recent=t[2]-t[4], t_last=t[3]-t[4], t_rate=(t[4]-2)*r)


def _history():
    files = {}
    for name, digest in SOURCES.items():
        raw = (REPORTS / name).read_bytes()
        _check(hashlib.sha256(raw).hexdigest() == digest, f"Historical hash mismatch for {name}")
        files[name] = json.loads(raw)
    history = []
    for study, count in (("gap-match", 128), ("gap-reuse", 64), ("reversal", 128)):
        plan = files[f"{study}-2026-12-27/plan.json"]
        curves = files[f"{study}-2026-12-27/trajectories.json"]
        groups = {i: group for group, ids in plan["panels"].items() for i in ids}
        _check(len(groups) == count and groups.keys() == plan["rows"].keys(), "Historical coverage")
        for i, row in sorted(plan["rows"].items()):
            x = {k: row[k] for k in gap_forecast.INPUT_KEYS - {"train", "validation"}}
            suffix = {}
            for k in ("train", "validation"):
                values = curves[i][k] if study == "reversal" else curves[k][i]
                _check(len(values) == 21 and np.isfinite(values).all() and min(values) >= 0,
                       "Invalid historical trajectory")
                x[k], suffix[k] = values[:5], values[5:]
            history.append(dict(id=i, panel=groups[i], corpus=row["dataset"], features=_features(x),
                                prefix=x["validation"], **suffix))
    return history


def _ridge(rows, fields, y):
    raw = np.array([[r["features"][k] for k in fields] for r in rows])
    mean = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), .03)
    z = np.clip((raw-mean)/scale, -4., 4.)
    x = np.column_stack((np.ones(len(rows)), z))
    penalty = np.diag([0.] + [8.]*len(fields))
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return dict(mean=mean.tolist(), scale=scale.tolist(), beta=beta.tolist())


def _pca(visible, increments):
    # Fit a low-rank joint covariance on historical observations and
    # changes. At prediction time only the prefix block is observed.
    z = np.column_stack((visible, increments))
    center = z.mean(axis=0)
    covariance = np.cov(z, rowvar=False)
    d, u = np.linalg.eigh(covariance)
    cov = (u[:, -6:] * d[-6:]) @ u[:, -6:].T
    n = visible.shape[1]
    beta = np.linalg.solve(cov[:n, :n] + .02**2*np.eye(n), cov[:n, n:])
    return dict(mean=center[:n].tolist(), base=center[n:].tolist(), beta=beta.tolist())


def _clock(f):
    return np.array([f[k]/w for k, w in WIDTHS.items()])


def _speed(f):
    return max(abs(f["t_recent"]), .08)


def _fit(rows):
    v = np.array([r["validation"] for r in rows])
    t = np.array([r["train"] for r in rows])
    features = [r["features"] for r in rows]
    level = np.array([f["v"] for f in features])[:, None]
    delta = v-level
    # Training and gap increments use different design matrices to avoid
    # algebraically reproducing the direct paired regression.
    train = t-np.array([f["t"] for f in features])[:, None]
    targets = {"traj_recipe": v, "train": train, "gap": delta-train,
               "traj_progress": delta / np.array([_speed(f) for f in features])[:, None]}
    regressions = {key: _ridge(rows, fields, targets.get(key, delta)) for key, fields in FIELDS.items()}
    clocks = np.array([_clock(f) for f in features])
    return dict(ridge=regressions, pca=_pca(clocks[:, 5:], delta),
                bank=dict(clock=clocks.tolist(), delta=delta.tolist(), level=level.flatten().tolist()))


def _power(v):
    """Fit c + a * time^(-b) to the four positive times, with a,c >= 0."""
    t = np.arange(1, 21)/4
    basis = t[None, :]**(-np.array([.05, .10, .20, .35, .50, .75, 1., 1.5])[:, None])
    y = np.array(v[1:])
    x = basis[:, :4]
    centered = x - x.mean(axis=1, keepdims=True)
    a = np.maximum(0., centered @ (y-y.mean()) / np.sum(centered**2, axis=1))
    c = y.mean() - a*x.mean(axis=1)
    # On the c=0 boundary, refit a with the intercept fixed.
    a = np.where(c >= 0, a, (x @ y) / np.sum(x**2, axis=1))
    fitted = np.maximum(0., c)[:, None] + a[:, None]*basis
    best = np.argmin(np.sum((fitted[:, :4]-y)**2, axis=1))
    return fitted[best, 4:]


def _kernel(distance):
    w = np.exp(-.5*(distance-distance.min()))
    return w/w.sum()


def _predict(model, f, v):
    level = f["v"]
    result = dict(traj_last=np.full(16, level), traj_power=_power(v),
                  traj_log=level - f["v_recent"]*np.log2(np.arange(5, 21)/4))
    for name, fields in FIELDS.items():
        spec = model["ridge"][name]
        raw = np.array([f[k] for k in fields])
        z = np.clip((raw-spec["mean"])/spec["scale"], -4., 4.)
        estimate = np.r_[1., z] @ spec["beta"]
        if name == "traj_progress":
            estimate *= _speed(f)
        result[name] = estimate if name in ("traj_recipe", "train", "gap") else level+estimate
    result["traj_split"] = level + result.pop("train") + result.pop("gap")
    query = _clock(f)
    pca = model["pca"]
    result["traj_pca"] = level + np.array(pca["base"]) + (query[5:]-pca["mean"]) @ pca["beta"]

    bank = model["bank"]
    delta = np.asarray(bank["delta"])
    vector = np.asarray(bank["clock"]) - query
    meta = np.sum(vector[:, :5]**2, axis=1)
    dynamic = np.sum(vector[:, 5:]**2, axis=1)
    # Include every exact tie at the fourth-nearest recipe.
    close = meta <= np.partition(meta, 3)[3]
    result["traj_neighbors"] = (delta[close] + np.asarray(bank["level"])[close, None]).mean(axis=0)
    result["traj_neighbor_gain"] = level + delta[close].mean(axis=0)
    result["traj_mean_gain"] = level + delta.mean(axis=0)
    result["traj_shape"] = level + _kernel(dynamic) @ delta
    result["traj_analog_no_reuse"] = level + _kernel(dynamic + np.sum(vector[:, :4]**2, axis=1)) @ delta
    w = _kernel(dynamic+meta)
    result["traj_analog"] = level + w @ delta
    # Weighted local slope correction with a free intercept at the query.
    # Bound displacement in bandwidth units for unseen scales.
    x = np.column_stack((np.ones(len(w)), np.clip(vector, -3., 3.)))
    xw = x.T*w
    beta = np.linalg.solve(xw @ x + np.diag([0.] + [.25]*len(query)), xw @ delta)
    result["traj_local_linear"] = level + beta[0]
    result[PRIMARY] = np.median([result[m] for m in MEMBERS], axis=0)
    values = np.array([result[m] for m in METHODS])
    _check(values.shape == (len(METHODS), 16) and np.isfinite(values).all(), "Invalid future trajectory")
    return dict(zip(METHODS, np.maximum(0., values).tolist()))


def _development(rows):
    """Leave each book out of every source, with all models and seeds together."""
    errors, folds = [], []
    for book in sorted({row["corpus"] for row in rows}):
        train = [r for r in rows if r["corpus"] != book]
        held = [r for r in rows if r["corpus"] == book]
        model = _fit(train)
        folds.append(dict(held=book, training=len(train), scored=len(held)))
        for row in held:
            predictions = _predict(model, row["features"], row["prefix"])
            errors.append(np.array([predictions[m] for m in METHODS])-row["validation"])
    metrics = {}
    for m, a in zip(METHODS, np.array(errors).transpose(1, 0, 2)):
        within = (a >= math.log(.95)) & (a <= math.log(1.05))
        metrics[m] = dict(path_mae=float(abs(a).mean()), terminal_mae=float(abs(a[:, -1]).mean()),
                          path_within_5pct_ppl=int(within.all(axis=1).sum()),
                          terminal_within_5pct_ppl=int(within[:, -1].sum()))
    primary = np.abs(np.array(errors)[:, METHODS.index(PRIMARY)])
    radius = np.quantile(primary, .9, axis=0, method="higher")
    return dict(method=PRIMARY, radius=radius.tolist(), quantile=.9, folds=folds, metrics=metrics,
                scope="Pointwise absolute errors on development books. No coverage guarantee.")


def _rank_diagnostics(panels, key):
    """Refit the separate frozen rate selectors on each historical fold."""
    folds = []
    scores = {m: [] for m in rate_portfolio.METHODS}
    for hold in sorted({key(g, f) for g, f, _ in panels if not f["mixed"]}):
        train = [(g, f, y) for g, f, y in panels if key(g, f) != hold]
        held = [(g, f, y) for g, f, y in panels if key(g, f) == hold and not f["mixed"]]
        folds.append(dict(held=hold, training=len(train), scored=len(held)))
        model = rate_portfolio._fit(train)
        for _, f, y in held:
            for name, order in rate_portfolio._rank(model, f).items():
                scores[name].append([y[order[:k], 0].min()-y[:, 0].min() for k in (1, 2)])
    metrics = {}
    for name, results in scores.items():
        a, b = np.array(results).T
        metrics[name] = dict(panels=len(a), top1=int((a == 0).sum()), top2=int((b == 0).sum()),
                             regret1=float(a.mean()), regret2=float(b.mean()))
    return dict(folds=folds, metrics=metrics)


def historical_diagnostics():
    """Development evidence only. The two outputs evaluate distinct tasks.

    Path forecasts use all 320 runs. Rate rankings score only the 48
    four-rate panels. Book folds remove the same text across studies.
    Study folds retain the mixed-rate/schedule study for training and can
    reuse texts. None of these historical outcomes are fresh.
    """
    panels = rate_portfolio._history()
    return dict(trajectory=_development(_history()), source_sha256=dict(SOURCES),
                ranking=dict(book=_rank_diagnostics(panels, lambda group, f: f["corpus"]),
                             study=_rank_diagnostics(panels, lambda group, f: group[0])),
                scope="Historical development checks. Study folds can share text across train and scoring.")


def fit():
    """Return a JSON model with pinned provenance and historical diagnostic errors."""
    rows = _history()
    return dict(schema_version=1, methods=list(METHODS), primary=PRIMARY, members=list(MEMBERS),
                static=list(STATIC),
                observed_percent=[0, 5, 10, 15, 20], future_percent=list(FUTURE_PERCENT),
                training=dict(runs=len(rows), panels=len({r["panel"] for r in rows}),
                              run_ids=[r["id"] for r in rows], source_sha256=dict(SOURCES),
                              targets_per_step=512,
                              implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              contract_sha256=hashlib.sha256(Path(gap_forecast.__file__).read_bytes()).hexdigest(),
                              portfolio_sha256=hashlib.sha256(Path(rate_portfolio.__file__).read_bytes()).hexdigest()),
                uncertainty=_development(rows), **_fit(rows))


def predict(model, x):
    """Use a single seven-field prefix. Return 16 native floats per method."""
    _check(model.get("schema_version") == 1 and model.get("primary") == PRIMARY
           and model.get("methods") == list(METHODS) and model.get("members") == list(MEMBERS)
           and model.get("observed_percent") == [0, 5, 10, 15, 20]
           and model.get("future_percent") == list(FUTURE_PERCENT)
           and model.get("training", {}).get("source_sha256") == SOURCES
           and model["training"].get("targets_per_step") == 512
           and model["training"].get("runs") == 320 and model["training"].get("panels") == 80
           and set(model.get("ridge", {})) == set(FIELDS)
           and all(len(model.get("bank", {}).get(k, [])) == 320 for k in ("level", "clock", "delta")),
           "Unsupported trajectory model")
    return _predict(model, _features(x), x["validation"])


def bands(model, x):
    """Historical pointwise error bands for the primary trajectory."""
    point = np.array(predict(model, x)[PRIMARY])
    radius = np.array(model["uncertainty"]["radius"])
    _check(radius.shape == (16,) and np.isfinite(radius).all() and (radius >= 0).all(), "Invalid radius")
    return dict(lower=np.maximum(0., point-radius).tolist(), upper=(point+radius).tolist())
