"""Freeze historical recipe forecasts with python -m scripts.recipe_forecast.

The only supervised target is final validation loss. At proposal time we can
either use the recipe alone or carry corrections from related, partially
trained recipes to an untried one. No new endpoint enters either fit.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
# For multi-file sources, hash sorted repo-relative "path:sha256\n" records.
SOURCES = {
    "overnight": "3d0a1acf4b36d414b08c4d3833d0d2a251e3a7f4a6cc7de4eeb5ab38efc0b723",
    "factor": "6f3d24f6053d619a832510672c9782e1c80269b26b0349fe671eb676c9afea2b",
    "plan.json": "4e8f9f3c75e693e346148a51401149f9247ca2eaa19a74deaa6c9e1b9ff0c163",
    "trajectories.json": "2bbae3c61e43db2a73ddd6e2bc9a21d7782a001ef946f1f9f63783510d3284a6",
}
VERSION = "recipe-forecast-v1"
# A low-reuse band from the older schedule controls, then the three exposure
# levels of the complete Transformer grids. Use a linear spline in log reuse.
KNOTS = np.log1p([1.5, 3276800/180000, 3276800/105000, 3276800/60000])


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _verified(path, expected):
    raw = path.read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == expected, f"Historical source changed: {path}")
    return json.loads(raw)


def _bank(name, patterns):
    digest = hashlib.sha256()
    for path in sorted(p for pattern in patterns for p in ROOT.glob(pattern)):
        raw = path.read_bytes()
        digest.update(f"{path.relative_to(ROOT).as_posix()}:{hashlib.sha256(raw).hexdigest()}\n".encode())
        doc = json.loads(raw)
        for receipt in (doc["receipts"].values() if "receipts" in doc else [doc]):
            row = receipt["row"]
            _check(receipt["status"] == "completed" and not receipt.get("test")
                   and receipt["grid"] == [i*row["steps"]//20 for i in range(21)]
                   and row.get("schedule", "cosine") == "cosine", f"Ineligible receipt in {path}")
            yield dict(row, parameters=receipt.get("parameters") or row["parameters"],
                       schedule="cosine"), receipt["train"], receipt["validation"]
    _check(digest.hexdigest() == SOURCES[name], f"Missing or changed historical archive: {name}")


def _sources():
    # These complete grids avoid selecting finalists from the old adaptive searches.
    yield from _bank("overnight", ("runs/overnight-2026-12-30/dev/*/[0-9]*.json",
                                   "runs/overnight-2026-12-30/search/*/grid6.json"))
    yield from _bank("factor", ("runs/factor-2026-12-29/curves/*-s??.json",))
    # The only paired flat/cosine comparisons here come from older non-Transformers.
    folder = ROOT / "reports/gap-match-2026-12-27"
    plan = _verified(folder / "plan.json", SOURCES["plan.json"])
    curves = _verified(folder / "trajectories.json", SOURCES["trajectories.json"])
    for rid, row in sorted(plan["rows"].items()):
        yield dict(row, optimizer="adamw", batch=8), curves["train"][rid], curves["validation"][rid]


def _losses(values, n):
    _check(isinstance(values, (list, tuple)) and len(values) == n
           and all(type(v) in (int, float) and 0 <= v < math.inf for v in values),
           f"Expected {n} nonnegative finite losses")


def _history():
    records = []
    for row, train, validation in _sources():
        _losses(train, 21)
        _losses(validation, 21)
        records.append((dict(row, train=train[:5], validation=validation[:5]), validation[-1]))
    _check(len(records) == len({x["run_id"] for x, _ in records}) == 1536,
           "Historical trace count or uniqueness changed")
    return records


def _recipe(row):
    for name in ("steps", "parameters", "batch", "train_bytes"):
        _check(type(row.get(name)) is int and row[name] > 0, f"Invalid {name}")
    _check(row["steps"] % 20 == 0 and row["batch"] in (8, 16, 32), "Invalid checkpoint grid")
    opt = str(row.get("optimizer")).lower()
    _check(opt in ("adam", "adamw") and row.get("schedule") in ("cosine", "flat"),
           "Unknown optimizer or schedule")
    _check(type(row.get("lr")) in (int, float) and 0 < row["lr"] < 1
           and type(row.get("wd")) in (int, float) and 0 <= row["wd"] < 1,
           "Invalid learning rate or decay")
    return opt, row["lr"], row["wd"], row["schedule"]


def _features(row, trace):
    opt, lr, wd, schedule = _recipe(row)
    arch = row.get("architecture", "gelu")
    _check(arch in ("gelu", "swiglu", "causal_mixer", "ema_ssm"), "Unknown architecture")
    # GELU and SwiGLU each occur at just one size in the historical grid.
    # A shared size effect is an assumption. Clip it at the largest old
    # Transformer before interacting it with rate or reuse.
    size = min(1., max(0., math.log(row["parameters"]/3297792)/math.log(10818432/3297792)))
    rate = math.log(lr/.001)
    reuse = math.log1p(row["steps"]*row["batch"]*64 / row["train_bytes"])
    adam, flat = float(opt == "adam"), float(schedule == "flat")
    decay_a = adam * math.log1p(wd/.0001)
    decay_w = (1-adam) * math.log1p(wd/.075)
    f = dict(batch=math.log2(row["batch"]/8), mixer=float(arch == "causal_mixer"),
             ssm=float(arch == "ema_ssm"), flat=flat, adam=adam,
             decay_a=decay_a, decay_w=decay_w,
             flat_rate=flat*rate, adam_rate=adam*rate,
             decay_a_rate=decay_a*rate, decay_w_rate=decay_w*rate)
    # Different model sizes can have quite different, nonmonotone responses
    # to rate when re-reading the same text. Learn a smooth curve per band
    # and size. Only the low-reuse band has no size coverage, so pool it.
    rates = [math.exp(-.5*((rate-c)/.6)**2) for c in (-1.6, -.8, 0., .8, 1.6)]
    bands = [np.interp(reuse, KNOTS, v) for v in np.eye(len(KNOTS))]
    other = float(arch in ("causal_mixer", "ema_ssm"))
    cells = [bands[0]]
    for b in bands[1:]:
        cells.extend((b*other, b*(1-size)*(1-other), b*size*(1-other)))
    for i, cell in enumerate(cells):
        f[f"cell{i}"] = cell
        for j, val in enumerate(rates):
            f[f"cell{i}_rate{j}"] = cell*val
    if trace:
        t, v = row.get("train"), row.get("validation")
        _losses(t, 5)
        _losses(v, 5)
        gap, growth = v[4]-t[4], (v[4]-t[4])-(v[2]-t[2])
        gain = v[2]-v[4]
        f.update(level=v[4], gap=gap, growth=growth, gain=gain,
                 early_gain=v[1]-v[2], curvature=v[2]-2*v[3]+v[4],
                 gap_rate=gap*rate, gain_rate=gain*rate, growth_rate=growth*rate)
    return f


def _fit(records, trace):
    rows = [_features(x, trace) for x, _ in records]
    raw = np.array([list(r.values()) for r in rows])
    center, scale = raw.mean(axis=0), np.maximum(.05, raw.std(axis=0))
    x = np.clip((raw-center)/scale, -3., 3.)
    y = np.array([end-(r["validation"][4] if trace else 0.) for r, end in records])
    # Regularize correlated interactions. The mean intercept is unpenalized.
    x_center = x.mean(axis=0)
    x -= x_center
    ridge = 10.
    weights = np.linalg.solve(x.T @ x + ridge*np.eye(x.shape[1]), x.T @ (y-y.mean()))
    return dict(fields=list(rows[0]), center=center.tolist(), scale=scale.tolist(),
                intercept=float(y.mean()-x_center @ weights), ridge=ridge, weights=weights.tolist())


def fit():
    """Read only the pinned archives. The resulting JSON is self-contained."""
    records = _history()
    return dict(version=VERSION, source_sha256=dict(SOURCES), n=len(records),
                datasets=sorted({r["dataset"] for r, _ in records}),
                architectures=dict(Counter(r["architecture"] for r, _ in records)),
                schedules=dict(Counter(r["schedule"] for r, _ in records)),
                plan=_fit(records, False), trace=_fit(records, True))


def _estimate(model, row, trace):
    _check(model.get("version") == VERSION, "Unknown recipe forecast")
    fit = model["trace" if trace else "plan"]
    f = _features(row, trace)
    _check(fit["fields"] == list(f), "Feature order changed")
    x = np.clip((np.array(list(f.values()))-fit["center"])/fit["scale"], -3., 3.)
    value = float(fit["intercept"] + x @ fit["weights"])
    _check(math.isfinite(value), "Nonfinite forecast")
    return max(0., value + (row["validation"][4] if trace else 0.))


def predict(model, row):
    """Forecast final validation loss given only the checkpoints through 20%."""
    return _estimate(model, row, True)


def predict_plan(model, candidate):
    """Static recipe control. Never reads observed losses."""
    return _estimate(model, candidate, False)


def _similarity(p, q):
    # Each rate doubling is one bandwidth. Compare decay magnitudes only
    # within optimizers because coupled and decoupled decay have different units.
    opt, lr, wd, sched = p
    distance = math.log2(lr/q[1])**2 + (sched != q[3])
    if opt != q[0]:
        distance += 2.
    else:
        scale = .0001 if opt == "adam" else .075
        distance += math.log2((scale+wd)/(scale+q[2]))**2
    return math.exp(-.5*distance)


def predict_transfer(model, probes, candidate):
    """Borrow 20% forecast corrections to score a genuinely untried recipe."""
    _check(probes and "validation" not in candidate and "train" not in candidate,
           "Expected probes and an untried candidate")
    recipe = _recipe(candidate)
    seen = {recipe}
    corrections, weights = [], []
    for probe in probes:
        _check(all(probe.get(key) == candidate.get(key)
                   for key in ("parameters", "steps", "train_bytes", "batch", "corpus",
                               "width", "layers", "dataset"))
               and probe.get("architecture", "gelu") == candidate.get("architecture", "gelu"),
               "Probes and candidate must share a training task")
        other = _recipe(probe)
        _check(other not in seen, "Repeated recipe or candidate already probed")
        seen.add(other)
        corrections.append(predict(model, probe)-predict_plan(model, probe))
        weights.append(_similarity(recipe, other))
    # One pseudo-observation of zero correction shrinks weakly supported proposals.
    correction = math.fsum(w*d for w, d in zip(weights, corrections))/(1+math.fsum(weights))
    return max(0., predict_plan(model, candidate) + correction)


@lru_cache(maxsize=1)
def _old_model():
    report = ROOT / "reports/reversal-2026-12-27/fitted.json"
    return _verified(report, "17d3af722c91d91ddfba5c0826ef4b6a96a6b2840d577c1016b70aa61962a65c")["model"]


def split(row):
    """Older split predictor with exposure expressed in 512-target updates."""
    from tdmodel.reversal import predict as old_predict

    _recipe(row)
    x = {k: row[k] for k in ("lr", "schedule", "parameters", "train_bytes", "train", "validation")}
    x["steps"] = row["steps"]*row["batch"]//8
    return old_predict(_old_model(), x)["reversal_split"]["validation"]


if __name__ == "__main__":
    print(json.dumps(fit(), sort_keys=True, allow_nan=False))
