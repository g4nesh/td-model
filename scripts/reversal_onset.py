"""Exploratory timing lock, independent of the frozen search policies.

Run python -m scripts.reversal_onset runs/reversal-2026-12-27 issue before
continuations, then score after the audited report has been generated.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from tdmodel import gap_forecast, reversal

GRID = np.arange(5, 20)
STATIC = dict(size=.10, passes=.65, rate=.32, horizon=.45, cosine=.25)
PAIRED = dict(**STATIC, level=.18, recent_gain=.15, gap=.14, gap_growth=.08)
DEFINITION = ("First i in 5..19 with validation > V20 + .01 and training < T20 at BOTH i and i+1. "
              "Index i denotes 5*i percent. Confirmation requires the next observation. Later recovery is allowed.")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def onset(train, validation):
    for values in (train, validation):
        check(len(values) == 21 and all(gap_forecast._finite(x) and x >= 0 for x in values), "Invalid curve")
    def hit(i):
        return reversal.is_reversal(train[4], validation[4], train[i], validation[i])
    return next((i for i in range(5, 20) if hit(i) and hit(i+1)), None)


def history():
    files = {}
    for name, expected in reversal.SOURCES.items():
        data = (reversal.REPORTS / name).read_bytes()
        check(digest(data) == expected, "Historical file drift")
        files[name] = json.loads(data)
    features, times = [], []
    for study in ("gap-match", "gap-reuse"):
        parent = study+"-2026-12-27/"
        curves = files[parent+"trajectories.json"]
        for rid, row in sorted(files[parent+"plan.json"]["rows"].items()):
            t, v = curves["train"][rid], curves["validation"][rid]
            x = {k: row[k] for k in gap_forecast.INPUT_KEYS-{"train", "validation"}}
            features.append(reversal._features(dict(x, train=t[:5], validation=v[:5])))
            times.append(onset(t, v) or 20)  # 20 is the no-onset sentinel.
    check(len(features) == 192, "Incomplete history")
    return features, np.array(times)


def forecast(inputs):
    features, times = history()
    y = times[:, None] <= GRID
    events = int(y[:, -1].sum())
    risk_intervals = int((np.minimum(times, 19)-4).sum())
    hazard = events/risk_intervals
    constant = 1-(1-hazard)**(GRID-4)
    models = {"static": STATIC, "paired": PAIRED}
    predictions = {}
    for rid, x in sorted(inputs.items()):
        query = reversal._features(x)
        cdfs = dict(constant_hazard=constant.tolist(), historical=y.mean(axis=0).tolist())
        for name, bandwidth in models.items():
            d2 = np.array([sum(((f[k]-query[k])/b)**2 for k, b in bandwidth.items()) for f in features])
            w = np.exp(-.5*(d2-d2.min()))
            cdfs[name] = np.clip(np.average(y, axis=0, weights=w), 0., 1.).tolist()
        predictions[rid] = cdfs
    return dict(definition=DEFINITION, grid_percent=(GRID*5).tolist(), bandwidth=models,
                history=dict(runs=len(times), positives=events, risk_intervals=risk_intervals, hazard=hazard,
                             source_sha256=reversal.SOURCES), predictions=predictions)


def _load_inputs(root):
    raw = (root/"issued.json").read_bytes()
    inputs = json.loads(raw)["inputs"]
    check(len(inputs) == 128, "Need all 128 prefixes")
    return inputs, digest(raw)


def _write(path, value):
    data = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n"
    with path.open("x", encoding="utf-8") as file:
        file.write(data)
    print(path, digest(data.encode()))


def _sources():
    return {Path(p).name: digest(Path(p).read_bytes()) for p in (__file__, reversal.__file__, gap_forecast.__file__)}


def issue(root):
    def before():
        check(not (root/"final").exists() and not (root/"finish-wave.json").exists(), "Continuation already started")
    before()
    inputs, issued = _load_inputs(root)
    lock = dict(issued_sha256=issued, code=_sources(), **forecast(inputs))
    before()
    lock["created"] = datetime.now(timezone.utc).isoformat()
    _write(root/"onset.json", lock)


def summarize(predictions, curves):
    ids = sorted(predictions)
    check(ids and set(ids) == set(curves), "Outcome coverage")
    times = np.array([onset(curves[i]["train"], curves[i]["validation"]) or 20 for i in ids])
    labels = times[:, None] <= GRID
    observed = times < 20
    out = {}
    for method in sorted(predictions[ids[0]]):
        f = np.array([predictions[i][method] for i in ids])
        check(f.shape == labels.shape and np.all((f >= 0) & (f <= 1)) and np.all(np.diff(f) >= -1e-12),
              "Invalid cumulative forecast")
        brier = ((f-labels)**2).mean(axis=0)
        usable = observed & (f[:, -1] > 0)
        median = GRID[np.argmax(f >= .5*f[:, -1:], axis=1)]
        error = 5*np.abs(median[usable]-times[usable])
        out[method] = dict(mean_brier=float(brier.mean()), brier_by_time=brier.tolist(),
            terminal_brier=float(brier[-1]), mean_probability=float(f[:, -1].mean()),
            accuracy=float(((f[:, -1] >= .5) == observed).mean()), timed=int(usable.sum()),
            conditional_mae_pp=float(error.mean()) if error.size else None,
            conditional_within_5pp=float((error <= 5).mean()) if error.size else None)
    return dict(n=len(ids), positives=int(observed.sum()), prevalence=float(observed.mean()),
                cumulative_events=labels.sum(axis=0).tolist(), methods=out,
                interpretation="Exploratory. Mean Brier weights 15 cumulative event thresholds equally. "
                "Timing compares each conditional median only on true events with nonzero predicted event probability. "
                "Timing alone ignores false alarms and may include low-confidence predictions.")


def score(root):
    report = Path("reports")/root.name
    lock_bytes = (root/"onset.json").read_bytes()
    lock = json.loads(lock_bytes)
    inputs, issued = _load_inputs(root)
    gate = (root/"gate.json").read_bytes()
    audit = json.loads((report/"audit.json").read_bytes())
    wave = json.loads((root/"finish-wave.json").read_bytes())
    check(audit["status"] == "passed" and audit["completed"] == 128 and audit["gate"] == digest(gate)
          and json.loads(gate)["issued"] == issued == lock["issued_sha256"], "Audit or gate drift")
    check(datetime.fromisoformat(lock["created"]) < datetime.fromisoformat(wave["created"]), "Late forecast")
    check(lock["code"] == _sources(), "Timing implementation drift")
    replay = forecast(inputs)
    check(all(lock[k] == replay[k] for k in replay if k != "predictions"), "Fit drift")
    check(lock["predictions"].keys() == inputs.keys(), "Timing coverage")
    for rid, fitted in replay["predictions"].items():
        check(lock["predictions"][rid].keys() == fitted.keys(), "Method drift")
        for m, estimate in fitted.items():
            check(np.allclose(lock["predictions"][rid][m], estimate, rtol=0., atol=1e-12), "Forecast drift")
    raw = (report/"trajectories.json").read_bytes()
    curves = json.loads(raw)
    check(all(curves[i][k][:5] == inputs[i][k] for i in inputs for k in ("train", "validation")), "Prefix drift")
    _write(report/"timing.json", dict(lock_sha256=digest(lock_bytes), trajectories_sha256=digest(raw),
           created=lock["created"], definition=DEFINITION, grid_percent=lock["grid_percent"],
           history=lock["history"], **summarize(lock["predictions"], curves)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("issue", "score"))
    args = parser.parse_args()
    (issue if args.mode == "issue" else score)(args.root)
