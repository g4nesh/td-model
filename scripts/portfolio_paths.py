"""Score one-shot validation paths, preserving the distinction between replay and issuance.

    python -m scripts.portfolio_paths reports/portfolio-2026-12-27 A B
    python -m scripts.portfolio_paths reports/portfolio-2026-12-27 A B C D

First run portfolio_audit for the requested series. Only a complete A–D
invocation writes the aggregate. Test-text outcomes never enter these scores.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.portfolio_analysis import save
from tdmodel import gap_forecast, portfolio_trajectory as pt, reversal
from tdmodel.horizon_metrics import check, read, sha

SERIES = ("A", "B", "C", "D")
NOTES = [
    "A and B reconstruct full-path forecasts after collection from five prefix readings. "
    "C and D score the original issued forecasts after numerical replay.",
    "Only the fixed validation probe is scored. Each run contributes 16 equally weighted "
    "future points, from 25 through 100 percent. Runs sharing a panel are dependent.",
    "Perplexity counts require 0.95 <= exp(predicted loss - observed loss) <= 1.05. "
    "Path counts require all 16 hits for that run.",
    "The primary bands use pointwise 90th-percentile absolute errors on historical book folds. "
    "Simultaneous coverage counts runs with all 16 points inside those same bands.",
    "Overfitting requires validation deterioration greater than .01 nats/byte from 20 percent "
    "and lower training loss. Brier and alerts use only the preexisting reversal risk, "
    "never a probability inferred from a trajectory forecast.",
]


def _vector(values, n):
    return isinstance(values, list) and len(values) == n and all(
        type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values)


def _matrix(paths):
    check(isinstance(paths, dict) and paths.keys() == set(pt.METHODS)
          and all(_vector(v, 16) for v in paths.values()), "Invalid 16-point path bundle")
    return np.array([paths[m] for m in pt.METHODS])


def _forecast(series, model, plan, issue):
    """Produce predictions from the frozen model before opening the trajectory file."""
    rows = plan["rows"]
    ids = [i for members in plan["panels"].values() for i in members]
    check(len(ids) == len(rows) > 0 and all(len(panel) == 4 for panel in plan["panels"].values())
          and set(ids) == rows.keys() == issue["inputs"].keys() == issue["forecasts"].keys(),
          "Incomplete panel coverage")
    check(not set(ids).intersection(model["training"]["run_ids"]), "Overlapping historical identifiers")
    paths = {}
    for i in sorted(rows):
        x = issue["inputs"][i]
        check(all(x[k] == rows[i][k] for k in gap_forecast.INPUT_KEYS - {"train", "validation"}),
              "Prefix recipe differs from plan")
        prediction = pt.predict(model, x)
        if series in ("A", "B"):
            check("paths" not in issue["forecasts"][i], "Unexpected historical path issuance")
            paths[i] = prediction
        else:
            original = issue["forecasts"][i].get("paths")
            check(np.allclose(_matrix(original), _matrix(prediction), rtol=1e-8, atol=1e-10),
                  f"Forecast replay mismatch for {i}")
            paths[i] = original
    return paths


def _records(series, plan, issue, paths, truth):
    check(truth.keys() == paths.keys() == plan["rows"].keys(), "Missing trajectory")
    records = []
    regime = "retrospective" if series in ("A", "B") else "prospective"
    for i in sorted(paths):
        x, row = issue["inputs"][i], plan["rows"][i]
        t, v = truth[i]["train"], truth[i]["validation"]
        check(_vector(t, 21) and _vector(v, 21) and x["train"] == t[:5] and x["validation"] == v[:5],
              f"Invalid or changed prefix for {i}")
        risk = issue["forecasts"][i].get("reversal", {}).get("risk")
        check(risk is None or (type(risk) in (int, float) and 0 <= risk <= 1), "Invalid reversal risk")
        settings = dict(series=series, regime=regime, dataset=row["dataset"], architecture=row["architecture"],
                        passes=512*row["steps"]/row["train_bytes"], steps=row["steps"],
                        parameters=row["parameters"], lr=row["lr"])
        records.append(dict(settings=settings, errors=_matrix(paths[i])-v[5:], risk=risk,
                            event=reversal.is_reversal(t[4], v[4], t[-1], v[-1])))
    return records


def _summarize(records, radius, horizons=False):
    check(len(records) > 0, "Cannot score zero trajectories")
    e = np.stack([r["errors"] for r in records])
    metrics = {}
    for method, error in zip(pt.METHODS, e.transpose(1, 0, 2)):
        hit = (error >= math.log(.95)) & (error <= math.log(1.05))
        item = metrics[method] = dict(path_mae=float(abs(error).mean()),
                                      terminal_mae=float(abs(error[:, -1]).mean()),
                                      terminal_bias=float(error[:, -1].mean()),
                                      terminal_within_5pct_ppl=int(hit[:, -1].sum()),
                                      path_within_5pct_ppl=int(hit.all(axis=1).sum()),
                                      points_within_5pct_ppl=int(hit.sum()))
        if horizons:
            item["mae_by_horizon"] = abs(error).mean(axis=0).tolist()
    check(_vector(radius, 16), "Invalid historical radii")
    inside = abs(e[:, pt.METHODS.index(pt.PRIMARY)]) <= radius
    bands = dict(method=pt.PRIMARY, point_coverage=float(inside.mean()),
                 terminal_coverage=float(inside[:, -1].mean()),
                 simultaneous_coverage=float(inside.all(axis=1).mean()),
                 points_inside=int(inside.sum()), runs_inside=int(inside.all(axis=1).sum()))
    if horizons:
        bands.update(radius=radius, coverage_by_horizon=inside.mean(axis=0).tolist())
    events = np.array([r["event"] for r in records])
    risks = [r["risk"] for r in records if r["risk"] is not None]
    reversal_score = dict(events=int(events.sum()), prevalence=float(events.mean()),
                          available_risks=len(risks), brier=None)
    if len(risks) == len(records):
        risk = np.array(risks)
        alerts = risk >= .5
        reversal_score.update(brier=float(np.mean((risk-events)**2)), mean_risk=float(risk.mean()),
                              tp=int((alerts & events).sum()), fp=int((alerts & ~events).sum()),
                              fn=int((~alerts & events).sum()))
    return dict(runs=len(records), points=int(inside.size), metrics=metrics, bands=bands, reversal=reversal_score)


def summarize(records, model):
    radius = model["uncertainty"]["radius"]
    summary = _summarize(records, radius, horizons=True)
    subsets = {}
    for field in records[0]["settings"]:
        values = sorted({r["settings"][field] for r in records})
        if len(values) > 1:
            for v in values:
                group = [r for r in records if r["settings"][field] == v]
                subsets[f"{field}={v}"] = _summarize(group, radius)
    summary.update(subsets=subsets, future_percent=list(pt.FUTURE_PERCENT),
                   training=model["training"]["source_sha256"],
                   forecaster_sha256=model["training"]["implementation_sha256"],
                   scorer_sha256=sha(Path(__file__)), notes=NOTES)
    return summary


def score_series(folder, model):
    series = folder.name
    check(series in SERIES, "Unknown series")
    paths = {name: folder/(name+".json") for name in ("audit", "plan", "issued", "gate", "trajectories", "fit")}
    hashes = {k: sha(p) for k, p in paths.items()}
    audit, plan, issue, gate = (read(paths[n]) for n in ("audit", "plan", "issued", "gate"))
    check(audit["status"] == "passed" and audit["gate"] == hashes["gate"]
          and audit["runs"] == len(plan["rows"]) and gate["plan"] == hashes["plan"]
          and gate["issued"] == hashes["issued"] and plan["fit"] == hashes["fit"],
          "Missing audit or gate drift")
    if series in ("C", "D"):
        saved = read(paths["fit"])["trajectory"]
        check(plan["sources"]["tdmodel/portfolio_trajectory.py"] == model["training"]["implementation_sha256"]
              and saved["training"] == model["training"] and saved["primary"] == pt.PRIMARY
              and np.allclose(saved["uncertainty"]["radius"], model["uncertainty"]["radius"],
                              rtol=1e-8, atol=1e-10), "Trajectory model drift")
    forecasts = _forecast(series, model, plan, issue)
    records = _records(series, plan, issue, forecasts, read(paths["trajectories"]))
    if series in ("A", "B"):
        replay = folder/"path-replay.json"
        if replay.exists():
            check(read(replay) == forecasts, "Preserve prior replay")
        else:
            with replay.open("x") as f:
                json.dump(forecasts, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
                f.write("\n")
        hashes["path-replay"] = sha(replay)
    report = summarize(records, model)
    report.update(series=series, regime=records[0]["settings"]["regime"], files=hashes)
    save(folder/"paths.json", report)
    print(series, report["regime"], report["runs"], pt.PRIMARY, report["metrics"][pt.PRIMARY]["path_mae"])
    return records


def run(root, series=SERIES):
    check(len(set(series)) == len(series) > 0 and set(series) <= set(SERIES), "Invalid series selection")
    model = pt.fit()
    records = [r for s in SERIES if s in series for r in score_series(root/s, model)]
    if len(series) == len(SERIES):
        report = summarize(records, model)
        report.update(series_sha256={s: sha(root/s/"paths.json") for s in SERIES},
                      regime="Mixed issuance. Use regime and series subsets for interpretation.")
        save(root/"paths.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("series", nargs="*", help="Any subset of A B C D, default all")
    args = parser.parse_args()
    run(args.root, args.series or SERIES)
