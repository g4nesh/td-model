"""Forecast explicitly requested future budgets from prefix-only records.

Load only trusted local joblib artifacts: joblib loading executes Python code.
This module predicts metrics; it does not verify outcomes or calibrate intervals.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path

import joblib
import numpy as np

from .forecasting_data import ForecastCase, materialize
from .schema import canonical_hash, file_sha256


def build_query_case(record, prefix_fraction, *, horizon, query_steps) -> ForecastCase:
    """Build a case without future values or a need for future timestamps.

    Query timestamps come exclusively from query_steps, not observed suffix
    records. The explicit horizon is caller-supplied, never inferred from the
    last observed measurement. Only timestamps are inspected to filter a record
    that happens to contain later observations; those observations are discarded.
    """
    if type(prefix_fraction) not in (int, float) or not math.isfinite(prefix_fraction) or not 0 <= prefix_fraction < 1:
        raise ValueError("prefix_fraction must be finite and in [0,1)")
    if type(horizon) not in (int, float) or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("An explicit finite positive horizon is required")
    if not isinstance(record.get("budget"), dict) or record["budget"].get("axis") != "steps":
        raise ValueError("Forecast artifacts require budget.axis='steps'; other units are unsupported")
    horizon = float(horizon)
    cutoff = math.floor(Decimal(str(prefix_fraction)) * Decimal(str(horizon)))
    queries = tuple(query_steps)
    previous = cutoff
    for query in queries:
        if type(query) not in (int, float) or not math.isfinite(query) or not previous < query <= horizon:
            raise ValueError("query_steps must be increasing, beyond the cutoff and at most horizon")
        previous = query
    if not queries:
        raise ValueError("At least one explicit query step is required")
    for key in ("run_id", "group_id"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError(f"Missing nonempty {key}")
    # Avoid copying labels/outcomes/metadata into the inference input at all.
    clean = deepcopy({key: record[key] for key in ("run_id", "group_id", "source", "metric", "recipe", "model")})
    visible = []
    if prefix_fraction > 0:
        for point in record.get("curve", []):
            step = point.get("step")
            if type(step) not in (int, float) or not math.isfinite(step):
                raise ValueError("Observation timestamps must be finite numbers")
            if step <= cutoff:
                visible.append({"step": step, "value": point["value"]})
    clean["curve"] = visible
    context = materialize(clean, prefix_fraction, (), horizon=horizon)
    if context is None:
        raise ValueError("Positive-prefix forecast has no visible observations")
    return replace(context, query_steps=tuple(float(q) for q in queries), truth=())


def predict(model_paths, records, prefix_fraction, horizon, query_steps, output):
    """Write immutable prediction receipts from trusted local baseline artifacts.

    Each artifact contains one fitted ForecastBaseline. Members are averaged in
    the supplied order; member spread is not represented as calibrated uncertainty.
    A failed member fails the complete request rather than being silently dropped.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Prediction output already exists: {output}")
    paths = [Path(path).resolve() for path in model_paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Supply one or more distinct trusted model paths")
    records = list(records)
    if not records:
        raise ValueError("At least one input record is required")
    if len({record.get("run_id") for record in records}) != len(records):
        raise ValueError("Input run IDs must be unique")
    queries = tuple(query_steps)
    cases = [build_query_case(record, prefix_fraction, horizon=horizon, query_steps=queries) for record in records]
    models, members = [], []
    for path in paths:
        digest = file_sha256(path)
        model = joblib.load(path)
        if file_sha256(path) != digest:
            raise ValueError("Model artifact changed while loading")
        models.append(model)
        members.append({"path": str(path), "sha256": digest,
                        "name": getattr(model, "name", None), "seed": getattr(model, "seed", None)})
    expected = sum(len(case.query_steps) for case in cases)
    forecasts = []
    for model in models:
        values = np.asarray(model.predict(cases), dtype=float)
        if values.shape != (expected,) or not np.isfinite(values).all():
            raise ValueError("Model member returned invalid predictions")
        forecasts.append(values)
    matrix = np.asarray(forecasts)
    mean = matrix.mean(axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("Ensemble mean is not finite")
    receipts, offset = [], 0
    for record, case in zip(records, cases, strict=True):
        stop = offset + len(case.query_steps)
        receipt = {
            "run_id": case.run_id, "group_id": case.group_id, "cohort": case.cohort,
            "metric": deepcopy(record["metric"]),
            "budget_axis": record.get("budget", {}).get("axis"),
            "declared_horizon": case.horizon, "observation_cutoff": case.cutoff,
            "actual_last_observation": case.prefix[-1][0] if case.prefix else None,
            "prefix_sha256": case.prefix_sha256, "query_steps": list(case.query_steps),
            "model_sha256s": [member["sha256"] for member in members],
            "predictions": mean[offset:stop].tolist(),
            "member_predictions": matrix[:, offset:stop].tolist(),
        }
        receipt["receipt_sha256"] = canonical_hash(receipt)
        receipts.append(receipt)
        offset = stop
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "operation": "explicit_future_query_forecast",
        "prefix_fraction": prefix_fraction,
        "horizon_semantics": "caller_declared_future_budget_not_inferred_from_observations",
        "ensemble_rule": "arithmetic_mean_of_all_supplied_members",
        "uncertainty": "not_calibrated; member predictions are diagnostics only",
        "outcomes_verified": False,
        "inference_code_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("forecasting_predict.py", "forecasting_data.py", "forecasting_models.py")
        },
        "models": members, "receipts": receipts,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="Trusted local fitted joblib; repeat for an ensemble")
    parser.add_argument("--records", required=True, type=Path, help="JSONL configuration and visible-prefix records")
    parser.add_argument("--prefix-fraction", required=True, type=float)
    parser.add_argument("--horizon", required=True, type=float)
    parser.add_argument("--query-steps", nargs="+", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path, help="New JSON output file; existing files are never replaced")
    args = parser.parse_args(argv)
    try:
        with args.records.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        result = predict(args.model, records, args.prefix_fraction, args.horizon, args.query_steps, args.output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Forecast failed: {exc}\n")
    print(f"Saved {len(result['receipts'])} forecast receipts to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
