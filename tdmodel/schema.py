"""Validated run interchange. Metric identity is explicit, never inferred from values."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

EXPERIMENT_TYPES = {"pretraining", "finetuning", "supervised_benchmark", "controlled_intervention", "synthetic_benchmark"}
STATUSES = {"completed", "failed", "censored", "unknown"}


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_record(record):
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ValueError("Expected schema_version=1 object")
    for field in ("run_id", "group_id", "recipe_family"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise ValueError(f"Missing nonempty {field}")
    if record.get("experiment_type") not in EXPERIMENT_TYPES:
        raise ValueError("Invalid experiment_type")
    for field in ("source", "model", "dataset", "recipe", "metric", "budget", "outcome", "provenance"):
        if not isinstance(record.get(field), dict):
            raise ValueError(f"Missing object {field}")
    for field in ("name", "url", "revision", "artifact_sha256", "license"):
        if not isinstance(record["source"].get(field), str) or not record["source"][field]:
            raise ValueError(f"Missing source.{field}")
    digest = record["source"]["artifact_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("source.artifact_sha256 must be lowercase SHA256")
    for obj, fields in (("model", ("family",)), ("dataset", ("name", "version", "tokenizer")), ("metric", ("name", "split", "unit"))):
        for field in fields:
            if not isinstance(record[obj].get(field), str) or not record[obj][field]:
                raise ValueError(f"Missing {obj}.{field}")
    if record["metric"].get("direction") not in {"min", "max"}:
        raise ValueError("Metric direction must be min or max")
    if not isinstance(record["budget"].get("axis"), str) or not record["budget"]["axis"]:
        raise ValueError("Missing budget.axis")
    planned = record["budget"].get("planned")
    if planned is not None and (not _finite(planned) or planned <= 0):
        raise ValueError("Planned budget must be positive or null")
    n = record["model"].get("parameter_count")
    if n is not None and (not _finite(n) or n <= 0):
        raise ValueError("Parameter count must be positive or null")
    if record["outcome"].get("status") not in STATUSES:
        raise ValueError("Invalid outcome.status")
    value = record["outcome"].get("value")
    if value is not None and not _finite(value):
        raise ValueError("Outcome must be finite or null")
    if record["provenance"].get("kind") not in {"measured", "synthetic", "derived"}:
        raise ValueError("Invalid provenance.kind")
    curve = record.get("curve")
    if not isinstance(curve, list):
        raise ValueError("curve must be a list")
    last = -math.inf
    for point in curve:
        if not isinstance(point, dict) or not _finite(point.get("step")) or not _finite(point.get("value")):
            raise ValueError("Curve points must have finite step/value")
        if point["step"] < 0 or point["step"] <= last:
            raise ValueError("Curve steps must be nonnegative and strictly increasing")
        last = point["step"]
    # Reject non-finite nested recipe/metadata too: valid JSON is a portable contract.
    canonical_hash(record)
    return record


def task_key(record):
    identity = {"source": record["source"]["name"], "experiment_type": record["experiment_type"],
                "model_family": record["model"]["family"], "dataset": record["dataset"],
                "metric": record["metric"], "budget_axis": record["budget"]["axis"]}
    return canonical_hash(identity)[:24]


def recipe_id(record):
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items() if k.lower() not in {"seed", "random_seed", "run_id", "trial_id", "replicate"}}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj
    return canonical_hash({"task": task_key(record), "model": record["model"], "recipe": clean(record["recipe"]), "budget": record["budget"]})


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield validate_record(json.loads(line))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with open(temp, "w", encoding="utf-8") as f:
            for record in records:
                validate_record(record)
                f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temp, path)
