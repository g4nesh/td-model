"""Stream original PD1 and LCBench measured logs into the shared run schema.

No pickle loading, surrogate evaluation, epoch renumbering, metric scaling,
failure imputation, or completion inference from the last observed point.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tarfile
import time
import urllib.request
import zipfile

from tdmodel.schema import canonical_hash, file_sha256, validate_record

CATALOG = Path(__file__).resolve().parents[1] / "catalog/benchmark_sources.json"
DEFAULT_METRICS = {
    "pd1": ("valid/ce_loss", "valid/error_rate"),
    "lcbench": ("Train/val_cross_entropy", "Train/val_balanced_accuracy"),
}
METRICS = {
    "valid/ce_loss": ("cross_entropy", "validation", "min", "source_native_cross_entropy"),
    "valid/error_rate": ("error_rate", "validation", "min", "fraction"),
    "train/ce_loss": ("cross_entropy", "train", "min", "source_native_cross_entropy"),
    "train/error_rate": ("error_rate", "train", "min", "fraction"),
    "test/ce_loss": ("cross_entropy", "test", "min", "source_native_cross_entropy"),
    "test/error_rate": ("error_rate", "test", "min", "fraction"),
    "Train/val_cross_entropy": ("cross_entropy", "validation", "min", "source_native_cross_entropy"),
    "Train/val_balanced_accuracy": ("balanced_accuracy", "validation", "max", "fraction"),
    "Train/val_accuracy": ("accuracy", "validation", "max", "percent"),
    "Train/train_cross_entropy": ("cross_entropy", "train", "min", "source_native_cross_entropy"),
    "Train/train_accuracy": ("accuracy", "train", "max", "percent"),
    "Train/test_cross_entropy": ("cross_entropy", "test", "min", "source_native_cross_entropy"),
    "Train/test_balanced_accuracy": ("balanced_accuracy", "test", "max", "fraction"),
    "Train/test_result": ("accuracy", "test", "max", "percent"),
}


def download_atomic(url, path, *, max_bytes, expected_size=None, expected_md5=None):
    """Bounded HTTP download; existing cache is verified, never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_name(path.name + ".download-part")
        if temporary.exists():
            raise FileExistsError(temporary)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=90) as response, temporary.open("xb") as dest:
                    declared = response.headers.get("Content-Length")
                    if declared and int(declared) > max_bytes:
                        raise ValueError("Declared download exceeds byte cap")
                    size = 0
                    while block := response.read(1024 * 1024):
                        size += len(block)
                        if size > max_bytes:
                            raise ValueError("Download exceeds byte cap")
                        dest.write(block)
                if expected_size is not None and size != expected_size:
                    raise ValueError("Downloaded size differs from source manifest")
                # Publish atomically without replacing a concurrently-created file.
                os.link(temporary, path)
                temporary.unlink()
                break
            except (OSError, ValueError):
                temporary.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    if path.stat().st_size > max_bytes:
        raise ValueError("Cached download exceeds byte cap")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError("Cached size differs from source manifest")
    if expected_md5:
        digest = hashlib.md5()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_md5:
            raise ValueError("Artifact MD5 differs from publisher checksum")
    return file_sha256(path)


class _JSONStream:
    """Incremental stdlib JSON decoder, keeping at most one run in memory."""
    def __init__(self, stream, chunk_size=65536):
        self.stream, self.chunk_size = stream, chunk_size
        self.buffer, self.pos, self.eof = "", 0, False
        self.decoder = json.JSONDecoder()

    def fill(self):
        self.buffer = self.buffer[self.pos:]
        self.pos = 0
        chunk = self.stream.read(self.chunk_size)
        self.buffer += chunk
        self.eof = not chunk
        if len(self.buffer) > 64 * 1024 * 1024:
            raise ValueError("JSON item exceeds 64 MiB parsing cap")

    def peek(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos].isspace():
                self.pos += 1
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if self.eof:
                return ""
            self.fill()

    def expect(self, char):
        if self.peek() != char:
            raise ValueError(f"Expected JSON delimiter {char!r}")
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
                # A numeric token can straddle a read boundary.
                if end == len(self.buffer) and not self.eof:
                    self.fill()
                    continue
                self.pos = end
                return value
            except json.JSONDecodeError:
                if self.eof:
                    raise
                self.fill()


def iter_lcbench(stream):
    """Yield (dataset, source configuration ID, raw run) from nested JSON."""
    reader = _JSONStream(stream)
    reader.expect("{")
    while reader.peek() != "}":
        dataset = reader.value()
        reader.expect(":")
        reader.expect("{")
        while reader.peek() != "}":
            config_id = reader.value()
            reader.expect(":")
            run = reader.value()
            if not isinstance(run, dict):
                raise ValueError("LCBench run must be an object")
            yield dataset, str(config_id), run
            if reader.peek() != ",":
                break
            reader.expect(",")
        reader.expect("}")
        if reader.peek() != ",":
            break
        reader.expect(",")
    reader.expect("}")
    if reader.peek():
        raise ValueError("Unexpected trailing JSON content")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clean(obj):
    """Make non-metric source metadata portable; record null instead of NaN."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _without_seed(recipe):
    return {k: v for k, v in recipe.items()
            if k.lower() not in {"seed", "rng_seed", "random_seed", "replicate"}}


def _curve(steps, values, audit, identity):
    if not isinstance(steps, list) or not isinstance(values, list):
        audit({**identity, "reason": "missing_or_nonarray_curve"})
        return []
    if len(steps) != len(values):
        audit({**identity, "reason": "unaligned_arrays", "step_count": len(steps), "value_count": len(values)})
        return []
    curve, previous = [], -math.inf
    for index, (step, value) in enumerate(zip(steps, values)):
        if not _finite(step) or not _finite(value):
            audit({**identity, "reason": "nonfinite_or_missing_point", "index": index,
                   "raw_step": repr(step), "raw_value": repr(value)})
            continue
        if step < 0 or step <= previous:
            audit({**identity, "reason": "nonincreasing_step", "index": index, "step": step})
            continue
        curve.append({"step": float(step), "value": float(value)})
        previous = step
    return curve


def normalize_run(raw, *, source, artifact_id, row_id, metrics=None,
                  dataset_name=None, audit=None):
    """Normalize a local raw run. Audit callback receives every rejected point."""
    events = []
    emit = audit if audit is not None else events.append
    name = source["name"]
    metrics = DEFAULT_METRICS[name] if metrics is None else metrics
    if name == "lcbench":
        recipe = _clean(dict(raw["config"]))
        results, logs = raw.get("results", {}), raw["log"]
        model = {"family": str(recipe.get("network", "shapedmlpnet")),
                 "parameter_count": results.get("model_parameters")}
        dataset = {"name": dataset_name, "version": f"openml-task-{results.get('OpenML_task_id', 'unknown')}", "tokenizer": "not_applicable"}
        steps = logs.get("epoch")
        planned = results.get("budget")
        axis = "logged_epoch"
        status = "unknown"
        metadata = {"source_config_id": str(row_id), "seed": results.get("seed"),
                    "instances": results.get("instances"), "classes": results.get("classes"),
                    "features": results.get("features"), "test_split": results.get("test_split"),
                    "epoch_semantics": "Unmodified source epoch labels; release may include initial and final evaluations beyond nominal training budget."}
    elif name == "pd1":
        recipe = _clean({k[4:]: v for k, v in raw.items() if k.startswith("hps.") and v is not None})
        model = {"family": str(raw.get("model", "unknown")), "parameter_count": None}
        dataset = {"name": str(raw.get("dataset", "unknown")), "version": "pd1-2022-release", "tokenizer": "unknown"}
        logs, steps, planned, axis = raw, raw.get("global_step"), None, "optimizer_steps"
        source_status = str(raw.get("status", "unknown"))
        status = {"done": "completed", "completed": "completed", "complete": "completed", "success": "completed",
                  "failed": "failed", "diverged": "failed", "divergent": "failed",
                  "incomplete": "censored"}.get(source_status.lower(), "unknown")
        metadata = {"source_status": source_status, "source_trial_dir": raw.get("trial_dir"),
                    "source_study_group": raw.get("study_group"), "seed": recipe.get("rng_seed"),
                    "source_row": row_id, "artifact_member": artifact_id}
    else:
        raise ValueError(f"Unsupported benchmark {name}")
    if planned is not None and (not _finite(planned) or planned <= 0):
        planned = None
    if model["parameter_count"] is not None and (not _finite(model["parameter_count"]) or model["parameter_count"] <= 0):
        model["parameter_count"] = None
    # Deliberately independent of artifact, metric, phase, row ID and seed.
    # Repeated configurations across raw partitions therefore stay together.
    group = canonical_hash({"dataset": dataset, "model": model, "recipe": _without_seed(recipe)})
    identity = canonical_hash({"artifact": artifact_id, "row": str(row_id), "dataset": dataset["name"]})
    records = []
    for metric in metrics:
        if metric not in METRICS:
            raise ValueError(f"Unknown metric {metric}")
        curve_events = []
        def point_audit(event):
            curve_events.append(event)
            emit(event)
        values = logs.get(metric)
        curve = _curve(steps, values, point_audit, {"source": name, "row": str(row_id), "artifact": artifact_id, "metric": metric})
        endpoint_available = bool(curve and isinstance(values, list) and values
                                  and isinstance(steps, list) and steps
                                  and _finite(values[-1]) and _finite(steps[-1])
                                  and curve[-1]["step"] == steps[-1]
                                  and curve[-1]["value"] == values[-1])
        met_name, split, direction, unit = METRICS[metric]
        record = {"schema_version": 1, "run_id": f"{name}:{identity}:{metric}",
                  "group_id": f"{name}:{group}", "parent_run_id": None,
                  "source": dict(source), "experiment_type": "supervised_benchmark",
                  "model": model, "dataset": dataset, "recipe": recipe,
                  "recipe_family": str(recipe.get("optimizer", "unknown")),
                  "metric": {"name": met_name, "split": split, "direction": direction, "unit": unit},
                  "budget": {"axis": axis, "planned": planned}, "curve": curve,
                  "outcome": {"status": status, "value": curve[-1]["value"] if endpoint_available else None},
                  "provenance": {"kind": "measured", "filtered_failures": False, "checkpoint_state": "none"},
                  "metadata": {**_clean(metadata), "source_metric": metric,
                               "ingestion_rejections": len(curve_events), "source_endpoint_available": endpoint_available}}
        if audit is None and events:
            record["metadata"]["ingestion_audit"] = list(events)
        records.append(validate_record(record))
    return records


def _iter_artifact(name, path):
    if name == "lcbench":
        with zipfile.ZipFile(path) as archive:
            members = [i for i in archive.infolist() if i.filename.endswith(".json")]
            if len(members) != 1 or members[0].file_size > 2_000_000_000:
                raise ValueError("Unexpected LCBench zip contents or expansion size")
            with archive.open(members[0]) as raw, io.TextIOWrapper(raw, encoding="utf-8") as stream:
                for dataset, row_id, run in iter_lcbench(stream):
                    yield members[0].filename, row_id, dataset, run
    else:
        with tarfile.open(path, "r:gz") as archive:
            members = sorted((m for m in archive.getmembers() if m.isfile() and m.name.endswith(".jsonl.gz")), key=lambda m: m.name)
            if not members:
                raise ValueError("PD1 archive has no JSONL members")
            for member in members:
                if member.size > 1_000_000_000:
                    raise ValueError("PD1 member exceeds byte cap")
                # Stream without writing any archive paths to disk.
                with archive.extractfile(member) as packed, gzip.open(packed, "rt", encoding="utf-8") as stream:
                    for row_id, line in enumerate(stream):
                        if len(line) > 64 * 1024 * 1024:
                            raise ValueError("PD1 run exceeds parsing cap")
                        if line.strip():
                            yield member.name, row_id, None, json.loads(line)


def fetch_and_normalize(output_dir: Path, *, sources=("pd1", "lcbench"),
                        max_download_bytes=650_000_000, local_artifacts=None,
                        metrics=None, max_runs_per_source=None) -> dict:
    """Fetch measured releases and write records.jsonl/manifest.json/audit.jsonl.

    local_artifacts maps source names to original archive Paths for offline use.
    Metrics optionally maps each source to its raw metric field names. Limiting
    runs is deterministic source order and recorded as partial coverage.
    Existing completed outputs raise FileExistsError rather than overwriting.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("records.jsonl", "manifest.json", "audit.jsonl"):
        if (output_dir / filename).exists():
            raise FileExistsError(output_dir / filename)
    catalog = json.loads(CATALOG.read_text())["sources"]
    if not sources or any(name not in catalog for name in sources) or len(set(sources)) != len(sources):
        raise ValueError("Expected unique known benchmark sources")
    if max_runs_per_source is not None and max_runs_per_source < 1:
        raise ValueError("max_runs_per_source must be positive")
    total_size = sum(catalog[name]["size_bytes"] for name in sources if not local_artifacts or name not in local_artifacts)
    if total_size > max_download_bytes:
        raise ValueError("Selected downloads exceed aggregate byte cap")
    manifest = {"schema_version": 1, "sources": {}, "counts": {},
                "limitations": ["Passive measured training curves, not counterfactual intervention labels.",
                                "No model or optimizer checkpoints are provided by this adapter.",
                                "Only requested metrics are emitted; raw source logs are retained.",
                                "Outcome unknown means the observed endpoint is not certified completed.",
                                "Invalid points are rejected and individually recorded in audit.jsonl; failures are not imputed."]}
    counts, audit_counts = Counter(), Counter()
    temp_records, temp_audit = output_dir / "records.jsonl.part", output_dir / "audit.jsonl.part"
    with temp_records.open("x", encoding="utf-8") as dest, temp_audit.open("x", encoding="utf-8") as audit_file:
        def audit(event):
            audit_counts[event["reason"]] += 1
            audit_file.write(json.dumps(event, allow_nan=False) + "\n")
        for name in sources:
            spec = catalog[name]
            local = bool(local_artifacts and name in local_artifacts)
            path = Path(local_artifacts[name]) if local else output_dir / "raw" / spec["filename"]
            digest = file_sha256(path) if local else download_atomic(spec["url"], path, max_bytes=spec["size_bytes"], expected_size=spec["size_bytes"], expected_md5=spec["md5"])
            source = {k: spec[k] for k in ("url", "revision", "license")}
            source.update(name=name, artifact_sha256=digest)
            tasks, groups, stats = set(), set(), Counter()
            for member, row, dataset, raw in _iter_artifact(name, path):
                if max_runs_per_source is not None and stats["raw_runs"] >= max_runs_per_source:
                    break
                stats["raw_runs"] += 1
                records = normalize_run(raw, source=source, artifact_id=member, row_id=row,
                                        dataset_name=dataset, metrics=(metrics or {}).get(name), audit=audit)
                for record in records:
                    dest.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                    stats["metric_records"] += 1
                    stats["curve_points"] += len(record["curve"])
                    stats["empty_curves"] += not bool(record["curve"])
                    stats["status_" + record["outcome"]["status"]] += 1
                    tasks.add((record["dataset"]["name"], record["model"]["family"]))
                    groups.add(record["group_id"])
            counts.update(stats)
            manifest["sources"][name] = {**source, "artifact_path": str(path.resolve()), "size_bytes": path.stat().st_size,
                "local_artifact": local, "metrics": list((metrics or {}).get(name, DEFAULT_METRICS[name])),
                "counts": dict(stats), "unique_config_groups": len(groups), "dataset_model_pairs": sorted(tasks),
                "run_limit": max_runs_per_source, "coverage": "bounded_prefix" if max_runs_per_source else "full_artifact"}
    os.link(temp_records, output_dir / "records.jsonl")
    temp_records.unlink()
    os.link(temp_audit, output_dir / "audit.jsonl")
    temp_audit.unlink()
    manifest["counts"] = dict(counts)
    manifest["audit_counts"] = dict(audit_counts)
    manifest["records_sha256"] = file_sha256(output_dir / "records.jsonl")
    manifest["audit_sha256"] = file_sha256(output_dir / "audit.jsonl")
    with (output_dir / "manifest.json").open("x") as output:
        output.write(json.dumps(manifest, indent=2) + "\n")
    return manifest
