"""Pinned, audited ingestion of the public NCPL learning-curve corpus.

The released corpus excludes failed runs and has two different loss targets.
It is observational forecasting data, not intervention supervision.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .schema import canonical_hash, validate_record, write_jsonl

REPO = "zhqwqwq/NCPL-Pretraining-Logs"
PARTS = ("marin", "steplaw")
MAX_BYTES = 64 * 1024 * 1024


def download(url: str, target: Path, *, max_bytes: int = MAX_BYTES) -> dict:
    """Atomic, bounded download. Existing files are never overwritten."""
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(3):
        temporary = None
        try:
            request = Request(url, headers={"User-Agent": "tdmodel-research/0.1"})
            with urlopen(request, timeout=45) as response:
                declared = response.headers.get("Content-Length")
                if declared and int(declared) > max_bytes:
                    raise ValueError(f"Artifact exceeds byte cap: {url}")
                digest = hashlib.sha256()
                count = 0
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    while block := response.read(1024 * 1024):
                        count += len(block)
                        if count > max_bytes:
                            raise ValueError(f"Artifact exceeds byte cap: {url}")
                        stream.write(block)
                        digest.update(block)
                    stream.flush()
                    os.fsync(stream.fileno())
            # Hard-link publication refuses a concurrent overwrite, unlike replace().
            os.link(temporary, target)
            temporary.unlink()
            return {"url": url, "sha256": digest.hexdigest(), "bytes": count,
                    "path": str(target)}
        except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                raise
            if attempt < 2:
                time.sleep(0.25 * (2 ** attempt))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Download failed after three attempts: {url}") from last_error


def resolve_revision(repo: str, revision: str | None = None) -> tuple[str, dict]:
    """Resolve even a moving ref to its immutable Hugging Face commit."""
    suffix = "/revision/" + quote(revision, safe="") if revision else ""
    request = Request(f"https://huggingface.co/api/datasets/{repo}{suffix}",
                      headers={"User-Agent": "tdmodel-research/0.1"})
    with urlopen(request, timeout=30) as response:
        payload = response.read(1024 * 1024 + 1)
    if len(payload) > 1024 * 1024:
        raise ValueError("Repository metadata exceeds byte cap")
    data = json.loads(payload)
    sha = data.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40,64}", sha):
        raise ValueError("Source did not provide an immutable commit identifier")
    return sha, data.get("cardData") or {}


def copy_local(path: Path, target: Path) -> dict:
    """Fixture/import path with the same size/hash guarantees as downloads."""
    if target.exists():
        raise FileExistsError(target)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Local artifact exceeds byte cap")
    raw = path.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        out.write(raw)
    return {"url": path.resolve().as_uri(), "path": str(target),
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def curve_points(steps, values) -> list[dict]:
    if not isinstance(steps, list) or not isinstance(values, list) or len(steps) != len(values):
        raise ValueError("Curve arrays missing or length mismatch")
    points = []
    previous = -math.inf
    for step, value in zip(steps, values):
        if not finite_number(step) or not finite_number(value) or step < 0 or step <= previous:
            raise ValueError("Curve has invalid/nonfinite/nonincreasing points")
        points.append({"step": float(step), "value": float(value)})
        previous = step
    if not points:
        raise ValueError("Empty curve")
    return points


def _family_config(conf: dict) -> dict:
    # Token-budget variants of otherwise identical runs can share trajectory prefixes.
    return {k: v for k, v in conf.items()
            if k not in {"data size", "source"} and not re.search(r"seed|run.?id", k, re.I)}


def normalize_row(row: dict, part: str, source: dict) -> dict:
    if part not in PARTS:
        raise ValueError(f"Unknown NCPL partition: {part}")
    conf = row.get("conf")
    if not isinstance(conf, dict) or not isinstance(row.get("name"), str) or not row["name"]:
        raise ValueError("Missing run name/configuration")
    parameter_millions = conf.get("model size")
    if not finite_number(parameter_millions) or parameter_millions <= 0:
        raise ValueError("Invalid model-size field")
    steps_key, loss_key = (("c4en_steps", "c4en_losses") if part == "marin"
                           else ("smoothed_loss_steps", "smoothed_loss"))
    curve = curve_points(row.get(steps_key), row.get(loss_key))
    final = row.get("final_loss")
    if not finite_number(final):
        raise ValueError("Invalid final loss")
    name = "c4_en_loss" if part == "marin" else "smoothed_training_loss"
    recipe = {k.replace(" ", "_"): v for k, v in conf.items()
              if k not in {"model size", "source", "num layers", "num heads", "hidden dim"}}
    if "data_size" in recipe:
        recipe["training_tokens_billions"] = recipe.pop("data_size")
    seeds = {k: v for k, v in conf.items() if "seed" in k.lower()}
    record = {
        "schema_version": 1,
        "run_id": f"ncpl-{part}:{row['name']}:{name}",
        "group_id": f"ncpl-{part}:" + canonical_hash(_family_config(conf)),
        "parent_run_id": None,
        "source": dict(source, name=f"ncpl-{part}"),
        "experiment_type": "pretraining",
        "model": {"family": f"ncpl-{part}-transformer", "parameter_count": round(parameter_millions * 1e6),
                  "layers": conf.get("num layers"), "heads": conf.get("num heads"),
                  "hidden_dimension": conf.get("hidden dim")},
        "dataset": {"name": f"{part}-pretraining-corpus-unspecified", "version": "unknown", "tokenizer": "unknown"},
        "recipe": recipe,
        "recipe_family": str(conf.get("optimizer") or "unknown"),
        "metric": {"name": name, "split": "validation" if part == "marin" else "train",
                   "direction": "min", "unit": "nats_per_token"},
        "budget": {"axis": "steps", "planned": None},
        "curve": curve,
        "outcome": {"status": "unknown", "value": float(final)},
        "provenance": {"kind": "measured", "filtered_failures": True, "checkpoint_state": "none"},
        "metadata": {"original_run_name": row["name"], "original_source": row.get("source"),
                     "reported_max_step": row.get("max_step"), "seed_fields": seeds,
                     "outcome_completion_not_certified": True,
                     "final_minus_last_curve": float(final) - curve[-1]["value"],
                     "downstream_metrics_present": bool(row.get("final_downstream")),
                     "grouping": "config excluding seed and token budget; no known parent links"},
    }
    return validate_record(record)


def fetch_and_normalize(output_dir: Path, *, revision: str | None = None,
                        local_files: dict[str, Path] | None = None) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / p).exists() for p in ("records.jsonl", "manifest.json", "raw")):
        raise FileExistsError(f"Use a fresh output directory: {output_dir}")
    if local_files is not None:
        if set(local_files) != set(PARTS):
            raise ValueError(f"local_files must contain {PARTS}")
        resolved, card = revision or "local-fixture", {}
    else:
        resolved, card = resolve_revision(REPO, revision)
    license_name = card.get("license") or "unspecified"
    records, artifacts, rejections = [], [], []
    counts, missing, optimizer_counts = Counter(), Counter(), Counter()
    duplicate_count = 0
    seen = {}
    for part in PARTS:
        target = output_dir / "raw" / part / "train.jsonl"
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{resolved}/{part}/train.jsonl"
        artifact = (copy_local(Path(local_files[part]), target) if local_files is not None
                    else download(url, target))
        artifacts.append(artifact)
        source = {"url": url if local_files is None else artifact["url"], "revision": resolved,
                  "artifact_sha256": artifact["sha256"], "license": license_name}
        with target.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                counts[part + ":raw_rows"] += 1
                try:
                    row = json.loads(line)
                    rec = normalize_row(row, part, source)
                    digest = canonical_hash(rec)
                    if rec["run_id"] in seen:
                        if seen[rec["run_id"]] != digest:
                            raise ValueError("Conflicting duplicate run identifier")
                        duplicate_count += 1
                        continue
                    seen[rec["run_id"]] = digest
                    records.append(rec)
                    counts[part + ":normalized_records"] += 1
                    optimizer_counts[part + ":" + rec["recipe_family"]] += 1
                    if not rec["metadata"]["seed_fields"]:
                        missing[part + ":seed_unknown"] += 1
                    for key, value in rec["recipe"].items():
                        if value is None:
                            missing[part + ":recipe:" + key] += 1
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    rejections.append({"partition": part, "line": line_number, "reason": str(exc)})
    write_jsonl(output_dir / "records.jsonl", records)
    manifest = {"schema_version": 1, "source": REPO, "revision": resolved,
                "collected_at": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts,
                "license": license_name, "counts": dict(counts), "records": len(records),
                "groups": len({r["group_id"] for r in records}), "duplicate_rows_excluded": duplicate_count,
                "rejected_rows": rejections, "missingness": dict(missing),
                "optimizers": dict(optimizer_counts),
                "records_sha256": hashlib.sha256((output_dir / "records.jsonl").read_bytes()).hexdigest(),
                "limitations": ["Observational logs; no controlled intervention labels or checkpoint state.",
                    "Source removed unstable, diverged and prematurely terminated runs.",
                    "Marin C4-en evaluation loss and StepLaw smoothed training loss are different targets.",
                    "Seed/parent linkage and exact dataset/tokenizer identity are not provided in this export.",
                    "Source code licensing is distinct from dataset licensing; dataset license unspecified unless declared.",
                    "Only the primary loss metric is normalized; downstream evaluations remain in pinned raw files.",
                    "Unknown outcome status means observed endpoint, not certified completion."]}
    with (output_dir / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest
