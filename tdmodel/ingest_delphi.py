"""Ingest measured Delphi figure data; never treat fitted curves as training runs."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from .schema import canonical_hash, validate_record, write_jsonl
from .ingest_ncpl import copy_local, download, finite_number, resolve_revision

REPO = "marin-community/delphi-blog-data"
PARTS = ("first-ladder", "delphi-ladder", "lucky-seeds", "overtraining-forecast",
         "hparam-scaling", "mmlu-emergence")
DERIVED_KINDS = {"fit", "optimum", "forecast", "prediction"}


def load_rows(path: Path) -> list[dict]:
    """Parquet in production; JSONL fixtures require no optional dependencies."""
    if path.suffix == ".jsonl":
        with path.open() as stream:
            return [json.loads(line) for line in stream if line.strip()]
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Delphi Parquet ingestion requires the optional pyarrow package") from exc
    return pq.read_table(path).to_pylist()


def normalize_row(row: dict, part: str, source: dict) -> dict:
    if row.get("kind") in DERIVED_KINDS:
        raise ValueError("Derived fit/optimum/forecast is not a measured run")
    hparam = part == "hparam-scaling"
    if part == "mmlu-emergence":
        raise ValueError("Benchmark summary lacks training recipe/model linkage")
    if not hparam and row.get("kind") not in {"isoflop", "held_out"}:
        raise ValueError("Unknown row kind; measurement status not established")
    name = row.get("id") if hparam else row.get("run_name")
    if not isinstance(name, str) or not name:
        raise ValueError("Missing stable run identifier")
    if hparam:
        metric_name = "paloma_macro_loss"
        value = row.get(metric_name)
        step = row.get("train_length")
        if not finite_number(step) or step <= 0:
            raise ValueError("Missing/invalid training step horizon")
        recipe = {k: row.get(k) for k in ("batch_size", "seq_len", "lr", "adam_lr", "epsilon",
                                         "beta1", "beta2", "max_grad_norm", "z_loss_weight")}
        recipe["learning_rate"] = recipe.pop("lr")
        recipe["optimizer"] = "unspecified"
        model = {"family": "delphi-hparam-transformer-unspecified", "parameter_count": None,
                 "hidden_dimension": row.get("hidden_dim")}
        budget = {"axis": "steps", "planned": float(step)}
        family = "delphi-hparam"
        group_config = {"model": model, "recipe": recipe, "budget": budget}
    else:
        metric_name = "delphi_reported_loss"
        value = row.get("loss")
        params = row.get("params")
        if not finite_number(params) or params <= 0:
            raise ValueError("Missing/invalid parameter count")
        if not finite_number(row.get("total_gflops")) or row["total_gflops"] <= 0:
            raise ValueError("Missing/invalid measured compute")
        step = float(row["total_gflops"]) * 1e9
        quantizer = row.get("quantizer") or "unknown"
        optimizer = ("adamh" if "AdamH" in quantizer else
                     "cautious_adamc" if "AdamC" in quantizer else "unspecified")
        recipe = {"optimizer": optimizer, "scaling_recipe": quantizer}
        # Width/depth/batch tokens are explicit components of documented run names.
        match = re.search(r"-d(\d+)-L(\d+)-B(\d+)(?:-|$)", name)
        model = {"family": "delphi-qwen3", "parameter_count": round(params)}
        if match:
            model.update(hidden_dimension=int(match[1]), layers=int(match[2]))
            recipe["batch_size"] = int(match[3])
        planned = row.get("C_nom") or row.get("gflops_bucket_flops")
        planned = float(planned) if finite_number(planned) and planned > 0 else None
        budget = {"axis": "flops", "planned": planned}
        family = optimizer
        # Same configuration at a common prescribed compute budget, across seeds.
        group_config = {"model": {"parameter_count": round(params)}, "recipe": recipe, "budget": budget}
    if not finite_number(value):
        raise ValueError("Nonfinite/missing measured endpoint")
    state = row.get("state")
    status = {"finished": "completed", "crashed": "failed", "failed": "failed",
              "killed": "censored", "running": "censored"}.get(state, "unknown")
    source_name = "delphi-hparam" if hparam else "delphi-ladder"
    record = {
        "schema_version": 1, "run_id": f"{source_name}:{name}:{metric_name}",
        "group_id": source_name + ":" + canonical_hash(group_config), "parent_run_id": None,
        "source": dict(source, name=source_name), "experiment_type": "pretraining",
        "model": model,
        "dataset": {"name": "delphi-training-mixture" if not hparam else "delphi-hparam-corpus-unspecified",
                    "version": "unknown", "tokenizer": "llama3-unspecified-revision" if not hparam else "unknown"},
        "recipe": recipe, "recipe_family": family,
        "metric": {"name": metric_name, "split": "validation", "direction": "min",
                   "unit": "reported_loss"},
        "budget": budget, "curve": [{"step": float(step), "value": float(value)}],
        "outcome": {"status": status, "value": float(value)},
        "provenance": {"kind": "measured", "filtered_failures": False, "checkpoint_state": "none"},
        "metadata": {"original_run_name": name, "source_partitions": [part],
                     "wandb_url": row.get("wandb_url"), "source_kind": row.get("kind"),
                     "source_state": state, "reported_seed": row.get("seed"),
                     "observed_tokens": row.get("tokens"), "endpoint_only": True,
                     "display_name": row.get("name") if hparam else None,
                     "failure_population_completeness": "unknown",
                     "metric_definition": "paloma_macro_loss column" if hparam else "loss column; exact evaluation identity not embedded",
                     "source_identity_note": "hparam id is authoritative; display name may differ" if hparam else None},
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
    records, artifacts, exclusions, duplicates = {}, [], [], []
    counts, missing, kind_counts = Counter(), Counter(), Counter()
    for part in PARTS:
        suffix = Path(local_files[part]).suffix if local_files is not None else ".parquet"
        target = output_dir / "raw" / (part + suffix)
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{resolved}/{part}/train.parquet"
        artifact = (copy_local(Path(local_files[part]), target) if local_files is not None
                    else download(url, target))
        artifacts.append(artifact)
        source = {"url": url if local_files is None else artifact["url"], "revision": resolved,
                  "artifact_sha256": artifact["sha256"], "license": license_name}
        for index, row in enumerate(load_rows(target)):
            counts[part + ":raw_rows"] += 1
            kind_counts[str(row.get("kind") or "hparam-measurement")] += 1
            try:
                rec = normalize_row(row, part, source)
                run_id = rec["run_id"]
                if run_id in records:
                    old = records[run_id]
                    if old["curve"] != rec["curve"] or old["recipe"] != rec["recipe"] or old["model"] != rec["model"]:
                        raise ValueError("Conflicting repeated measurement")
                    old["metadata"]["source_partitions"].append(part)
                    old["metadata"].setdefault("additional_artifacts", []).append(source)
                    duplicates.append({"run_id": run_id, "partition": part, "row": index})
                    continue
                records[run_id] = rec
                counts[part + ":normalized_records"] += 1
                if rec["model"]["parameter_count"] is None:
                    missing["parameter_count"] += 1
                if row.get("seed") is None:
                    missing["seed_unknown"] += 1
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                kind = "derived" if row.get("kind") in DERIVED_KINDS else "unsuitable_or_invalid"
                exclusions.append({"partition": part, "row": index, "kind": kind, "reason": str(exc)})
    write_jsonl(output_dir / "records.jsonl", records.values())
    manifest = {"schema_version": 1, "source": REPO, "revision": resolved,
                "collected_at": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts,
                "license": license_name, "counts": dict(counts), "records": len(records),
                "groups": len({r["group_id"] for r in records.values()}), "kind_counts": dict(kind_counts),
                "missingness": dict(missing), "excluded_rows": exclusions, "duplicate_rows": duplicates,
                "statuses": dict(Counter(r["outcome"]["status"] for r in records.values())),
                "records_sha256": hashlib.sha256((output_dir / "records.jsonl").read_bytes()).hexdigest(),
                "limitations": ["Endpoint summaries, not learning curves or full telemetry; no prefix features can be formed.",
                    "Fitted optima/curves are excluded and explicitly counted as derived.",
                    "Benchmark-only summaries lack reliable training config/model links and are retained only in raw files.",
                    "Hyperparameter sweep omits parameter count, exact architecture and optimizer identity.",
                    "Repeated figure rows are deduplicated by stable run identifier and checked for conflicts.",
                    "Full training configuration and precise evaluation recipe are not embedded in all rows.",
                    "Dataset license unspecified unless declared; repository code license is separate.",
                    "Observed failures are retained but completeness of source failure population is unknown."]}
    with (output_dir / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest
