"""Task-specific numerical baselines for observed-endpoint forecasting.

This module never interprets passive logs as causal intervention examples. A
query horizon is part of the prediction request. Offline evaluation uses the
last observed coordinate as that horizon, explicitly including records whose
planned completion is unknown. It cannot certify completion or failure risk.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


FEATURE_SETS = ("config", "prefix", "combined")
MODELS = ("dummy", "nearest", "ridge", "hist", "mlp")
_FORBIDDEN = re.compile(
    r"(^|[_. /-])(seed|id|name|url|path|loss|accuracy|score|metric|outcome|"
    r"final|best|result|elapsed|duration|runtime|walltime|timestamp)([_. /-]|$)",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _flatten_recipe(obj: dict, prefix: str = "recipe") -> dict[str, float | str]:
    """Expose configuration scalars, never arbitrary metadata or result keys."""
    result: dict[str, float | str] = {}
    for name, value in sorted(obj.items()):
        key = f"{prefix}.{name}"
        if _FORBIDDEN.search(str(name)):
            continue
        if isinstance(value, dict):
            result.update(_flatten_recipe(value, key))
        elif isinstance(value, bool):
            result[key] = float(value)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            result[key] = float(value)
        elif isinstance(value, str) and len(value) <= 128:
            result[key] = value
        elif isinstance(value, (list, tuple)) and len(value) <= 32:
            # Schedules and optimizer betas are configuration, not curve input.
            for index, item in enumerate(value):
                if isinstance(item, (int, float)) and math.isfinite(item):
                    result[f"{key}.{index}"] = float(item)
    return result


def feature_row(
    record: dict,
    *,
    target_step: float,
    prefix_fraction: float = 0.25,
    feature_set: str = "combined",
) -> dict[str, float | str]:
    """Extract only configuration and observations available before a cutoff.

    ``target_step`` is a declared query, not an inferred future duration.
    Changing endpoint values or unseen later measurements cannot change inputs.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}")
    if not 0 < prefix_fraction < 1:
        raise ValueError("prefix_fraction must be strictly between zero and one")
    if not math.isfinite(target_step) or target_step <= 0:
        raise ValueError("Prediction target_step must be finite and positive")
    features: dict[str, float | str] = {"query_horizon": float(target_step)}
    intervention = record.get("experiment_type") == "controlled_intervention"
    if intervention:
        checkpoint_step = record.get("metadata", {}).get("checkpoint_step")
        if not isinstance(checkpoint_step, (int, float)) or not 0 <= checkpoint_step < target_step:
            raise ValueError("Intervention requires checkpoint_step before the target horizon")
        features["checkpoint_step"] = float(checkpoint_step)
        features["remaining_horizon"] = float(target_step - checkpoint_step)
    if feature_set in ("config", "combined"):
        features.update(_flatten_recipe(record.get("recipe", {})))
        for key in ("parameter_count", "layers", "hidden_size", "attention_heads", "context_length"):
            model = record.get("model", {})
            aliases = {"hidden_size": "hidden_dimension", "attention_heads": "heads"}
            value = model.get(key, model.get(aliases.get(key, ""), model.get("width") if key == "hidden_size" else None))
            if isinstance(value, (int, float)) and math.isfinite(value):
                features[f"model.{key}"] = float(value)
        # Identity fields such as source, run ID and model name are not features.
    if feature_set in ("prefix", "combined"):
        cutoff = float(checkpoint_step) if intervention else target_step * prefix_fraction
        curve = record.get("metadata", {}).get("observed_prefix", []) if intervention else record.get("curve", [])
        if intervention and any(float(point["step"]) > cutoff for point in curve):
            raise ValueError("Intervention observed_prefix contains post-action observations")
        observed = [
            (float(point["step"]), float(point["value"]))
            for point in curve
            if float(point["step"]) <= cutoff and float(point["step"]) < target_step
        ]
        if not observed:
            raise ValueError("No observations available before the prefix cutoff")
        observed.sort()
        steps, values = np.asarray(observed, dtype=float).T
        if not np.isfinite(steps).all() or not np.isfinite(values).all():
            raise ValueError("Nonfinite prefix observations")
        if len(steps) > 1 and np.any(np.diff(steps) <= 0):
            raise ValueError("Prefix steps must strictly increase")
        features.update({
            "prefix.count": float(len(values)),
            "prefix.first": float(values[0]),
            "prefix.last": float(values[-1]),
            "prefix.mean": float(values.mean()),
            "prefix.std": float(values.std()),
            "prefix.min": float(values.min()),
            "prefix.max": float(values.max()),
            "prefix.first_step": float(steps[0]),
            "prefix.last_step": float(steps[-1]),
            "prefix.elapsed_fraction": float(steps[-1] / target_step),
        })
        if len(values) > 1:
            centered = steps - steps.mean()
            slope = float(centered @ (values - values.mean()) / (centered @ centered))
            features["prefix.slope"] = slope
            features["prefix.last_slope"] = float((values[-1] - values[-2]) / (steps[-1] - steps[-2]))
            features["prefix.has_slope"] = 1.0
        else:
            features["prefix.slope"] = 0.0
            features["prefix.last_slope"] = 0.0
            features["prefix.has_slope"] = 0.0
        if intervention:
            telemetry = record.get("metadata", {}).get("observed_telemetry", [])
            if any(float(point["step"]) > cutoff for point in telemetry):
                raise ValueError("Intervention telemetry contains post-action observations")
            for name in ("train_loss", "gradient_norm", "weight_norm", "update_norm", "update_to_weight_ratio", "optimizer_moment_norm", "learning_rate"):
                values = [float(point[name]) for point in telemetry if isinstance(point.get(name), (int, float)) and math.isfinite(point[name])]
                if values:
                    features[f"state.{name}.last"] = values[-1]
                    features[f"state.{name}.mean"] = float(np.mean(values))
    return features


class MLPEnsemble(RegressorMixin, BaseEstimator):
    """Small independent MLPs with fixed settings and no held-out test tuning."""

    def __init__(self, seed: int = 17, members: int = 3, max_iter: int = 300):
        self.seed = seed
        self.members = members
        self.max_iter = max_iter

    def fit(self, X, y):
        self.target_mean_ = float(np.mean(y))
        self.target_scale_ = max(float(np.std(y)), 1e-8)
        normalized = (np.asarray(y) - self.target_mean_) / self.target_scale_
        self.models_ = []
        for member in range(self.members):
            model = MLPRegressor(
                hidden_layer_sizes=(64, 32), alpha=0.01,
                max_iter=self.max_iter, early_stopping=False,
                random_state=self.seed + member,
            )
            model.fit(X, normalized)
            self.models_.append(model)
        return self

    def predict(self, X):
        return np.mean([model.predict(X) for model in self.models_], axis=0) * self.target_scale_ + self.target_mean_


class DropConstantFeatures(TransformerMixin, BaseEstimator):
    """Ignore dimensions never varied during fitting, including scale metadata."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.keep_ = np.ptp(X, axis=0) > 0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.keep_] if self.keep_.any() else np.zeros((len(X), 1))


def _pipeline(name: str, seed: int, train_count: int) -> Pipeline:
    if name == "dummy":
        estimator = DummyRegressor(strategy="mean")
    elif name == "nearest":
        estimator = KNeighborsRegressor(n_neighbors=min(3, train_count), weights="distance")
    elif name == "ridge":
        estimator = Ridge(alpha=10.0)
    elif name == "hist":
        estimator = HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=15, learning_rate=0.07,
            l2_regularization=1.0, min_samples_leaf=max(2, min(20, train_count // 10)),
            early_stopping=False, random_state=seed,
        )
    elif name == "mlp":
        estimator = MLPEnsemble(seed=seed)
    else:
        raise ValueError(f"Unknown model {name!r}; choose from {MODELS}")
    return Pipeline([
        ("vectorizer", DictVectorizer(sparse=False)),
        ("drop_constants", DropConstantFeatures()),
        ("scaler", StandardScaler()),
        ("regressor", estimator),
    ])


def group_conformal_radius(
    y_true: Iterable[float], y_pred: Iterable[float], groups: Iterable[str], alpha: float,
) -> dict:
    """Calibrate maxima over validation groups, not correlated prefix rows.

    Insufficient calibration groups produce an unsupported interval instead of
    a spuriously finite confidence bound. Exchangeability under shift is not
    asserted. This interval is simultaneous within an exchangeable new group.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    grouped: dict[str, float] = {}
    for truth, prediction, group in zip(y_true, y_pred, groups, strict=True):
        score = abs(float(truth) - float(prediction))
        grouped[group] = max(grouped.get(group, 0.0), score)
    scores = sorted(grouped.values())
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    radius = scores[rank - 1] if scores and rank <= len(scores) else None
    return {
        "method": "split_conformal_max_absolute_residual_per_validation_group",
        "alpha": alpha, "groups": len(scores), "finite_sample_rank": rank,
        "radius": radius,
        "status": "available" if radius is not None else "insufficient_validation_groups",
        "assumption": "exchangeable independent groups; no arbitrary-shift guarantee",
    }


def _metrics(y: np.ndarray, predicted: np.ndarray, groups: list[str], *, seed: int, bootstrap_samples: int) -> dict:
    errors = predicted - y
    unique_groups = sorted(set(groups))
    indices = {group: np.flatnonzero(np.asarray(groups) == group) for group in unique_groups}
    result = {
        "rows": len(y), "groups": len(unique_groups),
        "mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "group_balanced_mae": float(np.mean([np.abs(errors[ix]).mean() for ix in indices.values()])),
    }
    if bootstrap_samples > 0 and len(unique_groups) > 1:
        rng = np.random.default_rng(seed)
        scores = []
        for _ in range(bootstrap_samples):
            selected = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            sampled = errors[np.concatenate([indices[group] for group in selected])]
            scores.append([np.abs(sampled).mean(), np.sqrt(np.mean(sampled ** 2))])
        intervals = np.quantile(scores, [0.025, 0.975], axis=0)
        result["bootstrap_95pct"] = {
            "unit": "group_id", "replicates": bootstrap_samples,
            "mae": intervals[:, 0].tolist(), "rmse": intervals[:, 1].tolist(),
        }
    return result


def _ranking(examples: list[dict], predicted: np.ndarray, seed: int) -> dict:
    buckets = defaultdict(list)
    for index, example in enumerate(examples):
        # Each call contains one task. Exact horizon matching is intentional.
        buckets[(example["target_step"], example.get("decision_key"))].append(index)
    rng = np.random.default_rng(seed)
    correct = ties = pairs = 0
    regret = []
    comparable_buckets = 0
    harmful = []
    for indices in buckets.values():
        intervention = examples[indices[0]].get("decision_key") is not None
        if len(indices) < 2 or (not intervention and len({examples[index]["group_id"] for index in indices}) < 2):
            continue
        comparable_buckets += 1
        direction = examples[indices[0]]["direction"]
        sign = 1.0 if direction == "min" else -1.0
        chosen = min(indices, key=lambda i: sign * predicted[i])
        best = min(sign * examples[i]["target"] for i in indices)
        regret.append(sign * examples[chosen]["target"] - best)
        if intervention:
            harmful.append(examples[chosen]["target"] < 0)
        if len(indices) <= 142:
            candidate_pairs = [(indices[i], indices[j]) for i in range(len(indices)) for j in range(i + 1, len(indices))]
        else:
            # Fixed bounded sample prevents O(n^2) work on large benchmarks.
            sampled = set()
            for _ in range(20000):
                i, j = sorted(rng.choice(indices, 2, replace=False).tolist())
                sampled.add((i, j))
                if len(sampled) >= 10000:
                    break
            candidate_pairs = sorted(sampled)
        for i, j in candidate_pairs:
            if not intervention and examples[i]["group_id"] == examples[j]["group_id"]:
                continue
            actual = examples[i]["target"] - examples[j]["target"]
            if np.isclose(actual, 0, atol=1e-12, rtol=1e-9):
                continue
            estimated = float(predicted[i] - predicted[j])
            pairs += 1
            if np.isclose(estimated, 0, atol=1e-12, rtol=1e-9):
                ties += 1
            elif actual * estimated > 0:
                correct += 1
    return {
        "definition": "endpoint: same task/horizon across groups; benefit: sibling actions at same parent/checkpoint/horizon",
        "comparable_horizon_buckets": comparable_buckets,
        "pairs": pairs, "prediction_ties": ties,
        "pairwise_accuracy_ties_half": (correct + 0.5 * ties) / pairs if pairs else None,
        "mean_empirical_selection_regret": float(np.mean(regret)) if regret else None,
        "harmful_intervention_fraction": float(np.mean(harmful)) if harmful else None,
        "caveat": "best observed endpoint is a noisy empirical reference, not a causal action oracle",
    }


def run_experiment(
    records_path,
    split_path,
    output_dir,
    *,
    task: str | None = None,
    models: Iterable[str] = ("dummy", "nearest", "ridge", "hist"),
    feature_sets: Iterable[str] = ("config", "prefix", "combined"),
    prefix_fraction: float = 0.25,
    seed: int = 17,
    alpha: float = 0.1,
    bootstrap_samples: int = 200,
    allow_unknown: bool = True,
    allow_synthetic: bool = False,
    max_rows: int | None = None,
    target_kind: str = "endpoint",
) -> dict:
    """Train predefined baselines per homogeneous task and save audit artifacts.

    Candidate models are selected on validation MAE only. All fixed candidates
    are reported on test for comparison; inspecting that report and choosing new
    settings requires a new held-out test set. Runtime is CPU wall time only.
    """
    from tdmodel.schema import read_jsonl, task_key, validate_record
    from tdmodel.splits import validate_split

    records_path, split_path, output_dir = map(Path, (records_path, split_path, output_dir))
    models, feature_sets = tuple(models), tuple(feature_sets)
    if target_kind not in ("endpoint", "benefit"):
        raise ValueError("target_kind must be endpoint or benefit")
    if not models or not feature_sets or not set(models) <= set(MODELS) or not set(feature_sets) <= set(FEATURE_SETS):
        raise ValueError("Supply nonempty supported models and feature_sets")
    if not 0 < prefix_fraction < 1 or not 0 < alpha < 1 or bootstrap_samples < 0:
        raise ValueError("Invalid prefix_fraction, alpha or bootstrap_samples")
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output_dir}")
    split = json.loads(split_path.read_text())
    corpus_hash = _sha256(records_path)
    validate_split(records_path, split)
    assignments = split["assignments"]
    excluded: Counter = Counter()
    tasks: dict[str, list[dict]] = defaultdict(list)
    declared_controls = {}
    # Subsampling is deterministic by whole group, before generating prefixes.
    allowed_groups = None
    if max_rows is not None:
        by_group = Counter()
        for record in read_jsonl(records_path):
            if task is None or task_key(record) == task:
                by_group[record["group_id"]] += 1
        ordered = sorted(by_group, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
        allowed_groups, count = set(), 0
        for group in ordered:
            if count >= max_rows:
                break
            allowed_groups.add(group)
            count += by_group[group]
    for record in read_jsonl(records_path):
        validate_record(record)
        key = task_key(record)
        if task is not None and key != task:
            excluded["other_task"] += 1
            continue
        if allowed_groups is not None and record["group_id"] not in allowed_groups:
            excluded["group_subsample"] += 1
            continue
        is_intervention = record["experiment_type"] == "controlled_intervention"
        if (target_kind == "benefit") != is_intervention:
            excluded["different_prediction_task"] += 1
            continue
        if record.get("provenance", {}).get("kind") != "measured" and not allow_synthetic:
            excluded["non_measured"] += 1
            continue
        if record["outcome"]["status"] not in ("completed", "unknown"):
            excluded["status_" + record["outcome"]["status"]] += 1
            continue
        if record["outcome"]["status"] == "unknown" and not allow_unknown:
            excluded["unknown_completion"] += 1
            continue
        if record.get("metadata", {}).get("source_endpoint_available") is False or record["outcome"].get("value") is None:
            excluded["unavailable_source_endpoint"] += 1
            continue
        curve = record.get("curve", [])
        if not curve or curve[-1]["step"] <= 0:
            excluded["no_positive_horizon"] += 1
            continue
        target_step = float(curve[-1]["step"])
        target = float(curve[-1]["value"])
        decision_key = None
        if target_kind == "benefit":
            planned = record["budget"].get("planned")
            declared_horizon = record.get("metadata", {}).get("target_step")
            if record["outcome"]["status"] != "completed" or not isinstance(planned, (int, float)) or not isinstance(declared_horizon, (int, float)) or not math.isclose(target_step, planned) or not math.isclose(target_step, declared_horizon):
                excluded["unverified_intervention_terminal_horizon"] += 1
                continue
            control = record.get("metadata", {}).get("no_change_final_loss")
            if not isinstance(control, (int, float)) or not math.isfinite(control) or record["metric"]["direction"] != "min":
                excluded["missing_matched_loss_control"] += 1
                continue
            target = float(control) - target
            if not record.get("parent_run_id"):
                excluded["missing_intervention_parent"] += 1
                continue
            decision_key = f"{record['parent_run_id']}:{record.get('metadata', {}).get('checkpoint_step')}:{record.get('metadata', {}).get('continuation_seed')}"
            control_key = (key, decision_key, target_step)
            if control_key in declared_controls and not math.isclose(control, declared_controls[control_key], abs_tol=1e-10):
                raise ValueError("Sibling actions declare inconsistent unchanged controls")
            declared_controls[control_key] = control
            action = record.get("metadata", {}).get("action", record.get("recipe", {}))
            if action.get("lr_multiplier") == 1 and action.get("wd_multiplier") == 1 and not math.isclose(target, 0, abs_tol=1e-8):
                raise ValueError("Unchanged intervention must have zero matched benefit")
        try:
            features = {name: feature_row(record, target_step=target_step, prefix_fraction=prefix_fraction, feature_set=name) for name in feature_sets}
        except ValueError as exc:
            if str(exc).startswith("No observations available"):
                excluded["unavailable_prefix"] += 1
                continue
            raise
        tasks[key].append({
            "run_id": record["run_id"], "group_id": record["group_id"],
            "part": assignments[record["run_id"]], "features": features,
            "target": target, "target_step": target_step,
            "direction": "max" if target_kind == "benefit" else record["metric"]["direction"],
            "decision_key": decision_key,
            "completion_status": record["outcome"]["status"],
            "description": {key: record[key] for key in ("source", "model", "dataset", "metric", "budget", "experiment_type")},
        })
    if task is not None and not tasks:
        raise ValueError("Selected task has no eligible observations")
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "models": list(models), "feature_sets": list(feature_sets),
        "prefix_fraction": prefix_fraction, "seed": seed, "alpha": alpha,
        "bootstrap_samples": bootstrap_samples, "allow_unknown": allow_unknown,
        "allow_synthetic": allow_synthetic, "max_rows": max_rows, "task": task,
        "target_kind": target_kind,
    }
    report = {
        "schema_version": 1, "experiment": "matched_intervention_benefit" if target_kind == "benefit" else "observed_endpoint_forecasting",
        "corpus_sha256": corpus_hash, "split_sha256": _sha256(split_path),
        "implementation_sha256": _sha256(Path(__file__)),
        "preprocessing": "training-only vectorizer, constant-column removal and scaler",
        "settings": settings, "excluded": dict(excluded), "tasks": {},
        "limitations": [
            "Offline replay; not measured training compute savings.",
            "Unknown completion records target their observed endpoint only.",
            "No failure probability is estimated; failed and censored targets are excluded and counted.",
            "Benefit ranking is conditional on successful observed branches; it does not measure avoidance of failed actions.",
            "Model selection uses validation only; test is for the frozen comparison.",
            "Uncertainty requires exchangeable groups and is not guaranteed under distribution shift.",
        ],
        "environment": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "joblib")}},
    }
    for key, examples in sorted(tasks.items()):
        partitions = {part: [example for example in examples if example["part"] == part] for part in ("train", "validation", "test")}
        counts = {part: len(rows) for part, rows in partitions.items()}
        entry: dict = {
            "counts": counts,
            "groups": {part: len({row["group_id"] for row in rows}) for part, rows in partitions.items()},
            "completion_status_counts": dict(Counter(row["completion_status"] for row in examples)),
            "description": examples[0]["description"], "candidates": {},
        }
        report["tasks"][key] = entry
        if counts["train"] < 2 or counts["validation"] < 1 or counts["test"] < 1:
            entry["status"] = "skipped_insufficient_split_rows"
            continue
        entry["status"] = "evaluated"
        train, validation, test = (partitions[p] for p in ("train", "validation", "test"))
        val_groups = sorted({row["group_id"] for row in validation}, key=lambda group: hashlib.sha256(f"calibration:{seed}:{group}".encode()).hexdigest())
        calibration_groups = set(val_groups[:len(val_groups) // 2])
        calibration_rows = [row for row in validation if row["group_id"] in calibration_groups]
        selection_rows = [row for row in validation if row["group_id"] not in calibration_groups]
        entry["validation_partition"] = {
            "selection_groups": len(val_groups) - len(calibration_groups),
            "calibration_groups": len(calibration_groups),
            "selection_rows": len(selection_rows), "calibration_rows": len(calibration_rows),
            "method": "deterministic disjoint group halves; calibration labels never select a model",
        }
        ytrain, yvalidation, ytest = (np.asarray([row["target"] for row in rows]) for rows in (train, selection_rows, test))
        ycalibration = np.asarray([row["target"] for row in calibration_rows])
        safe_key = hashlib.sha256(key.encode()).hexdigest()[:16]
        task_dir = output_dir / safe_key
        task_dir.mkdir()
        validation_scores = {}
        for feature_set in feature_sets:
            for model_name in models:
                candidate = f"{feature_set}__{model_name}"
                pipeline = _pipeline(model_name, seed, len(train))
                started = time.perf_counter()
                with threadpool_limits(limits=1):
                    pipeline.fit([row["features"][feature_set] for row in train], ytrain)
                fit_seconds = time.perf_counter() - started
                with threadpool_limits(limits=1):
                    validation_pred = pipeline.predict([row["features"][feature_set] for row in selection_rows])
                    calibration_pred = pipeline.predict([row["features"][feature_set] for row in calibration_rows]) if calibration_rows else []
                validation_scores[candidate] = float(np.mean(np.abs(validation_pred - yvalidation)))
                calibration = group_conformal_radius(ycalibration, calibration_pred, [row["group_id"] for row in calibration_rows], alpha)
                started = time.perf_counter()
                with threadpool_limits(limits=1):
                    predictions = pipeline.predict([row["features"][feature_set] for row in test])
                predict_seconds = time.perf_counter() - started
                metrics = _metrics(ytest, predictions, [row["group_id"] for row in test], seed=seed, bootstrap_samples=bootstrap_samples)
                metrics["ranking"] = _ranking(test, predictions, seed)
                radius = calibration["radius"]
                if radius is not None:
                    covered = np.abs(predictions - ytest) <= radius
                    metrics["interval_row_coverage"] = float(covered.mean())
                    metrics["interval_group_coverage"] = float(np.mean([bool(np.all(covered[np.asarray([row["group_id"] for row in test]) == group])) for group in sorted({row["group_id"] for row in test})]))
                    metrics["interval_width"] = float(2 * radius)
                model_path = task_dir / f"{candidate}.joblib"
                bundle = {
                    "schema_version": 1, "pipeline": pipeline, "task_key": key,
                    "feature_set": feature_set, "prefix_fraction": prefix_fraction,
                    "calibration": calibration, "settings": settings,
                    "corpus_sha256": corpus_hash, "split_sha256": report["split_sha256"],
                    "environment": report["environment"],
                    "target_kind": target_kind,
                }
                joblib.dump(bundle, model_path)
                output_predictions = [{
                    "run_id": row["run_id"], "group_id": row["group_id"],
                    "target_step": row["target_step"], "observed_target": row["target"],
                    "prediction": float(pred), "completion_status": row["completion_status"],
                    "lower": float(pred - radius) if radius is not None else None,
                    "upper": float(pred + radius) if radius is not None else None,
                } for row, pred in zip(test, predictions, strict=True)]
                prediction_path = task_dir / f"{candidate}.predictions.jsonl"
                prediction_path.write_text("".join(_canonical(row) + "\n" for row in output_predictions))
                entry["candidates"][candidate] = {
                    "validation_mae": validation_scores[candidate], "test": metrics,
                    "calibration": calibration, "fit_wall_seconds": fit_seconds,
                    "test_predict_wall_seconds": predict_seconds,
                    "model_path": str(model_path.resolve()), "model_sha256": _sha256(model_path),
                    "predictions_path": str(prediction_path.resolve()),
                }
        entry["selected_by_validation_mae"] = min(validation_scores, key=lambda name: (validation_scores[name], name))
    report["evaluated_tasks"] = sum(entry["status"] == "evaluated" for entry in report["tasks"].values())
    _json_write(output_dir / "report.json", report)
    _json_write(output_dir / "config.json", settings)
    return report


def predict_records(model_path, records: Iterable[dict], *, target_steps: Iterable[float] | None = None) -> list[dict]:
    """Predict with a locally trusted saved model and explicit future horizons.

    joblib is executable serialization: load only artifacts produced by trusted
    training jobs. Inference accepts partial records but requires matching task
    identity. If target_steps is omitted, positive budget.planned is required.
    """
    from tdmodel.schema import task_key

    bundle = joblib.load(model_path)
    records = list(records)
    if not records:
        return []
    if target_steps is None:
        horizons = [record.get("budget", {}).get("planned") for record in records]
        if any(not isinstance(horizon, (float, int)) or horizon <= 0 for horizon in horizons):
            raise ValueError("Inference needs explicit target_steps or a positive planned budget")
    else:
        horizons = list(target_steps)
        if len(horizons) != len(records):
            raise ValueError("target_steps length must match records")
    for record in records:
        if task_key(record) != bundle["task_key"]:
            raise ValueError("Saved model cannot predict a different task/metric identity")
    features = [feature_row(record, target_step=float(horizon), prefix_fraction=bundle["prefix_fraction"], feature_set=bundle["feature_set"]) for record, horizon in zip(records, horizons, strict=True)]
    with threadpool_limits(limits=1):
        predictions = bundle["pipeline"].predict(features)
    radius = bundle["calibration"]["radius"]
    return [{
        "run_id": record.get("run_id"), "target_step": float(horizon),
        "prediction": float(prediction),
        "target_kind": bundle.get("target_kind", "endpoint"),
        "lower": float(prediction - radius) if radius is not None else None,
        "upper": float(prediction + radius) if radius is not None else None,
        "uncertainty_status": bundle["calibration"]["status"],
        "failure_probability": None,
        "support": "matching_task_identity_only; distribution_shift_not_certified",
    } for record, horizon, prediction in zip(records, horizons, predictions, strict=True)]
