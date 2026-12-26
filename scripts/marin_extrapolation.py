"""Training-only analytic alternatives on the exact archived Marin 5% splits.

Run with: python -m scripts.marin_extrapolation --output NEW_DIRECTORY
The size outcomes are previously exposed; this is exploratory retrospective
development, never fresh confirmation. No model is selected on held-size loss.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import time

import joblib
import numpy as np
from scipy.optimize import least_squares
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from tdmodel.forecasting_data import load_cohorts, materialize

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("log_linear", "prefix_drop", "smaller_normalized_drop", "size_token_scaling")
CONTROLS = ("extratrees_config", "extratrees_prefix", "progress_config", "progress_prefix")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def inputs(case, query, *, scaling=False, distance=False):
    """Strictly visible data; never accesses case.truth or source outcomes."""
    config = dict(case.config_features)
    size = config["model.parameter_count"]
    tokens = config["recipe.training_tokens_billions"]
    require(size > 0 and tokens > 0 and case.prefix and case.cutoff < query <= case.horizon, "Invalid size/budget/prefix")
    require(case.prefix[-1][0] <= case.cutoff <= .05 * case.horizon, "Post-cutoff observation")
    fraction = query / case.horizon
    result = {
        "log_horizon": math.log(case.horizon),
        "log_lr": math.log(max(float(config.get("recipe.learning_rate", 0)), 1e-12)),
        "weight_decay": float(config.get("recipe.weight_decay", 0)),
        "log_batch": math.log(max(float(config.get("recipe.batch_size", 1)), 1)),
        "warmup_fraction": float(config.get("recipe.warmup", 0)) / case.horizon,
        "optimizer": str(config.get("recipe.optimizer", "unknown")),
        "schedule": str(config.get("recipe.lr_schedule", "unknown")),
    }
    if not scaling:
        result.update(log_size=math.log(size), log_query_tokens=math.log(tokens * fraction),
                      log_total_tokens=math.log(tokens))
    if not distance:
        result.update(query_fraction=fraction, query_fraction_squared=fraction ** 2)
        for key in ("optimizer", "schedule"):
            result[f"{key}_progress_{result[key]}"] = fraction
    if not scaling:
        result.update(prefix_last=case.prefix[-1][1], prefix_first=case.prefix[0][1],
                      prefix_drop=case.prefix[0][1] - case.prefix[-1][1],
                      prefix_last_fraction=case.prefix[-1][0] / case.horizon)
    return result


class Extrapolator:
    def __init__(self, method):
        require(method in METHODS, "Unknown method")
        self.method = method

    def fit(self, cases):
        require(cases and all(c.partition == "train" and len(c.truth) == len(c.query_steps) == 5 for c in cases), "Fit accepts complete training cases only")
        self.train_ids = [c.run_id for c in cases]
        self.train = list(cases)
        self.vectorizer = DictVectorizer(sparse=False)
        scaling, distance = self.method == "size_token_scaling", self.method == "smaller_normalized_drop"
        features = [inputs(c, q, scaling=scaling, distance=distance) for c in cases
                    for q in ([c.horizon] if distance else c.query_steps)]
        x = self.vectorizer.fit_transform(features)
        self.mean, self.scale = x.mean(0), x.std(0)
        self.scale[self.scale < 1e-10] = 1.
        self.constant = np.ptp(x, axis=0) < 1e-10
        x = (x - self.mean) / self.scale
        x[:, self.constant] = 0.
        if distance:
            self.neighbor_features = x
            return self
        y = np.asarray([v for c in cases for v in c.truth])
        if self.method == "prefix_drop":
            y = np.asarray([c.prefix[-1][1] - v for c in cases for v in c.truth])
        if not scaling:
            self.model = Ridge(alpha=1., solver="svd").fit(x, y)
            return self
        sizes = np.asarray([dict(c.config_features)["model.parameter_count"] for c in cases for _ in c.query_steps])
        budgets = np.asarray([dict(c.config_features)["recipe.training_tokens_billions"] * q / c.horizon for c in cases for q in c.query_steps])
        self.size_reference, self.token_reference = float(np.median(sizes)), float(np.median(budgets))
        n, d = sizes / self.size_reference, budgets / self.token_reference
        # Nonnegative size/data components plus ridge-shrunk recipe residuals.
        def residual(p):
            forecast = p[0] + p[1] * n ** (-p[3]) + p[2] * d ** (-p[4]) + x @ p[5:]
            return np.r_[forecast - y, p[5:]]
        lower = [0., 0., 0., .01, .01] + [-5.] * x.shape[1]
        upper = [6., 6., 6., 1.5, 1.5] + [5.] * x.shape[1]
        start = [1.8, .7, .7, .2, .2] + [0.] * x.shape[1]
        result = least_squares(residual, start, bounds=(lower, upper), max_nfev=150, x_scale="jac",
                               ftol=1e-8, xtol=1e-8, gtol=1e-8)
        self.coefficients = result.x
        self.fit_info = {"converged": bool(result.success), "message": str(result.message),
                         "evaluations": int(result.nfev), "cost": float(result.cost),
                         "bounds": [lower, upper], "initial": start}
        return self

    def _transform(self, feature_rows):
        x = (self.vectorizer.transform(feature_rows) - self.mean) / self.scale
        x[:, self.constant] = 0.
        return x

    def predict(self, cases):
        result = {}
        for case in cases:
            config = dict(case.config_features)
            if self.method == "smaller_normalized_drop":
                # Restrict to the nearest available size at or below the target.
                sizes = np.asarray([dict(c.config_features)["model.parameter_count"] for c in self.train])
                allowed = sizes[sizes <= config["model.parameter_count"]]
                require(len(allowed) > 0, "No training size at or below requested size")
                eligible = np.flatnonzero(sizes == allowed.max())
                same = [i for i in eligible if all(dict(self.train[i].config_features).get(k) == config.get(k)
                                                 for k in ("recipe.optimizer", "recipe.lr_schedule"))]
                if same:
                    eligible = np.asarray(same)
                target = self._transform([inputs(case, case.horizon, distance=True)])[0]
                distances = np.linalg.norm(self.neighbor_features[eligible] - target, axis=1)
                nearest = sorted(zip(distances, eligible), key=lambda pair: (pair[0], self.train[pair[1]].run_id))[:5]
                weights = np.asarray([1 / max(float(v), .1) for v, _ in nearest]); weights /= weights.sum()
                drops = []
                for _, index in nearest:
                    donor = self.train[index]
                    x = [donor.prefix[-1][0] / donor.horizon] + [q / donor.horizon for q in donor.query_steps]
                    y = [0.] + [(donor.prefix[-1][1] - v) / max(donor.prefix[-1][1], 1e-6) for v in donor.truth]
                    drops.append(np.interp(np.asarray(case.query_steps) / case.horizon, x, y))
                prediction = case.prefix[-1][1] * (1 - weights @ np.asarray(drops))
            else:
                scaling = self.method == "size_token_scaling"
                x = self._transform([inputs(case, q, scaling=scaling) for q in case.query_steps])
                if scaling:
                    p = self.coefficients
                    n = config["model.parameter_count"] / self.size_reference
                    d = config["recipe.training_tokens_billions"] * np.asarray(case.query_steps) / case.horizon / self.token_reference
                    prediction = p[0] + p[1] * n ** (-p[3]) + p[2] * d ** (-p[4]) + x @ p[5:]
                else:
                    prediction = self.model.predict(x)
                    if self.method == "prefix_drop":
                        prediction = case.prefix[-1][1] - prediction
            require(np.isfinite(prediction).all(), "Nonfinite forecast")
            result[case.run_id] = np.maximum(prediction, 0).tolist()
        return result

    def parameters(self):
        result = {"method": self.method, "training_run_ids": self.train_ids,
                  "features": self.vectorizer.get_feature_names_out().tolist(), "mean": self.mean.tolist(),
                  "scale": self.scale.tolist(), "constant_columns": self.constant.tolist(),
                  "training_weighting": "Equal runs and equal five queries per run", "prediction_floor": 0.,
                  "query_tokens_definition": "Recorded total training tokens times query_step / observed_horizon; proportional-consumption assumption"}
        if self.method == "smaller_normalized_drop":
            result.update(neighbors=5, minimum_distance=.1, rule="Largest training size <= target; prefer same optimizer/schedule; inverse-distance mean of relative loss drops; interpolation in observed horizon fraction")
        elif self.method == "size_token_scaling":
            result.update(coefficients=self.coefficients.tolist(), coefficient_order="floor,A_size,A_tokens,size_exponent,token_exponent,standardized_recipe_residuals",
                          size_reference=self.size_reference, token_reference=self.token_reference, fit=self.fit_info,
                          regularization=1., max_nfev=150)
        else:
            result.update(coefficients=self.model.coef_.tolist(), intercept=float(self.model.intercept_), ridge_alpha=1.)
        return result


def score(cases, predictions):
    require(set(predictions) == {c.run_id for c in cases}, "Prediction inventory mismatch")
    errors = np.asarray([np.asarray(predictions[c.run_id]) - c.truth for c in cases])
    require(errors.shape == (len(cases), 5) and np.isfinite(errors).all(), "Invalid five-point forecast")
    groups = defaultdict(list)
    for i, case in enumerate(cases):
        groups[case.group_id].append(i)
    def balanced(values):
        return float(np.mean([np.mean(values[indices]) for indices in groups.values()]))
    result = {"runs": len(cases), "groups": len(groups), "endpoint_mae": balanced(abs(errors[:, -1])),
              "five_query_mae": balanced(abs(errors).mean(1)),
              "per_query_mae": [balanced(abs(errors[:, i])) for i in range(5)], "relative_perplexity_hits": {}}
    for threshold in (.01, .05):
        hits = (errors >= math.log1p(-threshold)) & (errors <= math.log1p(threshold))
        result["relative_perplexity_hits"][str(threshold)] = {
            "endpoint_count": int(hits[:, -1].sum()), "all_five_count": int(hits.all(1).sum()),
            "endpoint_cluster_rate": balanced(hits[:, -1]), "all_five_cluster_rate": balanced(hits.all(1))}
    return result


def load_split(run, records, records_hash):
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    require(manifest["records_sha256"] == records_hash, "Corpus hash differs from archived split")
    for name in ("tdmodel/forecasting_data.py", "tdmodel/schema.py"):
        require(sha(ROOT / name) == manifest["code_sha256"][name], "Archived adapter source mismatch")
    binding = manifest["cohorts"]["ncpl-marin"]
    assignments = binding["run_assignments"]
    selected = [r for r in records if r["run_id"] in assignments]
    require(len(selected) == len(assignments) == binding["eligible_rows"] and {r["run_id"] for r in selected} == set(assignments), "Run inventory differs from archived split")
    cases = {part: [] for part in ("train", "development", "test")}
    for record in selected:
        part = assignments[record["run_id"]]
        require(binding["group_assignments"][record["group_id"]] == part, "Group partition mismatch")
        case = materialize(record, .05, manifest["configuration"]["query_fractions"], partition=part)
        require(case is not None and len(case.prefix) >= 2 and len(case.query_steps) == 5, "Unavailable fixed-prefix query grid")
        cases[part].append(case)
    all_cases = {c.run_id: c for part in cases.values() for c in part}
    folder = run / "ncpl-marin" / "prefix-0.05"
    truth_rows = [json.loads(line) for line in (folder / "truth.jsonl").read_text().splitlines()]
    require(len(truth_rows) == len(all_cases) and {r["run_id"] for r in truth_rows} == set(all_cases), "Truth membership mismatch")
    for row in truth_rows:
        case = all_cases[row["run_id"]]
        require(row["partition"] == case.partition and row["query_steps"] == list(case.query_steps)
                and row["truth"] == list(case.truth), "Archived truth differs from source materialization")
    if manifest["configuration"].get("split_strategy") == "largest_parameter_count":
        sizes = lambda part: {dict(c.config_features)["model.parameter_count"] for c in cases[part]}
        require(max(sizes("train") | sizes("development")) < min(sizes("test")), "Largest-size labels leaked into fit/development")
    controls = {part: {} for part in ("development", "test")}
    hashes = {"manifest.json": sha(manifest_path), "truth.jsonl": sha(folder / "truth.jsonl")}
    for part in controls:
        expected = {c.run_id: c for c in cases[part]}
        for method in CONTROLS:
            path = folder / f"{method}-ensemble-{part}-predictions.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            require(len(rows) == len(expected) and {r["run_id"] for r in rows} == set(expected), "Control inventory mismatch")
            for row in rows:
                case = expected[row["run_id"]]
                require(row["prediction_sha256"] == digest({k: v for k, v in row.items() if k != "prediction_sha256"}), "Control receipt hash mismatch")
                require(row["query_steps"] == list(case.query_steps) and row["visible_prefix_sha256"] == case.prefix_sha256
                        and row["manifest_sha256"] == hashes["manifest.json"], "Control context mismatch")
            controls[part]["archived_" + method] = {r["run_id"]: r["predictions"] for r in rows}
            hashes[path.name] = sha(path)
    return cases, controls, {"archived_run": str(run), "input_hashes": hashes,
                              "split_configuration": manifest["configuration"], "run_assignments": assignments}


def run_panel(cases, controls, provenance, destination):
    destination.mkdir()
    started = time.perf_counter()
    models, parameters, predictions = {}, {}, {part: dict(controls[part]) for part in controls}
    attempts = []
    for method in METHODS:
        began = time.perf_counter()
        attempts.append({"method": method, "status": "started"})
        write_json(destination / "fit-attempts.json", attempts)
        try:
            with threadpool_limits(limits=2):
                model = Extrapolator(method).fit(cases["train"])
        except Exception as exc:
            attempts[-1].update(status="failed", error=f"{type(exc).__name__}: {exc}", wall_seconds=time.perf_counter() - began)
            write_json(destination / "fit-attempts.json", attempts)
            raise
        attempts[-1].update(status="completed", wall_seconds=time.perf_counter() - began)
        write_json(destination / "fit-attempts.json", attempts)
        models[method], parameters[method] = model, model.parameters()
        joblib.dump(model, destination / f"{method}.joblib")
        for part in predictions:
            predictions[part][method] = model.predict([replace(c, truth=()) for c in cases[part]])
    development = {method: score(cases["development"], values) for method, values in predictions["development"].items()}
    selected = min(METHODS, key=lambda method: (development[method]["endpoint_mae"], method))
    write_json(destination / "selection.json", {"selected_new_method": selected, "rule": "Development group-balanced endpoint MAE, alphabetical tie break; no held-size selection",
                                                "development": development})
    test = {method: score(cases["test"], values) for method, values in predictions["test"].items()}
    with (destination / "predictions.jsonl").open("w") as stream:
        for part in predictions:
            for method, values in predictions[part].items():
                for case in cases[part]:
                    stream.write(json.dumps({"run_id": case.run_id, "partition": part, "method": method,
                                             "query_steps": list(case.query_steps), "visible_prefix_sha256": case.prefix_sha256,
                                             "prediction": values[case.run_id]}, allow_nan=False) + "\n")
    write_json(destination / "parameters.json", parameters)
    write_json(destination / "provenance.json", {**provenance, "script_sha256": sha(__file__), "python": platform.python_version(),
                                                "environment": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib")},
                                                "platform": platform.platform(), "device": "CPU", "blas_thread_limit": 2,
                                                "training_run_ids": [c.run_id for c in cases["train"]], "wall_seconds": time.perf_counter() - started})
    result = {"selected_by_development": selected, "development": development, "test": test,
              "information_contract": "Recorded recipe, parameter count, token budget, and requested horizon are treated as known forecast inputs; only losses through 5% are observed. Historical endpoint is not certified planned completion.",
              "scope": "Previously exposed retrospective endpoints; unknown planned completion; extrapolation in size is entangled with recipe and horizon shifts",
              "unit": "C4 validation nats/token", "weighting": "Equal runs within archived conservative group, then equal groups; hit counts are per run",
              "capacity_note": "Alternatives differ in representation and parameter count; this is a predictive comparison, not a capacity-matched mechanism claim"}
    write_json(destination / "results.json", result)
    write_json(destination / "artifact-manifest.json", {"files": [{"path": p.name, "sha256": sha(p), "bytes": p.stat().st_size}
                                                                 for p in sorted(destination.iterdir()) if p.is_file()]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--skip-familiar", action="store_true")
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh output directory")
    source = ROOT / "data/consortium-v2/records.jsonl"
    source_hash = sha(source)
    records = load_cohorts(source)["ncpl-marin"]
    roots = {"size": ROOT / "runs/forecasting-size-20261226"}
    if not args.skip_familiar:
        roots["familiar"] = ROOT / "runs/forecasting-progress-20261226"
    bundles = {name: load_split(path, records, source_hash) for name, path in roots.items()}
    args.output.mkdir(parents=True)
    summaries = {}
    for name, (cases, controls, provenance) in bundles.items():
        summaries[name] = run_panel(cases, controls, {**provenance, "records_sha256": source_hash}, args.output / name)
    write_json(args.output / "summary.json", {"panels": summaries, "methods": list(METHODS), "selection": "Development only"})
    write_json(args.output / "artifact-manifest.json", {"files": [{"path": str(p.relative_to(args.output)), "sha256": sha(p), "bytes": p.stat().st_size}
                                                               for p in sorted(args.output.rglob("*")) if p.is_file()]})
    print(json.dumps({"output": str(args.output), "panels": {name: values["selected_by_development"] for name, values in summaries.items()}}))


if __name__ == "__main__":
    import sys
    sys.modules["scripts.marin_extrapolation"] = sys.modules[__name__]
    Extrapolator.__module__ = "scripts.marin_extrapolation"
    main()
