"""Bounded F1 numerical baselines over fixed-prefix ForecastCase objects.

These are descriptive forecasting baselines, not implementations of the proposed
M1/M2/M3 mechanisms. Labels are read only by fit(); predict() uses the permitted
configuration, fixed prefix and requested budgets, never the future truth.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction import DictVectorizer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from .forecasting_data import feature_row


BASELINE_NAMES = (
    "train_mean", "last_value", "log_curve", "power_curve", "nearest",
    "extratrees_config", "extratrees_prefix", "residual_extratrees", "mlp_config", "mlp_prefix",
    "progress_config", "progress_prefix",
)
CONFIG_ONLY = frozenset({"extratrees_config", "mlp_config", "progress_config"})
POWER_EXPONENTS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


class RunWeightedScaler:
    """Train-only weighted scaling with nonnegative two-pass variance.

    Explicitly handle constant columns to avoid cancellation in weighted online
    variance calculations when one query contributes a fractional run weight.
    """
    def fit_transform(self, X, sample_weight):
        self.mean_ = np.average(X, weights=sample_weight, axis=0)
        constant = np.ptp(X, axis=0) == 0
        self.mean_[constant] = X[0, constant]
        self.var_ = np.average((X-self.mean_)**2, weights=sample_weight, axis=0)
        self.scale_ = np.sqrt(self.var_)
        self.scale_[self.scale_ == 0] = 1.0
        if not np.isfinite(self.scale_).all():
            raise ValueError("Nonfinite training feature scale")
        return self.transform(X)

    def transform(self, X):
        return (X-self.mean_) / self.scale_


def _validate_inputs(cases):
    """Check visible timing and values; intentionally never inspect truth."""
    for case in cases:
        if not math.isfinite(case.horizon) or not math.isfinite(case.cutoff) or not 0 <= case.cutoff < case.horizon:
            raise ValueError("Invalid fixed cutoff or horizon")
        previous = -math.inf
        for step, value in case.prefix:
            if not (math.isfinite(step) and math.isfinite(value) and 0 <= step <= case.cutoff and step > previous):
                raise ValueError("Invalid or post-cutoff prefix observation")
            previous = step
        previous = case.cutoff
        for query in case.query_steps:
            if not math.isfinite(query) or not previous < query <= case.horizon:
                raise ValueError("Queries must be increasing and strictly beyond the fixed cutoff")
            previous = query
        if not case.query_steps:
            raise ValueError("A forecast case needs at least one query")


def curve_forecast(case, fallback, kind="power_curve"):
    """Extrapolate all queries from one visible prefix, without updating it.

    Power law is a + b*((1+t)/(1+t_last))^(-p), a,b>=0, choosing p from a fixed
development-independent grid using prefix fit error only. This is a small
per-run curve fit, not a cross-scale training law. Fewer than three points use
linear-log extrapolation; fewer than two use last value or the training mean.
"""
    queries = np.asarray(case.query_steps, dtype=float)
    if not case.prefix:
        return np.full(len(queries), fallback, dtype=float)
    steps, values = np.asarray(case.prefix, dtype=float).T
    if len(steps) == 1 or kind == "last_value":
        return np.full(len(queries), max(float(values[-1]), 0.0))
    # log1p handles an observed step zero without a discontinuous time offset.
    log_steps, log_queries = np.log1p(steps), np.log1p(queries)
    centered = log_steps - log_steps.mean()
    denominator = float(centered @ centered)
    if denominator <= 0:
        return np.full(len(queries), max(float(values[-1]), 0.0))
    slope = float(centered @ (values-values.mean()) / denominator)
    log_prediction = values.mean() + slope*(log_queries-log_steps.mean())
    if kind == "log_curve" or len(steps) < 3:
        return np.maximum(log_prediction, 0.0)
    best = None
    # Anchor the power coordinate at the last observed step for conditioning.
    relative_log = log_steps - log_steps[-1]
    for exponent in POWER_EXPONENTS:
        design = np.column_stack((np.ones(len(steps)), np.exp(np.clip(-exponent*relative_log, -700, 700))))
        try:
            coefficients, residual = nnls(design, values)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if np.isfinite(coefficients).all() and math.isfinite(residual):
            if best is None or residual < best[0]:
                best = (residual, exponent, coefficients)
    if best is None:
        return np.maximum(log_prediction, 0.0)
    _, exponent, coefficients = best
    prediction = coefficients[0] + coefficients[1]*np.exp(-exponent*(log_queries-log_steps[-1]))
    return np.maximum(prediction, 0.0)


class ForecastBaseline:
    """Serializable estimator with fit(cases) and flat predict(cases) outputs.

Fit cases must be training cases (partition='train' or None). Targets and all
preprocessing come exclusively from those cases. Trees use equal total weight
per case irrespective of its query count. This is run-balanced fitting, not an
assertion of scientific independence; the runner owns family-level inference.
"""

    def __init__(self, name, seed=17):
        if name not in BASELINE_NAMES:
            raise ValueError(f"Unknown baseline {name!r}; expected one of {BASELINE_NAMES}")
        self.name = name
        self.seed = seed

    def _rows(self, cases):
        rows = []
        for case in cases:
            base = None if self.name in CONFIG_ONLY else curve_forecast(case, self.target_mean_)
            for index, query in enumerate(case.query_steps):
                row = dict(feature_row(case, query))
                if self.name in ("progress_config", "progress_prefix"):
                    # Both quantities are supplied at forecast time, even for a single query.
                    row["query_fraction"] = query / case.horizon
                if self.name in CONFIG_ONLY:
                    row = {k: v for k, v in row.items() if not k.startswith("prefix.") and k != "prefix_available"}
                else:
                    # Direct and residual models receive exactly the same inputs.
                    row["curve.power_prediction"] = float(base[index])
                for key, value in row.items():
                    if not isinstance(value, str) and (type(value) not in (int, float) or not math.isfinite(value)):
                        raise ValueError(f"Invalid forecasting feature {key}")
                rows.append(row)
        return rows

    def fit(self, cases):
        self.fitted_ = False
        cases = list(cases)
        if not cases:
            raise ValueError("Cannot fit without training cases")
        if any(case.partition not in (None, "train") for case in cases):
            raise ValueError("fit() accepts training cases only")
        if len({case.cohort for case in cases}) != 1:
            raise ValueError("F1 baselines require one compatible metric cohort")
        _validate_inputs(cases)
        targets, weights = [], []
        for case in cases:
            if len(case.truth) != len(case.query_steps):
                raise ValueError("Training labels must match the query grid")
            targets.extend(case.truth)
            weights.extend([1/len(case.query_steps)] * len(case.query_steps))
        y, weights = np.asarray(targets, dtype=float), np.asarray(weights, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Training labels must be finite")
        self.cohort_ = cases[0].cohort
        self.target_mean_ = float(np.average(y, weights=weights))
        self.train_cases_ = len(cases)
        self.train_queries_ = len(y)
        self.target_scale_ = max(float(np.sqrt(np.average((y-self.target_mean_)**2, weights=weights))), 1e-8)
        self.sample_weight_policy_ = "equal_case_total"
        if self.name in ("train_mean", "last_value", "log_curve", "power_curve"):
            self.fitted_ = True
            return self
        self.vectorizer_ = DictVectorizer(sparse=False)
        X = self.vectorizer_.fit_transform(self._rows(cases))
        self.scaler_ = RunWeightedScaler()
        X = self.scaler_.fit_transform(X, sample_weight=weights)
        if self.name == "nearest":
            self.estimator_ = KNeighborsRegressor(n_neighbors=min(3, len(y)), weights="distance", n_jobs=2)
            self.sample_weight_policy_ = "query_neighbors_distance_weighted_no_fit_weights"
        elif self.name in ("mlp_config", "mlp_prefix"):
            self.estimator_ = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=.01,
                                           max_iter=200, early_stopping=False, random_state=self.seed)
        else:
            self.estimator_ = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=3,
                                                  n_jobs=2, random_state=self.seed)
        if self.name == "residual_extratrees":
            response = y - np.concatenate([curve_forecast(case, self.target_mean_) for case in cases])
        elif self.name in ("mlp_config", "mlp_prefix"):
            response = (y-self.target_mean_) / self.target_scale_
        else:
            response = y
        fit_kwargs = {}
        if "sample_weight" in inspect.signature(self.estimator_.fit).parameters:
            fit_kwargs["sample_weight"] = weights
        elif self.name in ("mlp_config", "mlp_prefix"):
            self.sample_weight_policy_ = "unweighted_mlp_compatibility_run_weighted_scaling"
        with threadpool_limits(limits=2):
            self.estimator_.fit(X, response, **fit_kwargs)
        self.fitted_ = True
        return self

    def predict(self, cases):
        if not getattr(self, "fitted_", False):
            raise NotFittedError("Forecast baseline has not been fitted")
        cases = list(cases)
        if not cases:
            return np.asarray([], dtype=float)
        if any(case.cohort != self.cohort_ for case in cases):
            raise ValueError("Prediction cohort differs from fitted metric cohort")
        _validate_inputs(cases)
        count = sum(len(case.query_steps) for case in cases)
        if self.name == "train_mean":
            result = np.full(count, self.target_mean_)
        elif self.name in ("last_value", "log_curve", "power_curve"):
            result = np.concatenate([curve_forecast(case, self.target_mean_, self.name) for case in cases])
        else:
            X = self.scaler_.transform(self.vectorizer_.transform(self._rows(cases)))
            with threadpool_limits(limits=2):
                result = self.estimator_.predict(X)
            if self.name == "residual_extratrees":
                result += np.concatenate([curve_forecast(case, self.target_mean_) for case in cases])
            elif self.name in ("mlp_config", "mlp_prefix"):
                result = result*self.target_scale_ + self.target_mean_
        result = np.asarray(result, dtype=float)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite forecast; record as failed model attempt")
        return np.maximum(result, 0.0)
