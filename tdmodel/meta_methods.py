"""Fixed, development-only alternatives for 160-step GRU trajectory forecasts.

No search, outcome-dependent selection, or target-cohort adaptation occurs.
All methods predict 16 NLL values at steps 200:800:40 from one visible prefix.
The residual training reference excludes the row itself at its exact LR and
schedule; inference uses the interpolated mean of all development seeds.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json

import numpy as np

from tdmodel import transition_fit as tf

METHODS = ("meta_ridge_loss", "meta_ridge_full", "meta_kernel_loss", "meta_kernel_full",
           "meta_neighbors_loss", "meta_neighbors_full", "meta_pca_state", "meta_ensemble",
           "meta_rank_loss", "meta_rank_full")
RIDGE_ALPHA = 40.
KERNEL_ALPHA = 1.
KERNEL_BANDWIDTH = 1.
NEIGHBORS = 5
PCA_COMPONENTS = 3
RANK_ALPHA = 10.
STATE_NAMES = ("adam_m_grad_cosine", "adam_m_rms", "adam_update_grad_cosine",
               "adam_update_rms", "adam_update_to_parameter_norm", "adam_v_mean",
               "grad_abs_mean", "grad_parameter_cosine", "grad_preclip_global_norm",
               "grad_recurrent_energy_fraction", "grad_rms", "grad_to_parameter_norm")


def _ridge(x, y):
    center_x, center_y = x.mean(0), y.mean(0)
    z = x - center_x
    coef = z.T @ np.linalg.solve(z @ z.T + RIDGE_ALPHA * np.eye(len(z)), y - center_y)
    return {"center": center_x.tolist(), "coef": coef.tolist(), "intercept": center_y.tolist()}


def _linear(model, x):
    return (x - model["center"]) @ np.asarray(model["coef"]) + model["intercept"]


def _distance(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    return np.maximum(np.sum(a*a, 1)[:, None] + np.sum(b*b, 1)[None, :] - 2*a@b.T, 0.)


def _kernel(a, b, bandwidth=KERNEL_BANDWIDTH):
    return np.exp(-_distance(a, b) / (2*bandwidth**2))


def _rank_fit(x, residuals, rows):
    """Pairwise logistic endpoint ranker; no comparisons across recipes."""
    differences, labels = [], []
    for i, left in enumerate(rows):
        for j in range(i+1, len(rows)):
            right = rows[j]
            if (left["lr"], left["schedule"]) != (right["lr"], right["schedule"]):
                continue
            delta = left["loss"][-1] - right["loss"][-1]
            if abs(delta) > 1e-12:
                differences.append(x[i]-x[j]); labels.append(float(delta > 0))
    coef = np.zeros(x.shape[1])
    if differences:
        d, labels = np.asarray(differences), np.asarray(labels)
        for _ in range(25):
            logits = np.clip(d @ coef, -40., 40.)
            probability = 1/(1+np.exp(-logits))
            gradient = d.T @ (probability-labels) + RANK_ALPHA*coef
            hessian = (d.T * (probability*(1-probability))) @ d + RANK_ALPHA*np.eye(len(coef))
            step = np.linalg.solve(hessian, gradient)
            coef -= step
            if np.linalg.norm(step) < 1e-10:
                break
    scores, means, centered = x @ coef, [], np.zeros(len(x))
    for lr, schedule in sorted({(r["lr"],r["schedule"]) for r in rows}):
        ids = [i for i,r in enumerate(rows) if (r["lr"],r["schedule"]) == (lr,schedule)]
        mean = float(scores[ids].mean()); centered[ids] = scores[ids]-mean
        means.append({"lr": lr, "schedule": schedule, "score": mean})
    shape = centered @ residuals / (centered @ centered + 1.)
    return {"coef": coef.tolist(), "score_means": means, "suffix_shape": shape.tolist(),
            "eligible_pairs": len(differences)}


def _rank_predict(model, x, lr, schedule):
    means = sorted((r for r in model["score_means"] if r["schedule"] == schedule), key=lambda r:r["lr"])
    expected = np.interp(np.log(lr), np.log([r["lr"] for r in means]), [r["score"] for r in means])
    return (x @ model["coef"] - expected) * np.asarray(model["suffix_shape"])


def _weights(groups, active, full):
    """Each admitted feature block has equal total squared-distance weight."""
    admitted = ("loss", "grad", "adam") if full else ("loss",)
    present = [g for g in admitted if any(g == h and ok for h, ok in zip(groups, active))]
    result = np.zeros(len(groups))
    for group in present:
        ids = np.asarray([g == group and ok for g, ok in zip(groups, active)])
        result[ids] = 1 / np.sqrt(len(present) * ids.sum())
    return result


def _validate(row, complete=False):
    names = tf.validate(row, complete, STATE_NAMES)
    tf.require(names == STATE_NAMES, "Expected the fixed 12-field gradient/Adam state schema")
    if not complete:
        tf.require(len(row["loss"]) == 5 and len(row["state"]) == 4,
                   "Meta methods require the fixed 160-step cutoff")


def fit(rows):
    """Return a detached JSON bundle from exactly 40 declared development rows."""
    tf.require(isinstance(rows, list) and rows, "Development rows required")
    for row in rows:
        _validate(row, True)
    tf.require(len({r["run_id"] for r in rows}) == len(rows), "Duplicate run IDs")
    tf.require(len({(r["lr"], r["schedule"], r["seed"]) for r in rows}) == len(rows), "Duplicate recipe/seed")
    rows = sorted(rows, key=lambda r: r["run_id"])
    cells = defaultdict(list)
    for row in rows:
        cells[row["lr"], row["schedule"]].append(row)
    tf.require(len({r["lr"] for r in rows}) == 5 and len(cells) == 10 and
               all(len(v) == 4 for v in cells.values()), "Expected five rates x two schedules x four seeds")
    means = [{"lr": lr, "schedule": schedule,
              "loss": np.mean([r["loss"] for r in cell], 0).tolist()}
             for (lr, schedule), cell in sorted(cells.items())]
    references = [np.mean([other["loss"] for other in cells[row["lr"], row["schedule"]]
                           if other["run_id"] != row["run_id"]], 0) for row in rows]
    features = [tf._features({**r, "loss": r["loss"][:5]}, ref, STATE_NAMES)
                for r, ref in zip(rows, references)]
    x = np.asarray([v[0] for v in features]); groups, feature_names = features[0][1:]
    y = np.asarray([np.asarray(r["loss"][5:]) - ref[5:] for r, ref in zip(rows, references)])
    mean, scale = x.mean(0), x.std(0)
    active = scale >= 1e-10
    scale = np.where(active, scale, 1.)
    z = ((x - mean) / scale) * active
    fitted = {}
    for mode in ("loss", "full"):
        selected = active & np.asarray([mode == "full" or g == "loss" for g in groups])
        weight = _weights(groups, active, mode == "full")
        embedding = z * weight
        target_mean = y.mean(0)
        dual = np.linalg.solve(_kernel(embedding, embedding) + KERNEL_ALPHA*np.eye(len(z)), y - target_mean)
        fitted[mode] = {"selected": selected.tolist(), "distance_weights": weight.tolist(),
                        "ridge": _ridge(z[:, selected], y), "embedding": embedding.tolist(),
                        "kernel_dual": dual.tolist(), "kernel_intercept": target_mean.tolist(),
                        "rank": _rank_fit(z[:, selected], y, rows)}
    loss_columns = np.flatnonzero(active & np.asarray([g == "loss" for g in groups]))
    state_columns = np.flatnonzero(active & np.asarray([g != "loss" for g in groups]))
    if len(state_columns):
        _, _, basis = np.linalg.svd(z[:, state_columns], full_matrices=False)
        basis = basis[:min(PCA_COMPONENTS, len(basis))]
        # Resolve SVD sign ambiguity for stable serialized coefficients.
        for vector in basis:
            if vector[np.argmax(abs(vector))] < 0:
                vector *= -1
        scores = z[:, state_columns] @ basis.T
        score_scale = scores.std(0)
        score_active = score_scale >= 1e-10
        score_scale = np.where(score_active, score_scale, 1.)
        scores = scores / score_scale * score_active
    else:
        basis, scores = np.empty((0, 0)), np.empty((len(z), 0))
        score_scale, score_active = np.empty(0), np.empty(0, dtype=bool)
    pca = {"loss_columns": loss_columns.tolist(), "state_columns": state_columns.tolist(),
           "basis": basis.tolist(), "score_scale": score_scale.tolist(), "score_active": score_active.tolist(),
           "ridge": _ridge(np.column_stack((z[:, loss_columns], scores)), y)}
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return {"schema_version": 1, "cutoff": 160, "query_steps": list(range(200, 801, 40)),
            "methods": list(METHODS), "means": means, "feature_names": feature_names,
            "normalization": {"mean": mean.tolist(), "scale": scale.tolist(), "active": active.tolist()},
            "models": fitted, "pca": pca, "residuals": y.tolist(),
            "training_ids": [r["run_id"] for r in rows], "training_schedules": [r["schedule"] for r in rows],
            "development_sha256": digest,
            "hyperparameters": {"ridge_alpha": RIDGE_ALPHA, "kernel_alpha": KERNEL_ALPHA,
                "kernel_bandwidth": KERNEL_BANDWIDTH, "neighbors": NEIGHBORS, "neighbor_distance_floor": .1,
                "pca_components_maximum": PCA_COMPONENTS, "constant_threshold": 1e-10,
                "rank_logistic_alpha": RANK_ALPHA, "rank_max_newton_steps": 25,
                "rank_step_tolerance": 1e-10, "rank_tie_tolerance": 1e-12,
                "rank_score_to_suffix_ridge_alpha": 1.,
                "kernel_distance": "mean standardized squared distance within each block, averaged equally across admitted blocks",
                "state_transform": "signed_log1p", "output_floor": 0.,
                "ensemble": ["meta_ridge_full", "meta_kernel_full", "meta_pca_state"]},
            "information": {"reference": "Same-LR/schedule leave-one-seed-out mean during training; all-seed log-LR interpolation at inference",
                "loss": "Known LR/schedule, five validation losses and their differences from the permitted reference prefix",
                "full": "Loss inputs plus all twelve gradient/Adam fields at each of four visible checkpoints",
                "neighbors": "Five nearest training residuals with inverse (Euclidean distance + .1) weights, same schedule only",
                "pca": "Loss inputs plus up to three training-only principal components of gradient/Adam features",
                "rank": "Within-LR/schedule endpoint-order logistic loss; recipe-centered score calibrated linearly to all 16 residual queries",
                "ensemble": "Unweighted mean of the full ridge, full kernel and PCA forecasts; no selection or calibration on targets",
                "limits": "Fixed exploratory methods, no calibrated uncertainty or demonstrated improvement; effective feature counts differ"}}


def predict(model, visible):
    """Forecast one prefix without reading a target ID, seed, or companion run."""
    tf.require(model["schema_version"] == 1, "Unsupported fitted bundle")
    _validate(visible)
    rates = [r["lr"] for r in model["means"]]
    tf.require(min(rates) <= visible["lr"] <= max(rates), "Target LR outside development support")
    ref = tf._reference(model["means"], visible["lr"], visible["schedule"])
    x, _, _ = tf._features(visible, ref, STATE_NAMES)
    n = model["normalization"]
    h = model["hyperparameters"]
    z = ((x - n["mean"]) / n["scale"]) * n["active"]
    result = {}
    for mode, fitted in model["models"].items():
        selected = np.asarray(fitted["selected"])
        result[f"meta_ridge_{mode}"] = ref[5:] + _linear(fitted["ridge"], z[selected])
        result[f"meta_rank_{mode}"] = ref[5:] + _rank_predict(fitted["rank"], z[selected], visible["lr"], visible["schedule"])
        embedding = z * fitted["distance_weights"]
        result[f"meta_kernel_{mode}"] = ref[5:] + (_kernel(embedding, fitted["embedding"], h["kernel_bandwidth"]) @ fitted["kernel_dual"])[0] + fitted["kernel_intercept"]
        distances = np.sqrt(_distance(embedding, fitted["embedding"])[0])
        eligible = [i for i, schedule in enumerate(model["training_schedules"]) if schedule == visible["schedule"]]
        chosen = sorted(eligible, key=lambda i: (distances[i], model["training_ids"][i]))[:h["neighbors"]]
        weights = 1 / (distances[chosen] + h["neighbor_distance_floor"])
        result[f"meta_neighbors_{mode}"] = ref[5:] + weights @ np.asarray(model["residuals"])[chosen] / weights.sum()
    pca = model["pca"]
    if pca["state_columns"]:
        scores = (z[pca["state_columns"]] @ np.asarray(pca["basis"]).T) / pca["score_scale"] * pca["score_active"]
    else:
        scores = np.empty(0)
    reduced = np.r_[z[pca["loss_columns"]], scores]
    result["meta_pca_state"] = ref[5:] + _linear(pca["ridge"], reduced)
    # Average the delivered member forecasts, including their common output floor.
    result = {k: np.maximum(v, 0.) for k, v in result.items()}
    result["meta_ensemble"] = np.mean([result[k] for k in model["hyperparameters"]["ensemble"]], 0)
    tf.require(all(np.asarray(v).shape == (16,) and np.isfinite(v).all() for v in result.values()), "Invalid forecast")
    return {method: result[method].tolist() for method in METHODS}
