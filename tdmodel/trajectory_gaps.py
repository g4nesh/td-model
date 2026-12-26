"""Two-run seed-gap diagnostic, not single-run training-trajectory forecasting.

Both runs' 5% prefixes are supplied. Four recipe-disjoint folds predict their
higher-seed minus lower-seed future loss, using fixed no-intercept ridge fits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

from .trajectory_forecast import PLAN_FIELDS, load_inputs, validate_plan, torch
from .trajectory_metrics import (_comparison, _distribution, _loads, _paired, _sha,
                                 BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)


METHOD_BLOCKS = {"prefix": ("prefix",), "loss": ("prefix", "loss"),
                 "update": ("prefix", "update"), "full": ("prefix", "loss", "update")}
RIDGE_PER_PAIR = .1


def _save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def pair_data(rows, state_keys):
    """Return separately stored visible differences and future gap labels."""
    schema = {"prefix": ["prefix_0", "prefix_1pct", "prefix_2p5pct", "prefix_5pct"],
              "loss": [k for k in state_keys if k.startswith("loss_") and k != "loss_mean"],
              "update": [k for k in state_keys if k.startswith(("grad_", "adam_"))]}
    if not schema["loss"] or not schema["update"]:
        raise ValueError("Nonduplicated loss and gradient/Adam blocks are required")
    cells = {}
    for row in rows:
        cells.setdefault((row["recipe"], row["steps"], row["schedule"]), []).append(row)
    contexts, truth = [], []
    for (recipe, steps, schedule), members in sorted(cells.items()):
        if len(members) != 2 or len({r["seed"] for r in members}) != 2:
            raise ValueError("Each seed-gap cell requires exactly two distinct seeds")
        low, high = sorted(members, key=lambda r: r["seed"])
        blocks = {"prefix": (np.array(high["prefix"]) - low["prefix"]).tolist()}
        for name in ("loss", "update"):
            blocks[name] = [high["state"][k] - low["state"][k] for k in schema[name]]
        contexts.append({"pair_id": f"{recipe}/{steps}/{schedule}", "recipe": recipe,
                         "steps": steps, "schedule": schedule,
                         "lower_run_id": low["run_id"], "higher_run_id": high["run_id"],
                         "lower_seed": low["seed"], "higher_seed": high["seed"], "blocks": blocks})
        truth.append((np.array(high["future"]) - low["future"]).tolist())
    return contexts, np.array(truth, dtype=np.float64), schema


def transform(contexts, method, fitted=None):
    """Training-only RMS; no centering preserves sign antisymmetry."""
    if method not in METHOD_BLOCKS or not contexts:
        raise ValueError("Unknown method or empty contexts")
    columns, transforms = [], {}
    for name in METHOD_BLOCKS[method]:
        x = np.array([c["blocks"][name] for c in contexts], dtype=np.float64)
        if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
            raise ValueError("Invalid visible feature block")
        if fitted is None:
            # Stable RMS calculation avoids overflow while retaining zeros.
            maximum = np.max(abs(x), axis=0)
            safe = np.where(maximum == 0, 1., maximum)
            rms = safe * np.sqrt(np.mean((x / safe) ** 2, axis=0))
            rms[rms == 0] = 1.
            params = {"rms": rms.tolist(), "width": x.shape[1]}
        else:
            params = fitted[name]
            rms = np.asarray(params["rms"])
            if params["width"] != x.shape[1] or rms.shape != (x.shape[1],) or not (rms > 0).all():
                raise ValueError("Invalid fitted feature transform")
        transforms[name] = params
        columns.append(x / rms / np.sqrt(params["width"]))
    z = np.concatenate(columns, axis=1)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite transformed feature")
    return z, transforms


def _device(device):
    if torch is None:
        raise RuntimeError("Install the project's PyTorch training extra")
    selected = torch.device(device)
    if selected.type not in ("cpu", "cuda"):
        raise ValueError("Only explicit CPU or CUDA float64 execution is supported")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no automatic CPU fallback")
    torch.use_deterministic_algorithms(True)
    if selected.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    return selected


def fit(train, targets, method, device):
    selected = _device(device)
    x, scaling = transform(train, method)
    y = np.asarray(targets, dtype=np.float64)
    if y.shape != (len(train), 19) or not np.isfinite(y).all():
        raise ValueError("Training labels must be finite 19-point gap vectors")
    with torch.no_grad():
        z = torch.tensor(x, dtype=torch.float64, device=selected)
        target = torch.tensor(y, dtype=torch.float64, device=selected)
        penalty = len(train) * RIDGE_PER_PAIR
        gram = z.T @ z + penalty * torch.eye(z.shape[1], dtype=torch.float64, device=selected)
        weights = torch.linalg.solve(gram, z.T @ target).cpu().numpy()
    if not np.isfinite(weights).all():
        raise FloatingPointError("Nonfinite ridge coefficients")
    return {"method": method, "transforms": scaling, "weights": weights.tolist(),
            "intercept": None, "training_pairs": len(train), "penalty": penalty,
            "dtype": "float64", "device": str(selected)}


def predict(model, contexts, device):
    selected = _device(device)
    x, _ = transform(contexts, model["method"], model["transforms"])
    with torch.no_grad():
        prediction = (torch.tensor(x, dtype=torch.float64, device=selected) @
                      torch.tensor(model["weights"], dtype=torch.float64, device=selected)).cpu().numpy()
    if prediction.shape != (len(contexts), 19) or not np.isfinite(prediction).all():
        raise ValueError("Invalid predicted gap")
    return prediction


def summarize(contexts, truth, predictions):
    recipes = sorted({c["recipe"] for c in contexts})
    groups = np.array([c["recipe"] for c in contexts])
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(recipes), (BOOTSTRAP_DRAWS, len(recipes)))
    report = {"methods": {}, "comparisons": {}, "recipes": len(recipes), "pairs": len(contexts),
              "true_gap_distribution": {"trajectory_signed": _distribution(truth),
                                        "trajectory_absolute": _distribution(abs(truth)),
                                        "endpoint_signed": _distribution(truth[:, -1]),
                                        "endpoint_absolute": _distribution(abs(truth[:, -1]))},
              "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "recipe",
                            "interpretation": "Descriptive paired 95% percentile intervals conditional on fitted OOF predictions; fixed grid, overlapping training folds, exploratory multiple comparisons"}}
    for method, p in predictions.items():
        entry = _paired(p, truth)
        entry["by_budget"] = {str(b): _paired(p[ix], truth[ix]) for b in (200, 400)
                              for ix in [[i for i, c in enumerate(contexts) if c["steps"] == b]]}
        entry["by_schedule"] = {s: _paired(p[ix], truth[ix]) for s in ("flat", "cosine")
                                for ix in [[i for i, c in enumerate(contexts) if c["schedule"] == s]]}
        report["methods"][method] = entry
    comparisons = [(name, "zero") for name in METHOD_BLOCKS] + [("full", name) for name in ("prefix", "loss", "update")]
    for candidate, reference in comparisons:
        a, b = abs(predictions[reference] - truth), abs(predictions[candidate] - truth)
        report["comparisons"][f"{candidate}_vs_{reference}"] = {
            "trajectory": _comparison(a.mean(axis=1), b.mean(axis=1), groups, recipes, samples),
            "endpoint": _comparison(a[:, -1], b[:, -1], groups, recipes, samples)}
    return report


def run(plan_path, input_dir, output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    attempts = []
    try:
        selected = _device(device)
        plan = _loads(Path(plan_path).read_text())
        folds = validate_plan(plan)
        rows, keys = load_inputs(plan, input_dir)
        contexts, truth, schema = pair_data(rows, keys)
        _save(output / "contexts.json", contexts)
        _save(output / "truth.json", [{"pair_id": c["pair_id"], "gap": y.tolist()}
                                      for c, y in zip(contexts, truth, strict=True)])
        manifest = {"task": "two_run_prefix_conditioned_seed_gap_diagnostic",
                    "scope": "Both runs' prefixes are required; this is not a single-run forecast or proof of an irreducible noise floor",
                    "plan_sha256": _sha(plan_path), "input_sha256_by_run": {
                        r["run_id"]: _sha(Path(input_dir) / (r["run_id"] + ".json")) for r in rows},
                    "code_sha256": {n: _sha(Path(__file__).with_name(n)) for n in
                                    ("trajectory_gaps.py", "trajectory_forecast.py", "trajectory_metrics.py")},
                    "folds": folds, "split": "same sorted-recipe round-robin four folds as trajectory_forecast",
                    "feature_schema": schema, "methods": METHOD_BLOCKS,
                    "excluded_state": ["loss_mean"], "orientation": "higher numeric seed minus lower numeric seed",
                    "query_fractions": (np.arange(2, 21)/20).tolist(), "unit": "validation nats per byte",
                    "ridge": {"intercept": False, "penalty_per_training_pair": RIDGE_PER_PAIR,
                              "normalization": "training-only uncentered per-column RMS; divide each block by sqrt(width)", "tuning": False},
                    "device": str(selected), "dtype": "float64", "torch": torch.__version__,
                    "cuda_version": torch.version.cuda, "python": platform.python_version(),
                    "device_name": torch.cuda.get_device_name(selected) if selected.type == "cuda" else platform.machine(),
                    "visibility": "Only prefix/state differences enter prediction. Scalar input timestamps remain collector-asserted."}
        _save(output / "manifest.json", manifest)
        predictions = {"zero": np.zeros_like(truth), **{name: np.full_like(truth, np.nan) for name in METHOD_BLOCKS}}
        with (output / "predictions.jsonl").open("x") as stream:
            for fold in range(4):
                train = [i for i, c in enumerate(contexts) if folds[c["recipe"]] != fold]
                held = [i for i, c in enumerate(contexts) if folds[c["recipe"]] == fold]
                fit_contexts, test_contexts = [contexts[i] for i in train], [contexts[i] for i in held]
                for method in ("zero", *METHOD_BLOCKS):
                    tick = time.monotonic()
                    binding = {"fold": fold, "method": method,
                               "train_pair_ids": [c["pair_id"] for c in fit_contexts],
                               "held_pair_ids": [c["pair_id"] for c in test_contexts]}
                    if method != "zero":
                        model = fit(fit_contexts, truth[train], method, selected)
                        _save(output / f"fold-{fold}-{method}.json", {**binding, "model": model})
                        predictions[method][held] = predict(model, test_contexts, selected)
                    attempts.append({**binding, "status": "completed", "wall_seconds": time.monotonic()-tick})
                    for i in held:
                        stream.write(json.dumps({"pair_id": contexts[i]["pair_id"], "fold": fold, "method": method,
                                                 "prediction": predictions[method][i].tolist()}, allow_nan=False) + "\n")
                    stream.flush()
        if not all(np.isfinite(p).all() for p in predictions.values()):
            raise ValueError("Incomplete out-of-fold predictions")
        report = summarize(contexts, truth, predictions)
        report.update(status="completed", wall_seconds=time.monotonic()-started, fits=16,
                      attempts=attempts, manifest_sha256=_sha(output / "manifest.json"))
        _save(output / "summary.json", report)
        _save(output / "sha256.json", {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file()})
        return report
    except Exception as exc:
        _save(output / "failure.json", {"type": type(exc).__name__, "error": str(exc),
                                       "completed_attempts": attempts, "wall_seconds": time.monotonic()-started})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    result = run(args.plan, args.input, args.output, args.device)
    print(json.dumps({"output": str(args.output), "pairs": result["pairs"], "fits": result["fits"]}))


if __name__ == "__main__":
    main()
