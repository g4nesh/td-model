"""Recipe-disjoint exploratory trajectory forecasts from a fixed 5% prefix.

Historical training labels are available to fit; prediction reads only recipe,
four prefix losses and declared prefix-state summaries. No tuning or prospective
sealing is performed. Loss units are validation nats/byte.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

PLAN_FIELDS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed"}
FRACTIONS = np.arange(2, 21, dtype=float) / 20
PREFIX_FRACTIONS = (0., .01, .025, .05)
SEEDS = (17, 29, 43)
FIT_METHODS = ("time", "lr_clock", "progress", "progress_loss", "progress_update", "progress_full")
METHODS = ("lookup",) + FIT_METHODS + ("progress_swap",)
POWERS = (.5, .75, 1., 1.5, 2.5)
EPOCHS = 400


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_plan(plan):
    if not isinstance(plan, list) or not plan:
        raise ValueError("Plan must be a nonempty JSON list")
    recipes, ids, pairs = defaultdict(list), set(), {}
    for row in plan:
        if set(row) != PLAN_FIELDS:
            raise ValueError("Plan fields must match the declared contract exactly")
        rid = row["run_id"]
        if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", rid) or rid in ids:
            raise ValueError("Run IDs must be unique safe filenames")
        ids.add(rid)
        if not isinstance(row["recipe"], str) or not row["recipe"]:
            raise ValueError("Recipe must be a nonempty string")
        if not finite_number(row["lr"]) or row["lr"] <= 0 or not finite_number(row["wd"]) or row["wd"] < 0:
            raise ValueError("Invalid learning rate or weight decay")
        if type(row["steps"]) is not int or row["steps"] not in (200, 400) or row["schedule"] not in ("flat", "cosine"):
            raise ValueError("Expected 200/400 steps and flat/cosine schedule")
        if type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32:
            raise ValueError("Invalid seed")
        pair = (row["lr"], row["wd"])
        if pair in pairs and pairs[pair] != row["recipe"]:
            raise ValueError("One lr/wd pair must have one recipe identity")
        pairs[pair] = row["recipe"]
        recipes[row["recipe"]].append(row)
    if len(recipes) < 4:
        raise ValueError("Four recipe-disjoint folds require at least four recipes")
    for rows in recipes.values():
        valid = len(rows) == 8 and len({(r["lr"], r["wd"]) for r in rows}) == 1
        for steps in (200, 400):
            subset = [r for r in rows if r["steps"] == steps]
            seeds = {r["seed"] for r in subset}
            cells = {(r["seed"], r["schedule"]) for r in subset}
            valid &= len(seeds) == 2 and len(subset) == 4 and cells == set(itertools.product(seeds, ("flat", "cosine")))
        if not valid:
            raise ValueError("Each recipe/budget needs exactly two seeds reused across both schedules")
    return {recipe: index % 4 for index, recipe in enumerate(sorted(recipes))}


def load_inputs(plan, folder):
    validate_plan(plan)
    rows, state_keys = [], None
    for binding in sorted(plan, key=lambda r: r["run_id"]):
        row = json.loads((Path(folder) / (binding["run_id"] + ".json")).read_text())
        if set(row) != PLAN_FIELDS | {"prefix", "future", "state"} or any(row[k] != v for k, v in binding.items()):
            raise ValueError("Input does not match its exact planned fields")
        for key, count in (("prefix", 4), ("future", 19)):
            if not isinstance(row[key], list) or len(row[key]) != count or not all(finite_number(v) and v >= 0 for v in row[key]):
                raise ValueError(f"Invalid {key} loss vector")
        state = row["state"]
        if not isinstance(state, dict) or not state or any(not k.startswith(("grad_", "adam_", "loss_")) or not finite_number(v) for k, v in state.items()):
            raise ValueError("State must contain finite grad_, adam_, or loss_ summaries")
        keys = tuple(sorted(state))
        if not all(any(k.startswith(prefix) for k in keys) for prefix in ("grad_", "adam_", "loss_")):
            raise ValueError("All three state families must be present for the requested ablations")
        if state_keys is not None and keys != state_keys:
            raise ValueError("State fields must be identical across all runs")
        state_keys = keys
        rows.append(row)
    return rows, state_keys


def visible_features(rows, state_keys):
    """Deliberately does not inspect future labels, IDs, recipe names or seeds."""
    return np.asarray([[math.log10(r["lr"]), r["wd"], math.log(r["steps"]), float(r["schedule"] == "cosine"),
                        *r["prefix"], *(r["state"][k] for k in state_keys)] for r in rows], dtype=np.float64)


def state_mask(method, state_keys):
    if method not in FIT_METHODS:
        raise ValueError("Unknown fitted method")
    permitted = lambda k: method == "progress_full" or (method == "progress_loss" and k.startswith("loss_")) or (method == "progress_update" and k.startswith(("grad_", "adam_")))
    return np.asarray([1.] * 8 + [float(permitted(k)) for k in state_keys])


def fit_feature_transform(train, state_keys, method):
    """Constant training columns stay masked even when targets leave support.

    A source-only flat schedule or 200-step budget cannot identify a neural
    coefficient for a different schedule/budget. Its analytic clock is still
    supplied independently; no randomly initialized coefficient is activated.
    """
    x = visible_features(train, state_keys)
    mean, scale = x.mean(0), x.std(0)
    constant = scale < 1e-10
    scale[constant] = 1.
    mask = state_mask(method, state_keys) * (~constant)
    return {"mean": mean.tolist(), "scale": scale.tolist(), "mask": mask.tolist(),
            "constant_columns": constant.tolist(), "constant_threshold": 1e-10,
            "state_keys": list(state_keys)}


def lr_multipliers(steps, schedule):
    t = np.arange(1, steps + 1, dtype=float) / steps
    decay = np.ones(steps) if schedule == "flat" else .1 + .45 * (1 + np.cos(np.pi * (t - .05) / .95))
    return np.where(t <= .05, t / .05, decay)


def clocks(rows):
    result = []
    for row in rows:
        n = row["steps"]
        cumulative = np.r_[0., np.cumsum(lr_multipliers(n, row["schedule"]))]
        cutoff = n // 20
        result.append((cumulative[np.rint(FRACTIONS * n).astype(int)] - cumulative[cutoff]) / (cumulative[-1] - cumulative[cutoff]))
    return np.asarray(result, dtype=np.float32)


class TrajectoryNet(nn.Module if nn is not None else object):
    """Equal-capacity heads; active gates feed prediction in every control.

    Progress arms warp the analytic LR clock with a convex mixture of monotone
    powers. Monotone progress does not require validation loss to be monotone.
    """
    def __init__(self, dimensions, method):
        if torch is None:
            raise RuntimeError("Install the project training extra (PyTorch)")
        super().__init__()
        self.method = method
        self.encoder = nn.Sequential(nn.Linear(dimensions, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh())
        self.gate = nn.Linear(32, len(POWERS))
        self.head = nn.Sequential(nn.Linear(32 + len(POWERS) + 1, 32), nn.Tanh(), nn.Linear(32, 1))
        self.register_buffer("powers", torch.tensor(POWERS, dtype=torch.float32))

    def forward(self, features, clock):
        z = self.encoder(features)
        weights = self.gate(z).softmax(dim=-1)
        if self.method == "time":
            coordinate = torch.tensor((FRACTIONS - .05) / .95, device=z.device, dtype=z.dtype).expand(len(z), -1)
        elif self.method == "lr_clock":
            coordinate = clock
        else:
            coordinate = (clock[..., None].pow(self.powers) * weights[:, None, :]).sum(-1)
        context = torch.cat((z, weights), dim=-1)[:, None, :].expand(-1, clock.shape[1], -1)
        return self.head(torch.cat((context, coordinate[..., None]), dim=-1)).squeeze(-1), coordinate, weights


def deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def fit_one(train, state_keys, method, seed, device, epochs=EPOCHS):
    if torch is None:
        raise RuntimeError("PyTorch is required")
    deterministic(seed)
    x = visible_features(train, state_keys)
    transform = fit_feature_transform(train, state_keys, method)
    mean, scale, mask = (np.asarray(transform[k]) for k in ("mean", "scale", "mask"))
    y = np.asarray([r["future"] for r in train], dtype=np.float64)
    ym, ys = float(y.mean()), max(float(y.std()), 1e-6)
    transform.update(target_mean=ym, target_scale=ys)
    model = TrajectoryNet(x.shape[1], method).to(device)
    tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    xt, yt, ct = tensor((x - mean) / scale * mask), tensor((y - ym) / ys), tensor(clocks(train))
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=.0001, foreach=False)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction, _, _ = model(xt, ct)
        loss = (prediction - yt).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    return model, transform, float(loss.detach().cpu())


def predict(model, transform, rows, device):
    x = visible_features(rows, transform["state_keys"])
    x = (x - np.asarray(transform["mean"])) / np.asarray(transform["scale"]) * np.asarray(transform["mask"])
    with torch.no_grad():
        p, coordinate, weights = model(torch.as_tensor(x, device=device, dtype=torch.float32),
                                       torch.as_tensor(clocks(rows), device=device, dtype=torch.float32))
    p = p.cpu().numpy().astype(float) * transform["target_scale"] + transform["target_mean"]
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite forecast")
    return np.maximum(p, 0), coordinate.cpu().numpy(), weights.cpu().numpy()


def swapped_state(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["recipe"], r["steps"], r["schedule"])].append(r)
    swapped, donors = [], {}
    for row in rows:
        cell = cells[(row["recipe"], row["steps"], row["schedule"])]
        other = [r for r in cell if r["seed"] != row["seed"]]
        if len(cell) != 2 or len(other) != 1:
            raise ValueError("State swap requires two held-out seeds per matched cell")
        donor = other[0]
        swapped.append({**row, "state": dict(donor["state"])})
        donors[row["run_id"]] = donor["run_id"]
    return swapped, donors


def lookup(train, target, transfer=None):
    """Mean training curves at matched lr/budget/schedule, averaging other WDs.

    Missing LR levels use fixed log-LR interpolation, with endpoint clamping.
    No held-out future value is read; every contributing run ID is recorded.
    """
    candidates = [r for r in train if (transfer == "steps" or r["steps"] == target["steps"])
                  and (transfer == "schedule" or r["schedule"] == target["schedule"])]
    if not candidates:
        raise ValueError("Lookup has no same-budget/schedule training support")
    levels = sorted({r["lr"] for r in candidates})
    exact = target["lr"] in levels
    selected = [r for r in candidates if r["lr"] == target["lr"]] if exact else candidates
    if exact:
        prediction = np.mean([r["future"] for r in selected], axis=0)
        policy = "same_lr_steps_schedule_mean"
    else:
        means = np.asarray([np.mean([r["future"] for r in candidates if r["lr"] == lr], axis=0) for lr in levels])
        prediction = np.asarray([np.interp(math.log(target["lr"]), np.log(levels), means[:, j]) for j in range(19)])
        policy = "log_lr_interpolation_endpoint_clamped"
    return prediction, {"policy": (f"source_{transfer}_curves_" if transfer else "") + policy,
                        "training_run_ids": sorted(r["run_id"] for r in selected)}


def split_rows(rows, folds, transfer=None):
    if transfer not in (None, "steps", "schedule"):
        raise ValueError("Unknown transfer split")
    if transfer is not None:
        source = 200 if transfer == "steps" else "flat"
        return [(f, [r for r in rows if r[transfer] == source and folds[r["recipe"]] != f],
                 [r for r in rows if r[transfer] != source and folds[r["recipe"]] == f]) for f in range(4)]
    return [(f, [r for r in rows if folds[r["recipe"]] != f], [r for r in rows if folds[r["recipe"]] == f]) for f in range(4)]


def run(plan_path, input_dir, output, device="cuda", *, epochs=EPOCHS, transfer=None):
    if torch is None:
        raise RuntimeError("PyTorch is required; install the project training extra")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started, process_started = time.perf_counter(), time.process_time()
    try:
        plan = json.loads(Path(plan_path).read_text())
        folds = validate_plan(plan)
        rows, state_keys = load_inputs(plan, input_dir)
        splits = split_rows(rows, folds, transfer)
        fitted_methods = FIT_METHODS if transfer is None else FIT_METHODS[:3]
        methods = METHODS if transfer is None else ("lookup",) + fitted_methods
        target_rows = [r for _, _, held in splits for r in held]
        if torch.device(device).type not in ("cpu", "cuda") or (torch.device(device).type == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested CPU/CUDA device is unavailable; no fallback")
        if type(epochs) is not int or epochs < 1:
            raise ValueError("Epochs must be positive")
        torch.set_num_threads(1)
        manifest = {"plan_sha256": sha(plan_path), "source_sha256": sha(__file__),
                    "input_sha256": {r["run_id"]: sha(Path(input_dir) / (r["run_id"] + ".json")) for r in rows},
                    "folds": folds, "run_ids": [r["run_id"] for r in rows], "state_keys": list(state_keys),
                    "epochs": epochs, "seeds": list(SEEDS), "device": str(device), "torch": torch.__version__,
                    "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
                    "methods": list(methods), "prefix_fractions": list(PREFIX_FRACTIONS), "query_fractions": FRACTIONS.tolist(),
                    "split": "recipe_round_robin_4fold" if transfer is None else ("200_to_400_steps" if transfer == "steps" else "flat_to_cosine"),
                    "split_bindings": [{"fold": f, "train_run_ids": [r["run_id"] for r in train], "test_run_ids": [r["run_id"] for r in held]} for f, train, held in splits],
                    "loss_unit": "validation_nats_per_byte", "objective": "equal-run equal-query standardized MSE",
                    "optimizer": {"name": "Adam", "lr": .003, "weight_decay": .0001, "gradient_clip": 5.},
                    "constant_features": "Training standard deviation below 1e-10: scale=1 and mask=0 at both fitting and prediction; analytic clock remains available",
                    "clock": "discrete updates k=1..N; linear warmup through 5%, then flat=1 or cosine to .1; cumulative remaining LR normalized to one",
                    "warp": {"input": "analytic_lr_clock", "bases": list(POWERS), "weights": "context-conditioned softmax"},
                    "visibility": "Four prefix losses and state asserted by collector to be measured by 5%; forecaster cannot certify timestamps from scalar-only files",
                    "scope": "Exploratory recipe-disjoint CV, optionally source-direction-only fitting and target-direction-only evaluation. No tuning, calibrated uncertainty, prospective sealing, or model-size transfer claim"}
        write_json(output / "manifest.json", manifest)
        accumulated = defaultdict(list)
        with (output / "individual-predictions.jsonl").open("w") as individual, (output / "fit-provenance.jsonl").open("w") as fits:
            for fold, train, test in splits:
                if {r["recipe"] for r in train} & {r["recipe"] for r in test}:
                    raise ValueError("Recipe leakage")
                for target in test:
                    p, evidence = lookup(train, target, transfer)
                    accumulated[(target["run_id"], "lookup")].append(p)
                    individual.write(json.dumps({"run_id": target["run_id"], "method": "lookup", "fold": fold,
                                                 "seed": None, "prediction": p.tolist(), **evidence}) + "\n")
                swapped, donors = swapped_state(test) if transfer is None else ([], {})
                for method in fitted_methods:
                    for seed in SEEDS:
                        stamp = {"fold": fold, "method": method, "seed": seed, "train_run_ids": [r["run_id"] for r in train],
                                 "test_run_ids": [r["run_id"] for r in test]}
                        fits.write(json.dumps({**stamp, "status": "started"}) + "\n"); fits.flush()
                        sync(device); t0, cpu0 = time.perf_counter(), time.process_time()
                        model, transform, loss = fit_one(train, state_keys, method, seed, device, epochs)
                        weights_path = output / f"fold-{fold}-{method}-{seed}.pt"
                        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                    "method": method, "transform": transform, "input_dimensions": len(transform["mean"]),
                                    "epochs": epochs, "seed": seed}, weights_path)
                        for label, contexts in [(method, test)] + ([("progress_swap", swapped)] if method == "progress_full" else []):
                            p, coordinates, weights = predict(model, transform, contexts, device)
                            for j, target in enumerate(contexts):
                                accumulated[(target["run_id"], label)].append(p[j])
                                receipt = {"run_id": target["run_id"], "method": label, "fold": fold, "seed": seed,
                                           "prediction": p[j].tolist(), "coordinate": coordinates[j].tolist(), "warp_weights": weights[j].tolist()}
                                if label == "progress_swap":
                                    receipt["state_donor_run_id"] = donors[target["run_id"]]
                                individual.write(json.dumps(receipt, allow_nan=False) + "\n")
                        individual.flush(); sync(device)
                        fits.write(json.dumps({**stamp, "status": "completed", "wall_seconds": time.perf_counter() - t0,
                                               "process_cpu_seconds": time.process_time() - cpu0, "training_mse": loss,
                                               "parameters": sum(p.numel() for p in model.parameters()),
                                               "weights": weights_path.name, "weights_sha256": sha(weights_path)}) + "\n"); fits.flush()
            with (output / "predictions.jsonl").open("w") as final:
                for row in sorted(target_rows, key=lambda r: r["run_id"]):
                    for method in methods:
                        values = accumulated[(row["run_id"], method)]
                        if len(values) != (1 if method == "lookup" else len(SEEDS)):
                            raise ValueError("Incomplete init-seed ensemble")
                        final.write(json.dumps({"run_id": row["run_id"], "method": method,
                                                "prediction": np.mean(values, axis=0).tolist()}, allow_nan=False) + "\n")
        summary = {"status": "completed", "runs": len(rows), "predicted_runs": len(target_rows), "recipes": len(folds), "folds": len(splits),
                   "fits": len(splits) * len(fitted_methods) * len(SEEDS), "prediction_rows": len(target_rows) * len(methods),
                   "wall_seconds": time.perf_counter() - started, "process_cpu_seconds": time.process_time() - process_started}
        write_json(output / "summary.json", summary)
        write_json(output / "artifact-manifest.json", {"files": [{"path": p.name, "sha256": sha(p), "bytes": p.stat().st_size}
                                                                  for p in sorted(output.iterdir()) if p.is_file()]})
        return summary
    except Exception as exc:
        write_json(output / "failure.json", {"status": "failed", "error_type": type(exc).__name__, "message": str(exc),
                                             "wall_seconds": time.perf_counter() - started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--transfer", action="store_true", help="After primary CV, also fit source-only 200→400 and flat→cosine controls in separate subdirectories")
    args = parser.parse_args()
    result = {"primary": run(args.plan, args.input, args.output, args.device)}
    if args.transfer:
        for mode, name in (("steps", "transfer-200-to-400"), ("schedule", "transfer-flat-to-cosine")):
            result[name] = run(args.plan, args.input, args.output / name, args.device, transfer=mode)
        write_json(args.output / "transfer-index.json", result)
        write_json(args.output / "artifact-manifest.json", {"files": [{"path": str(p.relative_to(args.output)), "sha256": sha(p), "bytes": p.stat().st_size}
                    for p in sorted(args.output.rglob("*")) if p.is_file() and p != args.output / "artifact-manifest.json"]})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
