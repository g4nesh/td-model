"""Read-only independent NumPy audit of a donor-centered residual pilot.

Usage: python scripts/verify_trajectory_residual.py ORIGINAL_ROOT RESIDUAL_OUTPUT
No estimator imports, fitting, artifact writes or GPU operations are performed.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


FIELDS = {"run_id", "recipe", "lr", "wd", "steps", "schedule", "seed"}
BLOCKS = {"prefix": ("prefix",), "loss": ("prefix", "loss"),
          "full": ("prefix", "loss", "update")}
TOLERANCE = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def loads(text):
    def bad(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=bad)


def read(path):
    return loads(Path(path).read_text())


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def vector(value, n, label):
    require(isinstance(value, list) and len(value) == n and all(number(v) for v in value),
            f"Invalid {label}")
    return np.array(value, dtype=np.float64)


def prediction_rows(path, methods, ids, ignore_other=False):
    result = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = loads(line)
        require(isinstance(row, dict) and {"run_id", "method", "prediction"} <= set(row), "Invalid prediction row")
        if ignore_other and row["method"] not in methods:
            continue
        require(row["run_id"] in ids and row["method"] in methods, "Unknown prediction run/method")
        key = row["run_id"], row["method"]
        require(key not in result, "Duplicate prediction")
        result[key] = vector(row["prediction"], 19, "prediction vector")
    require(set(result) == set(itertools.product(ids, methods)), "Incomplete prediction coverage")
    return result


def verify(root, output):
    root, output = Path(root), Path(output)
    plan = read(root / "plan.json")
    require(isinstance(plan, list) and len(plan) == 192, "Expected the complete 192-run plan")
    ids, recipes, pairs, cells = set(), {}, {}, set()
    rows, state_keys = {}, None
    for binding in plan:
        require(isinstance(binding, dict) and set(binding) == FIELDS, "Invalid plan fields")
        rid, recipe = binding["run_id"], binding["recipe"]
        require(isinstance(rid, str) and rid not in ids and rid not in ("", ".", "..") and
                Path(rid).name == rid and "/" not in rid and "\\" not in rid, "Invalid run ID")
        require(isinstance(recipe, str) and recipe, "Invalid recipe")
        require(number(binding["lr"]) and binding["lr"] > 0 and number(binding["wd"]) and binding["wd"] >= 0,
                "Invalid LR/WD")
        require(type(binding["seed"]) is int and type(binding["steps"]) is int and
                binding["steps"] in (200, 400) and binding["schedule"] in ("flat", "cosine"), "Invalid plan cell")
        pair = (binding["lr"], binding["wd"])
        require(recipes.setdefault(recipe, pair) == pair and pairs.setdefault(pair, recipe) == recipe,
                "Recipe/LR/WD identity mismatch")
        cell = (recipe, binding["steps"], binding["schedule"], binding["seed"])
        require(cell not in cells, "Repeated plan cell")
        ids.add(rid)
        cells.add(cell)
        row = read(root / "inputs" / (rid + ".json"))
        require(isinstance(row, dict) and set(row) == FIELDS | {"prefix", "future", "state"} and
                all(type(row[k]) is type(binding[k]) and row[k] == binding[k] for k in FIELDS), "Input/plan mismatch")
        vector(row["prefix"], 4, "prefix")
        vector(row["future"], 19, "future")
        require(isinstance(row["state"], dict) and row["state"] and
                all(isinstance(k, str) and k.startswith(("loss_", "grad_", "adam_")) and number(v)
                    for k, v in row["state"].items()), "Invalid state")
        keys = sorted(row["state"])
        require(state_keys is None or keys == state_keys, "Inconsistent state schema")
        state_keys = keys
        rows[rid] = row
    require(len(recipes) == 24, "Expected 24 recipes")
    for recipe, steps in itertools.product(recipes, (200, 400)):
        group = {c for c in cells if c[:2] == (recipe, steps)}
        seeds = {c[3] for c in group}
        require(len(seeds) == 2 and group == {(recipe, steps, schedule, seed)
                for schedule, seed in itertools.product(("flat", "cosine"), seeds)}, "Incomplete seed/schedule grid")
    schema = {"loss": [k for k in state_keys if k.startswith("loss_") and k != "loss_mean"],
              "update": [k for k in state_keys if k.startswith(("adam_", "grad_"))]}
    require(all(schema.values()), "Empty state block")
    features = {rid: {"prefix": np.array(r["prefix"]), **{name: np.array([r["state"][k] for k in keys])
                    for name, keys in schema.items()}} for rid, r in rows.items()}
    truth = {rid: np.array(r["future"]) for rid, r in rows.items()}
    folds = {recipe: i % 4 for i, recipe in enumerate(sorted(recipes))}
    supplied = prediction_rows(output / "predictions.jsonl", ("lookup", *BLOCKS), ids)
    original = prediction_rows(root / "forecast" / "predictions.jsonl", ("lookup",), ids, ignore_other=True)
    max_normal, max_prediction, max_lookup, donor_sets, fits, tested = 0., 0., 0., 0, 0, set()
    for fold in range(4):
        expected_train = {rid for rid, r in rows.items() if folds[r["recipe"]] != fold}
        expected_held = ids - expected_train
        require(not ({rows[r]["recipe"] for r in expected_train} & {rows[r]["recipe"] for r in expected_held}),
                "Outer recipe overlap")
        require(not tested.intersection(expected_held), "Held run appears twice")
        tested.update(expected_held)
        for method, names in BLOCKS.items():
            artifact = read(output / f"fold-{fold}-{method}.json")
            train, held = artifact["train_ids"], artifact["held_ids"]
            require(isinstance(train, list) and len(train) == len(expected_train) and set(train) == expected_train,
                    "Incorrect training IDs")
            require(isinstance(held, list) and len(held) == len(expected_held) and set(held) == expected_held,
                    "Incorrect held IDs")
            require(isinstance(artifact["donors"], dict) and set(artifact["donors"]) == ids, "Missing donor bindings")
            centered, residual, reference = {}, {}, {}
            for rid, r in rows.items():
                donors = artifact["donors"][rid]
                expected = {j for j in expected_train if rows[j]["recipe"] != r["recipe"] and
                            all(rows[j][key] == r[key] for key in ("lr", "steps", "schedule"))}
                require(expected, "Zero reference support")
                require(isinstance(donors, list) and len(donors) == len(expected) and set(donors) == expected,
                        f"Donor leakage or omitted support: fold {fold} {method} {rid}")
                donor_sets += 1
                reference[rid] = np.mean([truth[j] for j in donors], axis=0)
                residual[rid] = truth[rid] - reference[rid]
                centered[rid] = {name: features[rid][name] - np.mean([features[j][name] for j in donors], axis=0)
                                 for name in names}
            train_blocks, held_blocks = [], []
            for name in names:
                x = np.array([centered[rid][name] for rid in train])
                q = np.array([centered[rid][name] for rid in held])
                rms = np.sqrt(np.mean(x*x, axis=0))
                rms[rms == 0] = 1.
                train_blocks.append(x / rms / math.sqrt(x.shape[1]))
                held_blocks.append(q / rms / math.sqrt(x.shape[1]))
            z, q = np.concatenate(train_blocks, axis=1), np.concatenate(held_blocks, axis=1)
            raw_weights = artifact["weights"]
            require(isinstance(raw_weights, list), "Invalid coefficient matrix")
            weights = np.array([vector(v, 19, "coefficient row") for v in raw_weights])
            require(weights.shape == (z.shape[1], 19), "Coefficient dimension mismatch")
            target = np.array([residual[rid] for rid in train])
            require(np.isfinite(z).all() and np.isfinite(q).all() and np.isfinite(target).all(),
                    "Nonfinite centered/scaled values")
            normal = (z.T @ z + len(train)*.1*np.eye(z.shape[1])) @ weights - z.T @ target
            require(np.isfinite(normal).all(), "Nonfinite normal-equation residual")
            max_normal = max(max_normal, float(np.max(abs(normal))))
            reconstructed = q @ weights + np.array([reference[rid] for rid in held])
            require(np.isfinite(reconstructed).all(), "Nonfinite reconstructed prediction")
            max_prediction = max(max_prediction, max(float(np.max(abs(reconstructed[i] - supplied[rid, method])))
                                                     for i, rid in enumerate(held)))
            for rid in held:
                max_lookup = max(max_lookup, float(np.max(abs(reference[rid] - supplied[rid, "lookup"]))),
                                 float(np.max(abs(original[rid, "lookup"] - supplied[rid, "lookup"]))))
            fits += 1
    require(tested == ids, "Incomplete held prediction coverage")
    result = {"status": "passed", "runs": len(ids), "recipes": len(recipes), "folds": 4,
              "coefficient_matrices": fits, "prediction_rows": len(supplied), "donor_sets_checked": donor_sets,
              "max_coefficient_normal_equation_error": max_normal, "max_prediction_error": max_prediction,
              "max_original_lookup_error": max_lookup, "train_held_recipe_isolation": True,
              "donors_outer_train_only": True, "donors_exclude_own_recipe": True, "zero_support_rows": 0,
              "absolute_tolerance": TOLERANCE,
              "scope": "Independent reconstruction of this fixed saved pilot; no fitting or prospective/statistical-validity certification"}
    require(max_normal <= TOLERANCE and max_prediction <= TOLERANCE and max_lookup <= TOLERANCE,
            "Coefficient or prediction mismatch: " + json.dumps(result, allow_nan=False))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify(args.root, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
