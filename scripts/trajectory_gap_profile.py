"""Exploratory timing of the paired state signal, after the main comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tdmodel.trajectory_audit import read_lines
from tdmodel.trajectory_collect import file_sha
from tdmodel.trajectory_metrics import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, QUERIES


def profile(folder):
    for name, digest in json.loads((folder / "sha256.json").read_text()).items():
        if file_sha(folder / name) != digest:
            raise ValueError(f"Changed file {name}")
    pairs = json.loads((folder / "contexts.json").read_text())
    ids = [row["pair_id"] for row in pairs]
    groups = np.array([row["recipe"] for row in pairs])
    recipes = sorted(set(groups))
    inputs = folder.parent / "inputs"

    def future(name):
        return np.array(json.loads((inputs / f"{name}.json").read_text())["future"])

    y = np.array([future(row["higher_run_id"]) - future(row["lower_run_id"]) for row in pairs])
    predictions = read_lines(folder / "predictions.jsonl")
    by_key = {(row["pair_id"], row["method"]): row["prediction"] for row in predictions}
    methods = ("zero", "prefix", "loss", "update", "full")
    if len(by_key) != len(predictions) or len(by_key) != len(ids)*len(methods):
        raise ValueError("Unexpected pair predictions")
    errors = {m: np.abs(np.array([by_key[key, m] for key in ids]) - y) for m in methods}
    delta = errors["prefix"] - errors["full"]
    by_recipe = np.array([delta[groups == recipe].mean(axis=0) for recipe in recipes])
    ix = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(recipes), (BOOTSTRAP_DRAWS, len(recipes)))
    lo, hi = np.quantile(by_recipe[ix].mean(axis=1), [.025, .975], axis=0)
    for j, fraction in enumerate(QUERIES):
        yield {"fraction": fraction, **{m: errors[m][:, j].mean() for m in methods},
               "prefix_minus_full": by_recipe[:, j].mean(), "recipe_wins_full": int((by_recipe[:, j] > 0).sum()),
               "recipes": len(recipes), "descriptive_low": lo[j], "descriptive_high": hi[j]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gaps", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(profile(args.gaps))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
