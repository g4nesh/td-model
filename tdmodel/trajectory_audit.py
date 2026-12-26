"""Check the fitted cohort, model receipts and ensembles without deserializing weights."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np

from .trajectory_collect import file_sha, write_json
from .trajectory_metrics import _accuracy, _paired, METHODS
from .trajectory_panel import require


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def partitions(plan, transfer):
    folds = {recipe: i % 4 for i, recipe in enumerate(sorted({r["recipe"] for r in plan}))}
    source = {"steps": 200, "schedule": "flat"}.get(transfer)
    for fold in range(4):
        train = {r["run_id"] for r in plan if folds[r["recipe"]] != fold and
                 (transfer is None or r[transfer] == source)}
        test = {r["run_id"] for r in plan if folds[r["recipe"]] == fold and
                (transfer is None or r[transfer] != source)}
        yield train, test


def assert_split(row, splits):
    train, test = splits[row["fold"]]
    for key, ids in (("train_run_ids", train), ("test_run_ids", test)):
        require(len(row[key]) == len(ids) and set(row[key]) == ids, f"Wrong {key}")


def verify_swap(row, records):
    target, donor = records[row["run_id"]], records[row["state_donor_run_id"]]
    require(target["seed"] != donor["seed"] and all(target[k] == donor[k] for k in
            ("recipe", "steps", "schedule")), "Mismatched state donor")


def check_study(root, folder, transfer=None):
    plan = json.loads((root / "plan.json").read_text())
    data = {r["run_id"]: json.loads((root / "inputs" / (r["run_id"] + ".json")).read_text()) for r in plan}
    meta = json.loads((folder / "manifest.json").read_text())
    require(meta["plan_sha256"] == file_sha(root / "plan.json"), "Plan digest changed")
    require(meta["source_sha256"] == file_sha(Path(__file__).with_name("trajectory_forecast.py")), "Forecaster changed")
    require(meta["input_sha256"] == {k: file_sha(root / "inputs" / f"{k}.json") for k in data}, "Input changed")
    for entry in json.loads((folder / "artifact-manifest.json").read_text())["files"]:
        require(file_sha(folder / entry["path"]) == entry["sha256"], "Stored model or result changed")
    methods = METHODS[:4] if transfer else METHODS
    fitted = methods[1:] if transfer else methods[1:-1]
    seeds = (17, 29, 43)
    require(meta["epochs"] == 400 and tuple(meta["seeds"]) == seeds and tuple(meta["methods"]) == methods
            and meta["device"] == "cuda", "Unexpected model settings")
    splits = list(partitions(plan, transfer))
    targets = sorted(set.union(*(test for _, test in splits)))
    require(sorted(s["fold"] for s in meta["split_bindings"]) == list(range(4)), "Missing split")
    for s in meta["split_bindings"]:
        assert_split(s, splits)
    expected = set(itertools.product(range(4), fitted, seeds, ("started", "completed")))
    for fit in read_lines(folder / "fit-provenance.jsonl"):
        assert_split(fit, splits)
        key = tuple(fit[k] for k in ("fold", "method", "seed", "status"))
        require(key in expected, "Bad fit status or repeated fit")
        expected.remove(key)
        if fit["status"] == "completed":
            require(file_sha(folder / fit["weights"]) == fit["weights_sha256"], "Missing or changed fit")
    require(not expected, "Incomplete training")
    individual = defaultdict(dict)
    for r in read_lines(folder / "individual-predictions.jsonl"):
        rid, method, seed = r["run_id"], r["method"], r["seed"]
        train, test = splits[r["fold"]]
        require(rid in test and method in methods and seed not in individual[rid, method], "Bad prediction receipt")
        if method == "lookup":
            matched = sorted(k for k in train if all(data[k][x] == data[rid][x]
                             for x in ("steps", "schedule", "lr") if x != transfer))
            require(len(matched) == 6 and sorted(r["training_run_ids"]) == matched, "Lookup donors differ")
            np.testing.assert_allclose(r["prediction"], np.mean([data[k]["future"] for k in matched], axis=0),
                                       rtol=0, atol=1e-12)
        else:
            t = np.asarray(r["coordinate"])
            require(t.shape == (19,) and (np.diff(t) > 0).all() and t[0] > 0 and abs(t[-1]-1) < 1e-5,
                    "Invalid progress coordinate")
            if method == "progress_swap":
                verify_swap(r, data)
        individual[rid, method][seed] = r["prediction"]
    require(set(individual) == set(itertools.product(targets, methods)), "Incomplete predictions")
    ensemble = {}
    for r in read_lines(folder / "predictions.jsonl"):
        key = r["run_id"], r["method"]
        require(key not in ensemble and key in individual, "Repeated or unknown ensemble entry")
        members = individual[key]
        require(set(members) == ({None} if key[1] == "lookup" else set(seeds)), "Missing member")
        ensemble[key] = np.asarray(r["prediction"])
        np.testing.assert_allclose(ensemble[key], np.mean(list(members.values()), axis=0), rtol=0, atol=1e-12)
    require(set(ensemble) == set(individual), "Incomplete ensemble")
    results = {}
    truth = np.array([data[rid]["future"] for rid in targets])
    for method in methods:
        forecasts = np.array([ensemble[rid, method] for rid in targets])
        entry = _accuracy(forecasts, truth)
        if method != "lookup":
            entry["by_initialization"] = {str(seed): _accuracy(np.array(
                [individual[rid, method][seed] for rid in targets]), truth)["trajectory_mae"] for seed in seeds}
        if transfer is None:
            # Same initialization, data order and warmup. Difference is cosine minus flat.
            ix = {(data[r]["seed"], data[r]["schedule"]): i for i, r in enumerate(targets)}
            require(len(ix) == len(targets), "Expected unique seed per recipe and duration")
            flat, cosine = np.array([[ix[s, "flat"], ix[s, "cosine"]] for s in sorted({k[0] for k in ix})]).T
            entry["schedule_gap"] = _paired(forecasts[cosine]-forecasts[flat], truth[cosine]-truth[flat])
        results[method] = entry
    return {"verified_ensembles": len(ensemble), "verified_fit_receipts": len(fitted)*4*len(seeds),
            "verified_targets": len(targets), "methods": results, "transfer": transfer,
            "scope": "Recorded splits, input and weight hashes, lookup donors, seed swaps, monotonicity and ensemble arithmetic. No refitting."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    audits = {name: check_study(args.root, args.root / name, transfer) for name, transfer in
              (("forecast", None), ("transfer-200-to-400", "steps"), ("transfer-flat-to-cosine", "schedule"))}
    write_json(args.root / "forecast-audit.json", audits)
    for name, audit in audits.items():
        print(name, {m: round(v["trajectory_mae"], 6) for m, v in audit["methods"].items()})
