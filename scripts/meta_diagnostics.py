"""Descriptive mechanism checks after a frozen meta-study has already been scored.

No training, selection or change to the sealed predictions. Counterfactuals use
another seed's state at the same rate and schedule. These inputs can be atypical.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.meta_results import load_contract, target_rows
from tdmodel.horizon_metrics import check, read
from tdmodel.meta_freeze import predict
from tdmodel.trajectory_collect import file_sha, write_json

PAIRS = {
    "centered_full": "frozen_20", "timing_full": "timing_loss", "residual_full": "residual_loss",
    **{f"meta_{name}_full": f"meta_{name}_loss" for name in ("ridge", "kernel", "neighbors", "rank")},
}


def decomposition(delta):
    """Input axes are LR, schedule, seed and query. Decomposition is exact for MSE."""
    check(delta.shape[1:] == (2, 4, 16) and np.isfinite(delta).all(), "Invalid error panel")
    mean = delta.mean(axis=2, keepdims=True)
    shared = float(np.mean(mean**2))
    within = float(np.mean((delta-mean)**2))
    total = float(np.mean(delta**2))
    check(np.isclose(total, shared + within, atol=1e-12, rtol=0), "Decomposition failure")
    return dict(mse=total, recipe_mean_error_mse=shared, within_recipe_seed_error_mse=within,
                early_mae=float(abs(delta[..., :5]).mean()),
                middle_mae=float(abs(delta[..., 5:10]).mean()),
                late_mae=float(abs(delta[..., 10:]).mean()))


def sensitivity(gains):
    d = np.asarray(gains, float)
    check(d.ndim == 1 and len(d) > 1 and np.isfinite(d).all(), "Invalid gain panel")
    return dict(mean_gain=float(d.mean()), rate_wins=int((d>0).sum()), gains=d.tolist(),
                omit_each_rate=((d.sum()-d)/(len(d)-1)).tolist())


def swap(model, inputs, by_group, function=predict):
    """Average *errors* across all other seeds. Never average their forecasts first."""
    for (lr, schedule), group in sorted(by_group.items()):
        check(len(set(group)) == len(group) == 4, "Expected four distinct seeds")
        for rid in sorted(group):
            x = inputs[rid]
            check((x["lr"], x["schedule"]) == (lr, schedule), "Mixed recipe")
            expected = function(model, x)
            for other in sorted(group):
                if rid == other:
                    continue
                donor = inputs[other]
                check((donor["lr"], donor["schedule"]) == (lr, schedule), "Wrong state donor")
                y = function(model, {**x, "state": donor["state"]})
                for name in PAIRS.values():
                    check(y[name] == expected[name], f"Loss-only model used state: {name}")
                yield dict(run_id=rid, donor=other, forecasts={m:y[m] for m in PAIRS})


def run(root, report, dest):
    # Require both the independent audit and the post-selection report before any swaps.
    audit = read(report/"audit.json")
    metrics = read(report/"metrics.json")
    check(audit["status"] == "passed" and file_sha(root/"lock.json") == audit["preserved_lock_sha256"],
          "Missing study audit")
    plan, targets, supplied, hashes = load_contract(root)
    check(all(metrics["provenance"][k] == v for k,v in hashes.items()), "Wrong study")
    rows, outcomes = target_rows(root, targets)
    check(metrics["provenance"]["target_sha256"] == outcomes, "Changed outcomes")
    rows.sort(key=lambda r:(r["lr"], r["schedule"], r["seed"]))
    ids = [r["run_id"] for r in rows]
    groups, inputs = defaultdict(list), {}
    for row in rows:
        rid = row["run_id"]
        groups[row["lr"],row["schedule"]].append(rid)
        path = root/"locks"/f"{rid}-160.json"
        check(file_sha(path) == row["locks"]["160"]["sha256"], "Changed observation")
        inputs[rid] = read(path)["visible"]
    check(file_sha(root/"model.json") == read(root/"lock.json")["model"], "Changed weights")
    model = read(root/"model.json")
    rates = sorted({r["lr"] for r in rows})
    truth = np.array([r["loss"][5:] for r in rows])
    errors = {m:(np.array([supplied[rid,m] for rid in ids])-truth).reshape(12,2,4,16)
              for m in plan["methods"]}
    maes = {m:np.abs(e).mean(axis=(1,2,3)) for m,e in errors.items()}
    stress = defaultdict(list)
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest/"state-swaps.jsonl"
    with archive.open("x") as f:
        for item in swap(model, inputs, groups):
            print(json.dumps(item, allow_nan=False, sort_keys=True), file=f)
            stress[item["run_id"]].append(item["forecasts"])
    check(len(stress) == 96 and all(len(x) == 3 for x in stress.values()), "Incomplete swaps")
    pairs = {}
    for state, loss in PAIRS.items():
        wrong = np.array([[v[state] for v in stress[rid]] for rid in ids])
        swapped = abs(wrong - truth[:,None,:]).mean(axis=(1,2)).reshape(12,2,4).mean(axis=(1,2))
        pairs[state] = dict(loss_method=loss, state_mae=float(maes[state].mean()),
                            loss_mae=float(maes[loss].mean()), swapped_mae=float(swapped.mean()),
                            adding_state=sensitivity(maes[loss]-maes[state]),
                            correct_over_mismatched=sensitivity(swapped-maes[state]))
    result = dict(
        scope="Exploratory after selection. Swapped states can be inconsistent with losses. No causal inference.",
        rates=rates, schedules=["cosine","flat"], runs=len(rows),
        windows=[[200,360],[400,560],[600,800]], paired_state_comparisons=pairs,
        definition="Positive gains favor the real state. Swap MAE averages errors over all three other seeds per run.",
        swap_records=sum(map(len,stress.values())), swaps_sha256=file_sha(archive),
        gain_vs_recipe={m:sensitivity(maes["recipe_mean"]-v) for m,v in maes.items()},
        decomposition={m:decomposition(v) for m,v in errors.items()},
        metrics_sha256=file_sha(report/"metrics.json"), source_sha256=file_sha(__file__))
    write_json(dest/"diagnostics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","report","dest"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.report, args.dest)
