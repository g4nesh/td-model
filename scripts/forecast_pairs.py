"""Distinguish recipe accuracy from information about an individual training start."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tdmodel.horizon_collect import check_lock
from tdmodel.horizon_metrics import DRAWS, SEED, compare, evaluate, gap_score, read, score


def paired(prediction, truth):
    """Adjacent rows are matched seeds. The swap control uses no new model fits."""
    if truth.shape != prediction.shape or truth.ndim != 2 or len(truth)%2:
        raise ValueError("Expected equal complete two-seed grids")
    gap = lambda panel: panel[1::2] - panel[::2]
    seed = gap_score(gap(prediction), gap(truth))
    swapped = prediction[np.arange(len(truth)) ^ 1]
    delta = abs(swapped-truth)-abs(prediction-truth)
    return dict(gap_mae=seed["trajectory_mae"], gap_endpoint=seed["endpoint_mae"],
                gap_sign=seed["endpoint_sign"]["accuracy_nonzero_truth"] if np.any(gap(prediction)[:,-1]) else None,
                zero_gap_endpoint=seed["zero_endpoint_mae"], zero_gap_mae=seed["zero_trajectory_mae"],
                swap_gain=float(delta.mean()),swap_endpoint_gain=float(delta[:,-1].mean()))


def panel(root, steps):
    check_lock(root)
    metrics = evaluate(root)
    plan = sorted([r for r in read(root/"plan.json") if r["steps"]==steps],
                  key=lambda r:(r["recipe"],r["cohort"],r["seed"]))
    groups = np.array([r["recipe"] for r in plan])
    labels = sorted(set(groups))
    if not plan or any(a["recipe"]!=b["recipe"] or a["cohort"]!=b["cohort"] or a["seed"]>=b["seed"]
                       for a,b in zip(plan[::2],plan[1::2])):
        raise ValueError("Wrong seed ordering")
    truth = np.array([read(root/"outcomes"/(r["run_id"]+".json"))["future"] for r in plan])
    entries = [json.loads(s) for s in (root/"forecasts/predictions.jsonl").read_text().splitlines()]
    values = {(r["run_id"],r["method"]):r["prediction"] for r in entries}
    models = {m:np.array([values[r["run_id"],m] for r in plan]) for m in metrics["population"]["methods"]}
    records = []
    for name, pred in models.items():
        for cohort in ["pooled"]+sorted(set(r["cohort"] for r in plan)):
            ix = np.array([r["cohort"]==cohort or cohort=="pooled" for r in plan])
            stats = score(pred[ix],truth[ix])
            metrics_row = {k:stats[k] for k in ("runs","trajectory_mae","from_25pct_mae","last_half_mae",
                                                "endpoint_mae","endpoint_signed_bias")}
            for pct in (1,2,5):
                band = stats["relative_perplexity_hits"][str(pct/100)]
                for key in ("endpoint_count","all_count"):
                    metrics_row[f"{key}_{pct}pct"] = band[key]
            records.append(dict(steps=steps,cohort=cohort,method=name,**metrics_row,**paired(pred[ix],truth[ix])))
    controls = [("blend","anchor"),("blend","anchor_600"),("anchor_state","anchor_prefix"),
                ("anchor_state","anchor"),("paired_state","paired_scalar"),
                ("paired_state","anchor_600_debiased"),("routed","blend"),("blend_debiased","blend")]
    draws = np.random.default_rng(SEED).integers(0,len(labels),(DRAWS,len(labels)))
    differences = {}
    for a,b in controls:
        if a not in models:
            continue
        x, y = models[a]-truth, models[b]-truth
        differences[a+"_vs_"+b] = {
            "absolute":compare(abs(y),abs(x),groups,labels,draws),
            "seed_gap":compare(abs(y[1::2]-y[::2]),abs(x[1::2]-x[::2]),groups[::2],labels,draws)}
    return records, differences


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    result, rows = {}, []
    for steps in (400,800,1200):
        path=args.root/"extension" if steps==1200 else args.root
        records,result[steps]=panel(path,steps)
        rows.extend(records)
    with (args.report/"paired-seeds.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.report/"paired-comparisons.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
