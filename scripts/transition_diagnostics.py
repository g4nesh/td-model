"""Seed-order control and secondary timing analysis. Never fit to evaluation data."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.transition_results import load, CUTOFFS, METHODS, STEPS, ranking


def first_hit(values):
    """First queried loss at or below 3 nats. A miss receives the next grid index."""
    hit = np.asarray(values) <= 3.
    return np.where(hit.any(axis=1), STEPS[hit.argmax(axis=1)], STEPS[-1] + 40)


def decompose(error, groups):
    """Exact squared-error components relative to each four-seed group's mean."""
    within = np.zeros_like(error)
    for ix in groups:
        within[ix] = error[ix] - error[ix].mean(axis=0)
    return dict(total_rmse=float(np.sqrt(np.mean(error**2))),
                group_mean_rmse=float(np.sqrt(np.mean((error-within)**2))),
                within_group_rmse=float(np.sqrt(np.mean(within**2))))


def summarize(root):
    rows, rates, saved, _ = load(root)
    truth = np.array([r["loss"][5:] for r in rows])
    actual = first_hit(truth)
    groups = [[i for i, r in enumerate(rows) if r["lr"] == lr and r["schedule"] == sched]
              for lr in rates for sched in ("flat", "cosine")]
    out = dict(scope="Secondary diagnostics. First hit at or below 3 nats at steps 200:800:40. "
               "Hits by the first query are left censored. Misses are assigned 840.",
               observed_by_200=int((actual == 200).sum()), observed_misses=int((actual > 800).sum()),
               by_cutoff={})
    for c in CUTOFFS:
        prefix = np.array([r["loss"][c//40] for r in rows])
        results = {"last_loss_ranking": ranking(np.repeat(prefix[:, None], 16, axis=1), truth, rows)}
        for m in METHODS:
            pred = np.array([saved[r["run_id"], c, m] for r in rows])
            crossing = first_hit(pred)
            results[m] = dict(first_hit_mae_steps=float(abs(actual-crossing).mean()),
                              predicted_misses=int((crossing > 800).sum()),
                              early_mae=float(np.abs(truth[:, :5] - pred[:, :5]).mean()),
                              late_mae=float(np.abs(truth[:, 5:] - pred[:, 5:]).mean()),
                              **decompose(pred-truth, groups))
        out["by_cutoff"][str(c)] = results
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), sort_keys=True, indent=2, allow_nan=False))
