"""Audit and summarize the matched checkpoint search with two larger models.

The unit is a work. Within each work we average matched seeds, and for the
descriptive pooled comparison we also average models. The joint decision
requires every model and reference to pass for the frozen primary. The
one-sided t bounds condition on the realized calibration books and seeds.
"""
from __future__ import annotations

import argparse
import csv
from itertools import product
import json
from math import ceil, fsum, inf, isclose
from pathlib import Path
import re
from statistics import fmean

from scripts import average_report as prior
from scripts.check_direct_costs import MARGIN, N, T, require


OUT = Path("reports/matched-2026-12-30")
MODELS = ("s640", "g768")
PRIMARY = "matched2"
CALIBRATED = (PRIMARY, "matched1", "capped1", "capped2", "raw2")
REFERENCES = ("fixed2", "wide6")
NAMES = (*CALIBRATED, "prior1", "prior2", "early1", *REFERENCES)
POD_USD_PER_HOUR = 4.38
FIELDS = ("model", *prior.FIELDS)
COSTS = prior.COSTS
REPS = (0, 1)


def _panel(rows, overhead):
    setup = {}
    for fee in overhead:
        prior._validate(fee, ("model", "rep", *COSTS))
        key = fee["model"], fee["rep"]
        require(key not in setup, "Duplicate calibration")
        setup[key] = fee
    require(setup.keys() == set(product(MODELS, REPS)), "Wrong calibration panel")
    panel, owners, pairs, checkpoints = {}, {}, {}, {}
    for row in rows:
        prior._validate(row, FIELDS)
        book, model, rep, name = (row[k] for k in ("dataset", "model", "rep", "name"))
        seed, gpu = row["seed"], row["gpu"]
        require(isinstance(book, str) and book and book == book.strip() and model in MODELS
                and name in NAMES and type(seed) is int and 0 <= seed < 2**32
                and type(gpu) is int and gpu in (0, 1), "Invalid search identity")
        context = book, model, rep
        require(owners.setdefault((model, seed), context) == context and
                pairs.setdefault(context, (seed, gpu)) == (seed, gpu), "Unmatched seed or GPU")
        require(type(row["window"]) is int and row["window"] in (1, 2, 3)
                and type(row["fits"]) is int and row["fits"] == int(name[-1])
                and type(row["choice"]) is int and row["choice"] in range(12)
                and type(row["pct"]) is int and row["pct"] in range(5, 101, 5)
                and row["window"]*5 <= row["pct"]
                and (name != "early1" or (row["pct"] <= 50 and row["lr"] == .00175))
                and isinstance(row["weights"], str) and re.fullmatch("[0-9a-f]{64}", row["weights"]),
                "Invalid checkpoint")
        selected = (*context, row["choice"], row["pct"], row["window"])
        state = row["lr"], row["weights"], row["validation"], row["test_loss"]
        require(checkpoints.setdefault(selected, state) == state, "Shared checkpoint drift")
        cells = panel.setdefault(book, {})
        key = model, rep, name
        require(key not in cells, "Duplicate decision")
        cells[key] = row
    expected = set(product(MODELS, REPS, NAMES))
    require(len(panel) == N and all(c.keys() == expected for c in panel.values()),
            "Expected 24 works with complete paired seeds in both models")
    return dict(sorted(panel.items())), setup


def _means(records, price):
    means = {k: fmean(r[k] for r in records) for k in (*COSTS, "all_targets", "test_loss")}
    return dict(**means, usd=means["seconds"]*price/7200)


def _methods(panel, setup, models, reps, price):
    campaigns = list(product(models, reps))
    methods, groups = {}, {}
    for name in NAMES:
        observed, by_work = [], []
        charges = setup if name in CALIBRATED else {}
        for cells in panel.values():
            measured = [cells[m, i, name] for m, i in campaigns]
            observed.extend(measured)
            by_work.append(_means([prior._costs(r, charges.get((r["model"], r["rep"]), {}))
                                   for r in measured], price))
        groups[name] = by_work
        mean = _means(by_work, price)
        # Reconcile full charges independently against the physical ledger.
        for key in (*COSTS, "test_loss"):
            billed = fsum(r[key] for r in observed)
            if charges and key in COSTS:
                billed += fsum(charges[p][key] for p in campaigns)
            require(isclose(billed, mean[key]*len(observed), rel_tol=1e-12), "Charge mismatch")
        warm = _means([prior._costs(r, {}) for r in observed], price)
        methods[name] = dict(**mean, warm=warm, vs={}, decisions=len(observed),
                             window_counts={str(w): sum(r["window"] == w for r in observed)
                                            for w in (1, 2, 3)})
    for name, method in methods.items():
        joint = set(range(N))
        for ref in REFERENCES:
            if name == ref:
                continue
            v, winners = prior._contrast(groups[name], groups[ref])
            pairs = [(c[m, i, name], c[m, i, ref]) for c in panel.values() for m, i in campaigns]
            v["same_weights"] = sum(x["weights"] == y["weights"] for x, y in pairs)
            v["worse_decisions"] = sum(x["test_loss"] > y["test_loss"] for x, y in pairs)
            v["pass_zero"] = v["pass_all"] and v["zero_margin"]
            if name in CALIBRATED:
                # Point-estimate amortization only, at the observed warm means.
                thresholds = {}
                for key in ("seconds", "targets"):
                    headroom = methods[ref][key]/2 - method["warm"][key]
                    fee = fmean(setup[p][key] for p in campaigns)
                    thresholds[key] = ceil(fee/headroom) if headroom > 0 else None
                v["jobs_to_half_cost"] = thresholds
            method["vs"][ref] = v
            joint &= winners
        if name not in REFERENCES:
            method["half_cost_no_loss_books_all_refs"] = len(joint)
    return methods


def _verdict(cells):
    return dict(primary_pass=all(v["pass_all"] for v in cells),
                primary_pass_zero=all(v["pass_zero"] for v in cells),
                primary_pass_including_eval=all(v["pass_all"] and v["pass_all_targets"] for v in cells))


def summarize(rows, overhead, *, pod_usd_per_hour=POD_USD_PER_HOUR):
    """Check complete paired coverage and price each policy as a standalone workflow."""
    price = pod_usd_per_hour
    require(type(price) in (int, float) and 0 < price < inf, "Invalid two-GPU hourly rate")
    rows, overhead = list(rows), list(overhead)
    panel, setup = _panel(rows, overhead)
    by_model = {}
    for model in MODELS:
        methods = _methods(panel, setup, [model], REPS, price)
        for i in REPS:
            for name, result in _methods(panel, setup, [model], [i], price).items():
                methods[name].setdefault("by_rep", []).append(dict(rep=i, **result))
        by_model[model] = dict(methods=methods, **_verdict(methods[PRIMARY]["vs"].values()))
    pooled = _methods(panel, setup, MODELS, REPS, price)
    gates = [by_model[m]["methods"][PRIMARY]["vs"][ref] for m, ref in product(MODELS, REFERENCES)]
    # Count each physical calibration once in the total.
    total = {k: fsum(r[k] for r in rows+overhead) if k == "seconds"
             else sum(r[k] for r in rows+overhead) for k in COSTS}
    total.update(fits=sum(r["fits"] for r in rows)+len(setup)*2*6, searches=len(rows))
    return dict(primary=PRIMARY, references=list(REFERENCES), works=N, models=list(MODELS),
                seeds_per_work_per_model=len(REPS), calibration_books_per_rep=2,
                charged_policies=list(CALIBRATED), calibration_cost=[setup[k] for k in product(MODELS, REPS)],
                margin=MARGIN, one_sided_alpha=.05, t_critical=T, pod_usd_per_hour=price,
                usd_per_device_s=price/7200, by_model=by_model, methods=pooled, total=total,
                scope="Joint primary over both references and models, conditional on calibration. "
                      "Pooled, individual contrasts, other policies and seed breakdowns are descriptive.",
                cost_basis="Each calibrated method pays both calibration books and fitting over 24 jobs "
                           "per model and repetition. Warm costs exclude this setup. USD per job allocates "
                           "active time at half the two-device hourly rate. The study window is an estimate "
                           "from telemetry and excludes any charges outside the sampled period.",
                **_verdict(gates))


def run(pod_usd_per_hour=POD_USD_PER_HOUR):
    from scripts import matched_queue as study

    rows, overhead = study.audit()
    root = study.ROOT
    result = summarize(rows, overhead, pod_usd_per_hour=pod_usd_per_hour)
    telemetry = prior._telemetry(root/"telemetry.csv")
    telemetry["estimated_window_usd"] = telemetry["study_window_seconds"] * pod_usd_per_hour/3600
    result.update(telemetry)
    result.update(verified=study.sha(root/"verified.json"), freeze=study.sha(root/"freeze.json"),
                  failed_attempts=sorted(p.name for p in (root/"attempts").glob("*.json")),
                  calibrations=study.read(root/"selectors.json")["results"])
    result["requires_cost_reconciliation"] = bool(result["failed_attempts"])
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"matched-freeze.json").write_bytes((root/"freeze.json").read_bytes())
    with (OUT/"matched-searches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"matched.json").write_text(payload)
    print({k: result[k] for k in ("primary_pass", "primary_pass_zero", "requires_cost_reconciliation")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pod-usd-per-hour", type=float, default=POD_USD_PER_HOUR,
                        help="Hourly rate in USD for the two-device pod")
    run(parser.parse_args().pod_usd_per_hour)
