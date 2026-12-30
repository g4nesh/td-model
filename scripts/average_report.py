"""Audit and export the two-seed checkpoint-averaging comparison.

The primary test is an intersection of all three endpoints against both
references. Each work contributes one paired mean over its two fresh seeds.
Marginal one-sided t bounds condition on the realized calibrations. Book
counts and single-repetition contrasts are descriptive.
"""
from __future__ import annotations

import csv
from datetime import datetime
import json
from math import fsum, inf, isclose
from statistics import fmean, median

from scripts.check_direct_costs import MARGIN, N, OUT, T, compare, ratio_upper, require, upper


PRIMARY = "singleAvg"
REFERENCES = ("wide6", "wideAvg")
CALIBRATED = ("single", PRIMARY)
NAMES = (*CALIBRATED, "defaultAvg", *REFERENCES)
REPS = (0, 1)
POD_USD_PER_HOUR = 4.39
USD_PER_SECOND = POD_USD_PER_HOUR/7200
COSTS = ("seconds", "targets", "eval_targets")
FIELDS = ("dataset", "name", "rep", "seed", "gpu", *COSTS, "test_loss",
          "choice", "pct", "window", "lr", "fits", "weights", "validation")


def _validate(row, fields):
    require(isinstance(row, dict) and row.keys() == set(fields), "Invalid ledger fields")
    require(type(row["rep"]) is int and row["rep"] in REPS, "Invalid repetition")
    require(all(type(row[k]) is int and row[k] > 0 for k in ("targets", "eval_targets"))
            and all(type(row[k]) in (int, float) and 0 < row[k] < inf
                    for k in ("seconds", "test_loss", "validation", "lr") if k in row),
            "Invalid measurement")


def _panel(rows, overhead):
    setup = {}
    for charge in overhead:
        _validate(charge, ("rep", *COSTS))
        require(charge["rep"] not in setup, "Duplicate calibration")
        setup[charge["rep"]] = charge
    require(len(setup) == len(REPS), "Missing calibration")
    panel, paired, owners = {}, {}, {}
    for row in rows:
        _validate(row, FIELDS)
        book, rep, name = row["dataset"], row["rep"], row["name"]
        seed, gpu = row["seed"], row["gpu"]
        require(isinstance(book, str) and book and book == book.strip() and name in NAMES
                and type(seed) is int and 0 <= seed < 2**32 and type(gpu) is int and gpu in (0, 1),
                "Invalid work, method, seed or GPU")
        require(owners.setdefault(seed, (book, rep)) == (book, rep)
                and paired.setdefault((book, rep), (seed, gpu)) == (seed, gpu), "Unmatched seed or GPU")
        require(type(row["window"]) is int and row["window"] in (1, 2, 3)
                and (name.endswith("Avg") or row["window"] == 1)
                and type(row["fits"]) is int and row["fits"] == (6 if name in REFERENCES else 1)
                and type(row["choice"]) is int and row["choice"] in range(12)
                and type(row["pct"]) is int and row["pct"] in range(5, 101, 5)
                and row["window"]*5 <= row["pct"]
                and isinstance(row["weights"], str) and row["weights"], "Invalid checkpoint")
        cells = panel.setdefault(book, {})
        require((rep, name) not in cells, "Duplicate search")
        cells[rep, name] = row
    require(len(panel) == N and all(len(cells) == len(REPS)*len(NAMES) for cells in panel.values()),
            "Expected 24 works with two complete paired seeds each")
    for cells in panel.values():
        for i in REPS:
            require(cells[i, "wide6"]["targets"] == cells[i, "wideAvg"]["targets"]
                    and cells[i, "single"]["targets"] == cells[i, "singleAvg"]["targets"]
                    and cells[i, "single"]["lr"] == cells[i, "singleAvg"]["lr"],
                    "Averaging changed the training comparison")
    return {w: panel[w] for w in sorted(panel)}, setup


def _costs(row, fee):
    costs = {k: row[k]+fee.get(k, 0)/N for k in COSTS}
    return dict(**costs, test_loss=row["test_loss"], all_targets=costs["targets"]+costs["eval_targets"])


def _means(items):
    result = {key: fmean(item[key] for item in items) for key in (*COSTS, "all_targets", "test_loss")}
    return dict(**result, usd=result["seconds"]*USD_PER_SECOND)


def _contrast(a, b):
    # Each list contains one record per work, in the same sorted order.
    def core(group):
        return [(r["seconds"], r["targets"], r["test_loss"]) for r in group]

    v = compare(core(a), core(b))
    delta = [x["test_loss"]-y["test_loss"] for x, y in zip(a, b)]
    winners = {i for i, (x, y) in enumerate(zip(a, b)) if delta[i] <= 0
               and 2*x["seconds"] <= y["seconds"] and 2*x["targets"] <= y["targets"]}
    v.update(wins=sum(d < 0 for d in delta), ties=delta.count(0.), losses=sum(d > 0 for d in delta),
             median_delta=median(delta), worst_delta=max(delta), half_cost_no_loss_books=len(winners),
             half_cost_no_loss_fraction=len(winners)/N)
    for key in ("seconds", "targets", "all_targets"):
        costs, refs = [x[key] for x in a], [y[key] for y in b]
        v[key+"_ratio_upper"] = ratio_upper(costs, refs)
        if key == "all_targets":
            v["all_targets_saving"] = 1-fsum(costs)/fsum(refs)
            v["all_targets_half_upper"] = upper([x-.5*y for x, y in zip(costs, refs)])
            v["pass_all_targets"] = v["all_targets_half_upper"] <= 0
    return v, winners


def _methods(panel, setup, reps):
    groups, methods = {}, {}
    for name in NAMES:
        warm, by_book = [], []
        for cells in panel.values():
            raw = [cells[i, name] for i in reps]
            warm.extend(_costs(row, {}) for row in raw)
            by_book.append(_means([_costs(r, setup[r["rep"]] if name in CALIBRATED else {}) for r in raw]))
        groups[name] = by_book
        mean = _means(by_book)
        # Separately sum the physical ledger and charge a full calibration
        # once per campaign for each standalone calibrated deployment.
        for key in (*COSTS, "test_loss"):
            total = fsum(cells[i, name][key] for cells in panel.values() for i in reps)
            if name in CALIBRATED and key in COSTS:
                total += fsum(setup[i][key] for i in reps)
            require(isclose(mean[key]*len(warm), total, rel_tol=1e-12), "Mean accounting mismatch")
        windows = [cells[i, name]["window"] for cells in panel.values() for i in reps]
        methods[name] = dict(**mean, warm=_means(warm), vs={},
                             window_counts={str(w): windows.count(w) for w in (1, 2, 3)})
    for name, method in methods.items():
        joint = set(range(N))
        for ref in REFERENCES:
            if name != ref:
                v, winners = _contrast(groups[name], groups[ref])
                method["vs"][ref] = v
                joint &= winners
        if name not in REFERENCES:
            method.update(half_cost_no_loss_books_all_refs=len(joint), half_cost_no_loss_fraction_all_refs=len(joint)/N)
    # Isolate the effect of averaging and of learning the rate. These are
    # diagnostics only, separate from the two required broad searches.
    methods[PRIMARY]["ablations"] = {ref: _contrast(groups[PRIMARY], groups[ref])[0]
                                      for ref in ("single", "defaultAvg")}
    return methods


def summarize(rows, overhead):
    """Return setup-inclusive means, warm means and paired diagnostic bounds."""
    panel, setup = _panel(rows, overhead)
    methods = _methods(panel, setup, REPS)
    for rep in REPS:
        for name, result in _methods(panel, setup, (rep,)).items():
            methods[name].setdefault("by_rep", []).append(dict(rep=rep, **result))
    contrasts = methods[PRIMARY]["vs"]
    passed = all(contrasts[ref]["pass_all"] for ref in REFERENCES)
    zero = all(contrasts[ref]["zero_margin"] for ref in REFERENCES)
    return dict(primary=PRIMARY, references=list(REFERENCES), works=N, seeds_per_work=len(REPS),
                calibration_books_per_rep=2, charged_policies=list(CALIBRATED),
                calibration_cost=[setup[i] for i in REPS], margin=MARGIN, one_sided_alpha=.05,
                t_critical=T, usd_per_device_s=USD_PER_SECOND, primary_pass=passed, zero_loss_both=zero,
                half_cost_no_loss_books_all_refs=methods[PRIMARY]["half_cost_no_loss_books_all_refs"],
                primary_pass_zero=passed and zero, methods=methods)


def _telemetry(path):
    samples, times = {0: [], 1: []}, []
    with path.open() as f:
        for r in csv.reader(f):
            if not r or r[0] == "timestamp":
                continue
            times.append(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f"))
            gpu, utilization = int(r[1]), float(r[2].split()[0])
            require(gpu in samples and 0 <= utilization <= 100, "Invalid GPU sample")
            samples[gpu].append(utilization)
    require(all(samples.values()) and max(times) > min(times), "Incomplete GPU telemetry")
    duration = (max(times)-min(times)).total_seconds()
    return dict(telemetry={g: dict(n=len(v), mean_utilization=fmean(v)) for g, v in samples.items()},
                study_window_seconds=duration, estimated_window_usd=duration*POD_USD_PER_HOUR/3600)


def run():
    from scripts import average_queue as study

    rows, overhead = study.audit()
    result = summarize(rows, overhead)
    root = study.ROOT
    result.update(_telemetry(root/"telemetry.csv"))
    result.update(verified=study.sha(root/"verified.json"), freeze=study.sha(root/"freeze.json"),
                  failed_attempts=sorted(p.name for p in (root/"attempts").glob("*.json")),
                  calibrations=study.read(root/"selectors.json")["results"])
    # Only one calibration was physically executed per rep, shared by the two policies.
    total = {k: sum(r[k] for r in rows)+sum(r[k] for r in overhead) for k in COSTS}
    total["fits"] = sum(r["fits"] for r in rows)+len(REPS)*2*6
    result["total"] = total
    report = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/"average-freeze.json").write_bytes((root/"freeze.json").read_bytes())
    with (OUT/"average-searches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"average.json").write_text(report)
    print(result["methods"][PRIMARY]["vs"])


if __name__ == "__main__":
    run()
