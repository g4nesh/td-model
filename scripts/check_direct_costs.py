"""Audit the direct-deployment CSV summaries without the trainer or archives.

Run python3 scripts/check_direct_costs.py [report-directory]. Bounds are
one-sided paired t approximations over 24 works, conditional on the realized
calibrations. The book fractions describe observed paired means. This checks
the arithmetic and pairing, treating the exported measurements as given.
"""
import argparse
import csv
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev

OUT = Path("reports/overnight-2026-12-30")
T = 1.713871527747048  # 95th percentile, 23 degrees of freedom
N, MARGIN = 24, .005
DESIGNS = {
    "retained": ("probe3pat", ("patience6", "wide6"), {"tuned1", "default1", "race6"}),
    "cold": ("paired", ("wide6",), {"single", "extremes", "race6", "probe3pat"}),
}
FIELDS = ("seconds", "targets", "test_loss")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def upper(values):
    return fmean(values) + T * stdev(values) / sqrt(N)


def ratio_upper(a, b):
    """Invert the paired t test for E[a] / E[b] (one-sided Fieller limit).

    When the reference's lower bound is positive, the upper bound for
    E[a-r*b] decreases strictly with r. Otherwise report no finite limit.
    """
    lower = fmean(b) - T * stdev(b) / sqrt(N)
    if lower <= 0:
        return None
    lo, hi = 0., upper(a) / lower
    for _ in range(65):
        r = (lo + hi) / 2
        if upper([x-r*y for x, y in zip(a, b)]) > 0:
            lo = r
        else:
            hi = r
    return hi


def panel(rows, names, setup):
    books, seed_ids = {}, {}
    for row in rows:
        book, name, seed = row["dataset"], row["name"], int(row["seed"])
        rep = int(row["rep"]) if setup else seed
        require(book and book == book.strip() and name in names and
                (not setup or rep in setup), "Unexpected book, policy or repetition")
        require(seed_ids.setdefault(seed, (book, rep)) == (book, rep), "Reused seed")
        cells = books.setdefault(book, {}).setdefault(rep, {})
        require(name not in cells, "Duplicate policy")
        fee = setup[rep] if setup and name in ("paired", "single") else {}
        cells[name] = tuple(float(row[k]) + fee.get(k, 0)/N for k in FIELDS)
        require(all(0 < float(row[k]) < float("inf") for k in FIELDS)
                and int(row["targets"]) > 0, "Invalid measurements")
    require(len(books) == N and len(seed_ids) == 3*N and all(
        len(reps) == 3 and all(cells.keys() == names for cells in reps.values())
        for reps in books.values()), "Expected 24 complete books with three paired seeds")
    return {name: [tuple(fmean(col) for col in zip(*(s[name] for s in reps.values())))
                   for reps in books.values()] for name in names}


def compare(a, b):
    x, y = list(zip(*a)), list(zip(*b))
    delta = [v-u for v, u in zip(x[2], y[2])]
    result = dict(test_delta=fmean(delta), test_upper=upper(delta))
    result["pass_loss"] = result["test_upper"] < MARGIN
    result["zero_margin"] = result["test_upper"] <= 0
    for key, xs, ys in zip(FIELDS[:2], x, y):
        result[key+"_half_upper"] = upper([s-.5*t for s,t in zip(xs, ys)])
        result[key+"_saving"] = 1-fmean(xs)/fmean(ys)
        result["pass_"+key] = result[key+"_half_upper"] <= 0
    result["pass_all"] = all(result["pass_"+k] for k in ("loss", "seconds", "targets"))
    return result


def audit(folder, study):
    name, refs, others = DESIGNS[study]
    report = json.loads((folder/f"{study}.json").read_text())
    setup = {}
    if study == "cold":
        costs = report["calibration_cost"]
        setup = {r["rep"]: {k:r[k] for k in FIELDS[:2]} for r in costs}
        require(costs == report["overhead"] and len(costs) == 3 and set(setup) == {0,1,2}
                and all(0 < x < float("inf") for cost in setup.values() for x in cost.values()),
                "Invalid calibration costs")
    names = {name, *refs, *others}
    require(report["primary"] == name and report["works"] == N and report["seeds_per_work"] == 3
            and report["margin"] == MARGIN and report["one_sided_alpha"] == .05
            and report["methods"].keys() == names and
            (report["references"] if not setup else [report["reference"]]) == list(refs),
            "Changed study design")
    with (folder/f"{study}-searches.csv").open(newline="") as f:
        data = panel(csv.DictReader(f), names, setup)
    for method, group in data.items():
        for field, col in zip(FIELDS, zip(*group)):
            require(isclose(fmean(col), report["methods"][method][field], rel_tol=1e-10),
                    f"Mean mismatch {method} {field}")
    a, checks, joint = data[name], {}, set(range(N))
    for ref in refs:
        b = data[ref]
        checked = compare(a, b)
        reported = report["methods"][name]["vs"][ref]
        for k,v in checked.items():
            require((v is reported[k]) if isinstance(v, bool) else
                    isclose(v, reported[k], rel_tol=1e-10, abs_tol=1e-8), f"Mismatch {ref} {k}")
        for i, field in enumerate(FIELDS[:2]):
            checked[field+"_ratio_upper"] = ratio_upper([r[i] for r in a], [r[i] for r in b])
        wins = {i for i,(x,y) in enumerate(zip(a,b))
                if 2*x[0] <= y[0] and 2*x[1] <= y[1] and x[2] <= y[2]}
        joint &= wins
        count = len(wins)
        checks[ref] = dict(**checked, half_cost_no_loss_books=count, half_cost_no_loss_fraction=count/N)
    passed = all(v["pass_all"] for v in checks.values())
    require(passed is report["primary_pass"], "Changed primary decision")
    return dict(primary=name, primary_pass=passed, works=N, vs=checks,
                half_cost_no_loss_books_all_refs=len(joint), half_cost_no_loss_fraction_all_refs=len(joint)/N)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    folder = parser.parse_args().folder
    result = {k:audit(folder,k) for k in DESIGNS}
    result["one_sided_confidence"] = .95
    result["ratio"] = "Candidate over reference. A null upper bound means unbounded."
    path = folder/"direct-check.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(path)


if __name__ == "__main__":
    main()
