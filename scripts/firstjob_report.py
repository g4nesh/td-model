"""Report the measured first-job pilot campaigns. No cross-campaign pooling.

Run python -B -m scripts.firstjob_report --pod-usd-per-hour 4.39 after
training and telemetry finish. The first job is a paid six-fit search
whose selected model is delivered, just like every subsequent job.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import fsum, inf
from pathlib import Path
from statistics import fmean

from scripts.average_report import _telemetry
from scripts.check_direct_costs import require


OUT = Path("reports/firstjob-2026-12-31")
POD_USD_PER_HOUR = 4.39
PLANNED = {"main": 24, "stress": 12}
REFERENCES = ("fixed2", "wide6")
NAMES = ("pilot", *REFERENCES, "default")
RATES = (.0002, .00055, .00075, .0026, .00175, .0031)
FIELDS = ("campaign", "ordinal", "dataset", "seed", "gpu", "name", "seconds",
          "targets", "eval_targets", "test_loss", "validation", "choice",
          "lr", "pct", "window", "weights", "fits", "routing_s")


def _panel(rows):
    panels = {label: {} for label in PLANNED}
    for r in rows:
        require(isinstance(r, dict) and r.keys() == set(FIELDS), "Invalid fields")
        label, i, name = r["campaign"], r["ordinal"], r["name"]
        require(label in panels and type(i) is int and 0 <= i < PLANNED[label]
                and name in NAMES, "Invalid campaign job")
        require(isinstance(r["dataset"], str) and r["dataset"].strip() == r["dataset"] != ""
                and type(r["seed"]) is int and 0 <= r["seed"] < 2**32
                and type(r["gpu"]) is int and r["gpu"] in (0, 1), "Invalid pairing")
        require(all(type(r[k]) is int and r[k] > 0 for k in ("targets", "eval_targets"))
                and all(type(r[k]) in (int, float) and 0 < r[k] < inf
                        for k in ("seconds", "validation", "test_loss"))
                and type(r["routing_s"]) in (int, float) and 0 <= r["routing_s"] <= r["seconds"],
                "Invalid measurement")
        fits = {"pilot": 6 if i == 0 else 1, "wide6": 6, "fixed2": 2, "default": 1}
        require(type(r["fits"]) is int and r["fits"] == fits[name]
                and type(r["choice"]) is int and r["choice"] in range(len(RATES))
                and r["lr"] == RATES[r["choice"]]
                and (name != "fixed2" or r["choice"] in (0, 5))
                and (name != "default" or r["choice"] == 2), "Wrong fit budget or recipe")
        require(type(r["window"]) is int and r["window"] in (1, 2, 3)
                and type(r["pct"]) is int and r["pct"] in range(5*r["window"], 101, 5)
                and isinstance(r["weights"], str) and len(r["weights"]) == 64
                and set(r["weights"]) <= set("0123456789abcdef"), "Invalid checkpoint")
        job = panels[label].setdefault(i, {})
        require(name not in job, "Duplicate decision")
        job[name] = r

    for label, panel in panels.items():
        n = len(panel)
        require((label != "main" or n == PLANNED[label]) and set(panel) == set(range(n)),
                "Require complete main and contiguous stress prefix")
        books = set()
        for i in range(n):
            job = panel[i]
            require(job.keys() == set(NAMES), "Unpaired job")
            a, b = job["pilot"], job["wide6"]
            require(len({(x["dataset"], x["seed"], x["gpu"]) for x in job.values()}) == 1
                    and a["dataset"] not in books, "Unmatched job or repeated work")
            books.add(a["dataset"])
            require(a["choice"] == panel[0]["pilot"]["choice"], "Pilot changed recipe")
            if i == 0:
                require(all(a[k] == b[k] for k in ("choice", "targets", "eval_targets")),
                        "Pilot was not a full six-fit search")
            winners = {}
            for x in job.values():
                state = tuple(x[k] for k in ("pct", "window", "weights", "validation", "test_loss"))
                require(winners.setdefault(x["choice"], state) == state, "Checkpoint drift")
                require(b["validation"] <= x["validation"], "Inconsistent six-fit selection")
    return panels


def _totals(rows, price):
    seconds = fsum(r["seconds"] for r in rows)  # Already includes routing.
    train = sum(r["targets"] for r in rows)
    evaluation = sum(r["eval_targets"] for r in rows)
    return dict(seconds=seconds, routing_s=fsum(r["routing_s"] for r in rows),
                targets=train, eval_targets=evaluation, all_targets=train+evaluation,
                fits=sum(r["fits"] for r in rows), usd=seconds*price/7200)


def _contrast(a, b, price):
    deltas = [x["test_loss"]-y["test_loss"] for x, y in zip(a, b, strict=True)]
    # Counts are 1-based. A later job can reverse a previous crossing.
    first = dict(parity=None, half_cost=None, half_cost_no_loss=None)
    for n in range(1, len(a)+1):
        costs, base = _totals(a[:n], price), _totals(b[:n], price)
        parity = all(costs[k] <= base[k] for k in ("seconds", "targets"))
        half = all(2*costs[k] <= base[k] for k in ("seconds", "targets"))
        no_loss = fsum(deltas[:n]) <= 0
        for key, passed in (("parity", parity), ("half_cost", half),
                            ("half_cost_no_loss", half and no_loss)):
            if passed and first[key] is None:
                first[key] = n
    result = {k+"_saving": 1-costs[k]/base[k] for k in ("seconds", "targets", "all_targets")}
    return dict(**result, test_delta=fmean(deltas), worst_delta=max(deltas),
                better=sum(x < 0 for x in deltas), worse=sum(x > 0 for x in deltas),
                ties=deltas.count(0.), same_weights=sum(x["weights"] == y["weights"] for x,y in zip(a,b)),
                first_cumulative_job=first, pass_seconds=2*costs["seconds"] <= base["seconds"],
                pass_targets=2*costs["targets"] <= base["targets"], pass_loss=no_loss,
                pass_zero=half and no_loss)


def _campaign(label, panel, price):
    n = len(panel)
    result = dict(jobs=n, planned=PLANNED[label], complete=n == PLANNED[label],
                  status="complete" if n == PLANNED[label] else "partial" if n else "not_run")
    if not n:
        return result
    groups = {name: [panel[i][name] for i in range(n)] for name in NAMES}
    methods = {}
    for name, rows in groups.items():
        total = _totals(rows, price)
        methods[name] = dict(total=total, per_job={k: v/n for k, v in total.items()},
                             test_loss=fmean(r["test_loss"] for r in rows),
                             vs={ref: _contrast(rows, groups[ref], price)
                                 for ref in (*REFERENCES, "default") if ref != name})
    pilot = groups["pilot"][0]
    result.update(methods=methods, pilot={k: pilot[k] for k in ("dataset", "choice", "lr")},
                  passes_both_references=all(methods["pilot"]["vs"][r]["pass_zero"] for r in REFERENCES))
    return result


def summarize(rows, *, pod_usd_per_hour=POD_USD_PER_HOUR):
    """Describe realized outcomes only. No independence or population claim."""
    price = pod_usd_per_hour
    require(type(price) in (float, int) and 0 < price < inf, "Invalid price")
    rows = list(rows)
    panels = _panel(rows)
    campaigns = {k: _campaign(k, p, price) for k, p in panels.items()}
    return dict(campaigns=campaigns, primary="pilot", references=list(REFERENCES),
                primary_pass_zero=campaigns["main"]["passes_both_references"],
                total=dict(searches=len(rows), **_totals(rows, price)), pod_usd_per_hour=price,
                scope="Observed campaign totals only. The first job pays six fits and delivers its "
                      "winner. Stress is a separate prefix. Default is a diagnostic. No inference.",
                criterion="Require at most half the seconds and training targets and no increase "
                          "in mean test loss per reference. Counts to parity and half cost use both "
                          "resources. First crossings need not persist. Means give each job equal weight.",
                cost_basis="Active seconds include routing once. USD allocates half the two-GPU hourly "
                           "rate per active worker. Telemetry estimates rental over the sampled window.")


def run(pod_usd_per_hour=POD_USD_PER_HOUR):
    from scripts import firstjob_queue as study

    rows = list(study.audit())
    result = summarize(rows, pod_usd_per_hour=pod_usd_per_hour)
    root = study.ROOT
    result.update(_telemetry(root/"telemetry.csv"))
    result["estimated_window_usd"] = result["study_window_seconds"]*pod_usd_per_hour/3600
    result["failed_attempts"] = sorted(p.name for p in (root/"attempts").glob("*.json"))
    result["requires_cost_reconciliation"] = bool(result["failed_attempts"])
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("freeze", "verified"):
        data = (root/(name+".json")).read_bytes()
        result[name] = hashlib.sha256(data).hexdigest()
        (OUT/(name+".json")).write_bytes(data)
    with (OUT/"firstjob-searches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"firstjob.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False, indent=2)+"\n")
    print({k: result[k] for k in ("primary_pass_zero", "requires_cost_reconciliation")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pod-usd-per-hour", type=float, default=POD_USD_PER_HOUR)
    run(cli.parse_args().pod_usd_per_hour)
