"""Paired analysis for the frozen shortlist pilot. No training or test-set access.

Use export(rows) on the audited queue ledger. To verify an exported report
without the GPU or model weights run python -m scripts.shortlist_analysis.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from scripts.shortlist_policy import BUDGETS
from tdmodel.horizon_metrics import check

OUT = Path("reports/shortlist-2026-12-30")
TIERS = ("rates", "novel", "agent")
SEED, DRAWS, BOOKS = 123031, 20_000, 12
T95 = 1.7958848187040437  # one-sided Student t, df = 11
MARGIN = .005
REFERENCES = ("reuse6", "gp6")
CANDIDATES = ("plan3", "plan2")
FITS = dict(BUDGETS, qwen3=3, qwen_plan3=3, qwen6=6, qwen_plan6=6)
FIELDS = ("key", "tier", "dataset", "seed", "deploy_seed", "train_bytes", "parameters",
          "policy", "choice", "fits", "search_s", "deploy_s", "total_s", "usd", "input_tokens",
          "output_tokens", "test", "validation", "live", "over_search", "over_deploy")
COUNTS = ("seed", "deploy_seed", "train_bytes", "parameters", "choice", "input_tokens", "output_tokens")
FLAGS = ("live", "over_search", "over_deploy")
METRICS = ("test", "validation", "search_s", "deploy_s", "total_s", "usd",
           "input_tokens", "output_tokens")


def _flag(x):
    check(type(x) in (int, bool) and x in (0, 1), "Invalid boolean")
    return bool(x)


def _ledger(rows):
    """Reject incomplete cohorts, unmatched seeds and changing costs within a search."""
    contexts, searches, outcomes, labels, panel = {}, {}, {}, {}, {}
    cells, arms = defaultdict(dict), defaultdict(set)
    output = []
    for source in rows:
        r = {name: source[name] for name in FIELDS[:-2]}
        for name in FLAGS:
            r[name] = _flag(source.get(name, False))
        k, p, t, b = (r[name] for name in ("key", "policy", "tier", "dataset"))
        check(t in TIERS and p in FITS and r["fits"] == FITS[p], "Unexpected tier, method or fit budget")
        check(all(type(r[x]) is int and r[x] >= 0 for x in COUNTS)
              and r["train_bytes"] > 0 and r["parameters"] > 0 and r["choice"] < 12
              and r["seed"] != r["deploy_seed"], "Invalid counts, seed or choice")
        check(all(math.isfinite(r[x]) and r[x] > 0 for x in METRICS[:-2])
              and math.isclose(r["total_s"], r["search_s"]+r["deploy_s"], abs_tol=2e-8),
              "Invalid score or charge")
        ctx = t, b, r["seed"], r["train_bytes"], r["parameters"]
        check(contexts.setdefault(k, ctx) == ctx, "Changed contest metadata")
        search = tuple(r[x] for x in ("choice", "validation", "search_s", "input_tokens",
                                     "output_tokens", "live", "over_search"))
        check(searches.setdefault((k, p), search) == search, "Search varies across deployments")
        choice = k, r["choice"]
        check(labels.setdefault(choice, r["validation"]) == r["validation"], "Changed validation loss")
        deploy = r["deploy_seed"]
        check(outcomes.setdefault((*choice, deploy), r["test"]) == r["test"], "Changed deployment loss")
        check(deploy not in cells[k, p], "Duplicate deployment")
        cells[k, p][deploy] = r
        check(panel.setdefault((t, b, r["seed"]), k) == k, "Duplicate contest")
        arms[t].add(p)
        output.append(r)

    books = {b for _, b, _ in panel}
    check(len(books) == BOOKS, "Expected 12 independent works")
    for t in TIERS:
        check(set(CANDIDATES + REFERENCES) <= arms[t], "Missing primary comparisons")
        for b in books:
            check(sum((tier, book) == (t, b) for tier, book, _ in panel) == 2, "Missing search seeds")
    for k, (t, b, *_) in contexts.items():
        fresh = set(cells[k, "plan3"])
        check(len(fresh) == 3 and not any((t, b, d) in panel for d in fresh), "Expected three fresh seeds")
        check(all(set(cells[k, name]) == fresh for name in arms[t]), "Unmatched policy or deployment seeds")
    output.sort(key=lambda r: (r["key"], r["policy"], r["deploy_seed"]))
    return output, arms


def _interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def _summarize(tier, policy, rows, books):
    sections = defaultdict(list)
    for r in rows:
        sections[r["dataset"]].append(r)
    values = {field: np.array([fmean(r[field] for r in sections[b]) for b in books])
              for field in METRICS}
    searches = {r["key"]: r for r in rows}
    summary = dict(tier=tier, policy=policy, fits=rows[0]["fits"], books=len(books),
                   searches=len(searches), deployments=len(rows),
                   live_searches=sum(r["live"] for r in searches.values()),
                   over_search=sum(r["over_search"] for r in searches.values()),
                   over_deploy=sum(r["over_deploy"] for r in rows),
                   **{k: fmean(v) for k, v in values.items()})
    summary["tokens"] = summary["input_tokens"] + summary["output_tokens"]
    return summary, values, searches


def _pair(a, b, books, samples):
    x, xv, xs = a
    y, yv, ys = b
    check(xs.keys() == ys.keys(), "Different search contests")
    delta = xv["test"] - yv["test"]
    observed = fmean(delta)
    t_upper = observed + T95 * stdev(delta) / math.sqrt(BOOKS)
    boot = delta[samples].mean(axis=1)
    live = all(row["searches"] == row["live_searches"] for row in (x, y))
    within = not any(row["over_search"] or row["over_deploy"] for row in (x, y))
    result = dict(tier=x["tier"], candidate=x["policy"], reference=y["policy"],
                  books=BOOKS, searches=len(xs), same_choice=sum(xs[k]["choice"] == ys[k]["choice"] for k in xs),
                  all_live=live, within_caps=within, test_delta=observed, test_upper95_t=t_upper,
                  test_upper95_boot=float(np.quantile(boot, .95)), test_ci95=_interval(boot),
                  wins=int((delta < 0).sum()), ties=int((delta == 0).sum()), losses=int((delta > 0).sum()),
                  by_book=dict(zip(books, delta.tolist(), strict=True)), noninferior=t_upper < MARGIN,
                  usd_delta=x["usd"]-y["usd"], token_delta=x["tokens"]-y["tokens"])
    for label in ("search", "total"):
        field = label + "_s"
        first, ref = xv[field], yv[field]
        result[label+"_saving"] = 1 - math.fsum(first) / math.fsum(ref)
        draws = 1 - first[samples].sum(axis=1) / ref[samples].sum(axis=1)
        result[label+"_saving_ci95"] = _interval(draws)
    # A replay or overrun can supply a descriptive comparison only.
    eligible = live and within and result["noninferior"]
    result.update(pilot_pass=eligible and result["total_saving"] >= .30,
                  half_search=eligible and result["search_saving"] >= .50,
                  half_total=eligible and result["total_saving"] >= .50)
    return result


def _contrasts(names):
    for name in sorted(names):
        if name == "plan3":
            refs = names - {name}
        elif name == "plan2":
            refs = (*REFERENCES, "plan3", "qwen6")
        elif name == "live3":
            refs = ("blind3", "early3", "shuffled3", "plan3", "gp3", "qwen3")
        elif name == "live48":
            refs = ("early48", "blind48", "plan3", *REFERENCES)
        elif name in ("qwen_plan3", "qwen_plan6"):
            refs = ("qwen"+name[-1], "plan3" if name.endswith("3") else "reuse6")
        else:
            continue
        for ref in sorted(names.intersection(refs)):
            yield name, ref


def analyze(rows):
    """Return method summaries and paired comparisons by tier, including pooled main."""
    ledger, arms = _ledger(rows)
    books = sorted({r["dataset"] for r in ledger})
    samples = np.random.default_rng(SEED).integers(BOOKS, size=(DRAWS, BOOKS))
    info = dict(primary="plan3", references=list(REFERENCES), stretch="plan2", unit="work",
                seed=SEED, draws=DRAWS, margin=MARGIN, df=BOOKS-1, t95=T95, tiers={}, decisions={},
                scope="Main pools rates and novel equally within work, using common policies only. "
                      "One fresh deployment per search in expectation. All three test seeds enter the mean. "
                      "Tokens and charges describe one policy run, not physical benchmark expenditure.",
                direction="Test delta equals candidate minus reference. Lower is better. "
                          "Savings equal one minus the ratio of summed times. Positive is cheaper.",
                inference="One-sided paired t upper bound below the margin is the loss criterion. "
                          "Paired work-level percentile bootstrap intervals are descriptive. "
                          "Pilot, half-search and half-total checks additionally require both methods live, "
                          "no cap overruns, and point savings of 30% total, 50% search or 50% total. "
                          "Require both references. Only plan3 on main is primary.")
    methods = []
    for tier in ("main", *TIERS):
        included = ("rates", "novel") if tier == "main" else (tier,)
        names = set.intersection(*(arms[t] for t in included))
        stats = {}
        for name in sorted(names):
            subset = [r for r in ledger if r["tier"] in included and r["policy"] == name]
            stats[name] = _summarize(tier, name, subset, books)
            methods.append(stats[name][0])
        contrasts = {}
        for name, ref in _contrasts(names):
            contrasts.setdefault(name, {})[ref] = _pair(stats[name], stats[ref], books, samples)
        info["tiers"][tier] = contrasts
        info["decisions"][tier] = {
            name: {gate: all(contrasts[name][ref][gate] for ref in REFERENCES)
                   for gate in ("noninferior", "within_caps", "all_live", "pilot_pass", "half_search", "half_total")}
            for name in CANDIDATES}
    return methods, info


def _csv(rows, raw=False):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.8f}" if type(v) is float and not raw else v for k, v in row.items()})
    return stream.getvalue()


def _pairs(info):
    for tier in info["tiers"].values():
        for comparisons in tier.values():
            for result in comparisons.values():
                row = {}
                for k, v in result.items():
                    if isinstance(v, list):
                        row[k+"_low"], row[k+"_high"] = v
                    elif k != "by_book":
                        row[k] = v
                yield row


def read_rows(path):
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames or ()) == FIELDS, "Unexpected CSV columns")
        for r in reader:
            check(None not in r and None not in r.values(), "Malformed row")
            for name in COUNTS:
                r[name] = int(r[name])
            for name in FLAGS:
                check(r[name] in ("True", "False"), "Malformed flag")
                r[name] = r[name] == "True"
            for name in (*METRICS[:-2], "fits"):
                r[name] = float(r[name])
            yield r


def export(rows, directory=OUT, *, write=True):
    """Create absent report files and refuse to overwrite conflicting measurements."""
    directory = Path(directory)
    ledger, _ = _ledger(rows)
    for r in ledger:
        for name in (*METRICS[:-2], "fits"):
            r[name] = float(r[name])
    methods, info = analyze(ledger)
    data = _csv(ledger, raw=True)
    info["decisions_sha256"] = hashlib.sha256(data.encode()).hexdigest()
    files = {"decisions.csv": data, "methods.csv": _csv(methods), "pairs.csv": _csv(list(_pairs(info))),
             "contrasts.json": json.dumps(info, indent=2, sort_keys=True, allow_nan=False)+"\n"}
    if write:
        directory.mkdir(exist_ok=True, parents=True)
    for name, text in files.items():
        path = directory/name
        if write and not path.exists():
            with path.open("x") as f:
                f.write(text)
        check(path.read_bytes() == text.encode(), f"Analysis drift in {path}")
    return methods, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=OUT)
    directory = parser.parse_args().directory
    methods, info = export(read_rows(directory/"decisions.csv"), directory, write=False)
    print("Verified", len(methods), "method summaries", info["decisions"]["main"])
