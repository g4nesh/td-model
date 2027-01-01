"""Paired test loss and standalone replay cost for the frozen recipe study.

Run after sealing choices and finishing every planned fresh fit:
python -m scripts.recipe_results runs/recipe-2027-01-01 reports/recipe-2027-01-01
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import recipe_plan as design, recipe_refit as seal
from scripts.recipe_train import recipe
from tdmodel.horizon_metrics import check, loads, number, sha


ARMS = {k: sorted(v) for k, v in seal.ARMS.items()}
COST = ("full_fits", "targets", "probes_s", "finished_s", "refit_s", "test_s",
        "input_tokens", "output_tokens", "tokens", "elapsed_s", "gpu_s", "prediction_s",
        "seconds", "usd")
USD_PER_SECOND = 4.39 / 7200
DRAWS, SEED = 20000, 20270101


def settings(row):
    return {k: row[k] for k in seal.SETTINGS}


def receipts(root, kind, load):
    """Check each plan against the completed receipts, including shared refits."""
    fresh = kind == "refit"
    entries = {}
    for row in load(root/f"{kind}.json"):
        rid = recipe(row)["run_id"]
        check(rid not in entries and row["test"] is fresh, f"Duplicate id or wrong fold: {rid}")
        obj = load(root/kind/f"{rid}.json")
        check(obj["status"] == "completed" and obj["row"] == row, f"Stale receipt: {rid}")
        check(obj["targets"] == row["steps"] * row["batch"] * 64
              and obj["parameters"] == row["parameters"], f"Budget mismatch: {rid}")
        check(all(number(obj[k]) for k in ("train_seconds", "prefix_seconds", "test_seconds"))
              and 0 < obj["prefix_seconds"] < obj["train_seconds"], f"Invalid timing: {rid}")
        if fresh:
            check(number(obj["test"]) and obj["test"] > 0 and obj["test_seconds"] > 0
                  and obj["test_targets"] == design.FOLD - 64, f"Missing test evaluation: {rid}")
        else:
            check(obj["test"] is None and obj["test_seconds"] == obj["test_targets"] == 0,
                  f"Search touched the test split: {rid}")
            check(len(obj["validation"]) == 9 and all(number(x) and x > 0 for x in obj["validation"])
                  and obj["grid"][4] * 5 == row["steps"], f"Bad validation trace: {rid}")
        entries[rid] = obj
    return entries


def audit(root, kind, entries):
    """Physical work in completed receipts, never multiplied by policy count."""
    folder = root/kind/".audit"
    completed = {f"{k}.{v.get('start_ns')}" for k, v in entries.items()}
    failed = {p.name.removesuffix(".failed.json") for p in folder.glob("*.failed.json")}
    started = {p.name.removesuffix(".started.json") for p in folder.glob("*.started.json")}
    return dict(completed=len(entries), targets=sum(r["targets"] for r in entries.values()),
                seconds=sum(r["train_seconds"]+r["test_seconds"] for r in entries.values()),
                markers_present=bool(started), failed=sorted(failed),
                incomplete=sorted(started - completed - failed))


def measure(experiment, arm, pick, task, bank, fit):
    """A finished proposal already includes its prefix. LLM elapsed includes GPU."""
    name = f"{task}/{experiment}/{arm}"
    probes, finished = pick["probes"], pick["finished"]
    expected = set() if arm in ("default", "grid") else {f"{task}-{x}" for x in design.PROBES}
    check(isinstance(probes, list) and len(probes) == len(expected) and set(probes) == expected,
          f"Wrong or duplicated prefixes: {name}")
    n = 3 if experiment == "menu" else 0
    check(isinstance(finished, list) and len(finished) == len(set(finished)) == n
          and all(k in bank and k.startswith(task+"-M") for k in finished),
          f"Wrong or duplicated finished proposals: {name}")
    if arm == "grid":
        check(set(finished) == {f"{task}-{x}" for x in design.GRID}, f"Grid drift: {name}")
    if "settings" in pick:
        check(pick["settings"] == settings(fit["row"]), f"Refit settings changed: {name}")
    if finished:
        winner = min(finished, key=lambda k: bank[k]["validation"][-1])
        check(settings(bank[winner]["row"]) == settings(fit["row"]),
              f"Refit is not the validation winner: {name}")
        if "receipt_sha256" in pick:
            check(pick["receipt_sha256"] == {bank[k]["row"]["option"]: bank[k]["_sha256"]
                                             for k in finished}, f"Changed receipt: {name}")
    check(type(pick["fallback"]) is bool
          and all(type(pick[k]) is int and pick[k] >= 0 for k in ("input_tokens", "output_tokens"))
          and all(number(pick[k]) and pick[k] >= 0 for k in ("elapsed_s", "gpu_s", "prediction_s")),
          f"Invalid inference receipt: {name}")
    charges = {k: pick[k] for k in ("input_tokens", "output_tokens", "elapsed_s", "gpu_s", "prediction_s")}
    charges.update(probes_s=sum(bank[k]["prefix_seconds"] for k in probes),
                   finished_s=sum(bank[k]["train_seconds"] for k in finished),
                   refit_s=fit["train_seconds"], test_s=fit["test_seconds"])
    seconds = sum(charges[k] for k in ("probes_s", "finished_s", "refit_s", "test_s",
                                       "elapsed_s", "prediction_s"))
    targets = (fit["targets"] + sum(bank[k]["targets"] for k in finished)
               + sum(bank[k]["targets"] // 5 for k in probes))
    return dict(**charges, targets=targets, full_fits=targets / fit["targets"],
                tokens=charges["input_tokens"]+charges["output_tokens"],
                seconds=seconds, usd=seconds * USD_PER_SECOND)


def outcome(delta):
    return "win" if delta < 0 else "loss" if delta > 0 else "tie"


def paired(picks, bank, refits):
    expected, tasks = {}, {}
    for book in design.BOOKS:
        for i, size in enumerate(design.TRAIN):
            rows = design.plan(book, i)
            expected.update({r["id"]: r for r in rows})
            tasks[rows[0]["task"]] = (book, size, rows[0])
    check(set(picks) == set(tasks), "Missing or unexpected search task")
    check(set(bank) == set(expected) and all(bank[k]["row"] == v for k, v in expected.items()),
          "Bank differs from the locked design")
    seen = set()
    rows = []
    folds = {}
    for task, (book, size, ref) in tasks.items():
        check(set(picks[task]) == set(ARMS), f"Incomplete experiments: {task}")
        data = bank[ref["id"]]["data_sha256"]
        check(set(data) == {"train", "validation"} and
              all(bank[k]["data_sha256"] == data for k in expected if expected[k]["task"] == task),
              f"Different search folds: {task}")
        seed = None
        for experiment, arms in ARMS.items():
            group = picks[task][experiment]
            check(set(group) == set(arms), f"Incomplete arms: {task}/{experiment}")
            baseline = group["qwen"]["fit"]
            check(baseline in refits, f"Missing Qwen refit: {task}/{experiment}")
            reference = refits[baseline]["test"]
            for arm in arms:
                p = group[arm]
                rid = p["fit"]
                check(rid in refits, f"Missing refit: {rid}")
                fit = refits[rid]
                r = fit["row"]
                check(all(r[key] == ref[key] for key in ("task", "architecture", "width", "layers",
                          "batch", "steps", "train_bytes", "corpus", "parameters")),
                      f"Cross-task refit: {rid}")
                if seed is None:
                    seed = r["seed"]
                check(seed == r["seed"] != ref["seed"], f"Expected shared fresh seed: {task}")
                splits = fit["data_sha256"]
                check(splits == dict(data, test=splits["test"]) and len(set(splits.values())) == 3
                      and folds.setdefault(book, (splits["validation"], splits["test"]))
                      == (splits["validation"], splits["test"]), f"Fresh fold drift: {rid}")
                seen.add(rid)
                costs = measure(experiment, arm, p, task, bank, fit)
                if arm in seal.CONTROLS:
                    check(costs["tokens"] == 0 and not p["fallback"], f"LLM charge for control: {arm}")
                else:
                    check(costs["input_tokens"] == group["qwen"]["input_tokens"] > 0
                          and (0 < costs["output_tokens"] <= 96 if experiment == "gen"
                               else costs["output_tokens"] == 12), f"Unmatched token budget: {arm}")
                delta = fit["test"] - reference
                rows.append(dict(task=task, book=book, architecture=r["architecture"], parameters=r["parameters"],
                                 train_bytes=size, reuse="high_reuse" if size == min(design.TRAIN) else "low_reuse",
                                 seed=seed, experiment=experiment, arm=arm, fit=rid, qwen_fit=baseline,
                                 changed=int(rid != baseline), fallback=int(p["fallback"]),
                                 optimizer=r["optimizer"], lr=r["lr"], schedule=r["schedule"], wd=r["wd"],
                                 probes=" ".join(p["probes"]), finished=" ".join(p["finished"]),
                                 test_loss=fit["test"], qwen_test_loss=reference, delta_vs_qwen=delta,
                                 outcome=outcome(delta), **costs))
    check(seen == set(refits), "Unassigned refits")
    return rows


def by_book(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["book"]].append(r)
    result = []
    for book, values in groups.items():
        first = values[0]
        delta = mean(r["delta_vs_qwen"] for r in values)
        result.append(dict(book=book, architecture=first["architecture"], experiment=first["experiment"],
                           arm=first["arm"], n_tasks=len(values), changed=sum(r["changed"] for r in values),
                           fallbacks=sum(r["fallback"] for r in values),
                           mean_test_loss=mean(r["test_loss"] for r in values),
                           qwen_mean_test_loss=mean(r["qwen_test_loss"] for r in values),
                           delta_vs_qwen=delta, outcome=outcome(delta)))
    return result


def summary(rows, books):
    """Resample paired book means. A book with two contexts remains one unit."""
    n = len(books)
    deltas = np.asarray([r["delta_vs_qwen"] for r in books], dtype=float)
    indices = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    ci = np.quantile(deltas[indices].mean(axis=1), [.025, .975]).tolist()
    return dict(n_books=n, n_tasks=len(rows), changed=sum(r["changed"] for r in books),
                fallbacks=sum(r["fallbacks"] for r in books),
                mean_test_loss=mean(r["mean_test_loss"] for r in books),
                delta_vs_qwen=mean(r["delta_vs_qwen"] for r in books), ci95=ci,
                wins=int((deltas < 0).sum()), ties=int((deltas == 0).sum()), losses=int((deltas > 0).sum()),
                mean_cost={k: mean(r[k] for r in rows) for k in COST},
                totals={k: sum(r[k] for r in rows) for k in COST})


def report(root):
    digest = hashlib.sha256()

    def load(path):
        raw = path.read_bytes()
        h = hashlib.sha256(raw)
        digest.update(path.relative_to(root).as_posix().encode()+b"\0"+h.digest())
        value = loads(raw)
        if path.parent != root:
            value["_sha256"] = h.hexdigest()
        return value

    bank, refits = (receipts(root, kind, load) for kind in ("bank", "refit"))
    rows = paired(load(root/"picks.json"), bank, refits)
    panels, books = {}, []
    for name in ("pooled", "gelu", "swiglu", "high_reuse", "low_reuse"):
        panel = panels[name] = {}
        for experiment, arms in ARMS.items():
            panel[experiment] = {}
            for arm in arms:
                subset = [r for r in rows if r["experiment"] == experiment and r["arm"] == arm
                          and name in ("pooled", r["architecture"], r["reuse"])]
                grouped = by_book(subset)
                panel[experiment][arm] = summary(subset, grouped)
                if name == "pooled":
                    books.extend(grouped)
    result = dict(
        primary="trace", reference="qwen", unit="nats per byte", input_sha256=digest.hexdigest(),
        script_sha256=sha(__file__), usd_per_second=USD_PER_SECOND,
        bootstrap=dict(draws=DRAWS, seed=SEED, unit="book", method="paired percentile"),
        interpretation="Negative deltas favor the arm. Count changes and fallbacks by task. "
                       "Average contexts before counting book wins or resampling.",
        cost_basis="Standalone replay, including one fresh fit and test per task. "
                   "Elapsed LLM time includes GPU time. Prediction is charged separately. "
                   "USD assumes one device at half the $4.39 per hour two-GPU rate. "
                   "Physical audit totals cover completed training receipts only, not rental bills.",
        audit=dict(bank=audit(root, "bank", bank), refit=audit(root, "refit", refits)),
        panels=panels)
    return result, rows, books


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def write(root, out):
    result, rows, books = report(root)
    files = {out/"paired.csv": table(rows), out/"books.csv": table(books),
             out/"summary.json": (json.dumps(result, allow_nan=False, indent=2, sort_keys=True)+"\n").encode()}
    out.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        check(not path.exists() or path.read_bytes() == data, f"Refusing to replace {path}")
    for path, data in files.items():
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write(args.root, args.out)


if __name__ == "__main__":
    main()
