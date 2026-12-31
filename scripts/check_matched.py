"""Independent arithmetic check and lower bounds for the matched-search experiment.

Run python3 scripts/check_matched.py from a checkout, optionally adding
--receipts runs/matched-2026-12-30 to rebuild the training-cost floors.
The first pass requires only the report files. The second uses no test
losses to compute bounds on possible training-target savings.
"""
import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

OUT = Path("reports/matched-2026-12-30")
LOCK = "467f95b45710aaeb4faf384c6399e027854d1179c794cf2a4ee4579bb881bb29"
MODELS = ("s640", "g768")
LEARNED = ("matched2", "matched1", "raw2", "capped1", "capped2")
REFS = ("fixed2", "wide6")
FROZEN = (*LEARNED, "prior1", "prior2", "early1", *REFS)
COSTS = ("seconds", "targets", "eval_targets")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    check(isclose(x, y, abs_tol=1e-12, rel_tol=1e-12), f"Mismatch {x} vs {y}")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(folder):
    summary = read(folder/"matched.json")
    manifest = folder/"matched-freeze.json"
    check(digest(manifest) == LOCK == summary["freeze"], "Invalid prospectively frozen manifest")
    lock = read(manifest)
    check(not summary["failed_attempts"] and not summary["requires_cost_reconciliation"],
          "Reconcile failed runs before testing the headline")
    check(len(summary["calibration_cost"]) == 4 and set(summary["charged_policies"]) == set(LEARNED),
          "Incorrect fee assignment")
    fees = {(f["model"], f["rep"]): f for f in summary["calibration_cost"]}
    check(set(fees) == set(product(MODELS, range(2))), "Incomplete calibrations")
    table, rows = {}, []
    with (folder/"matched-searches.csv").open() as f:
        for r in csv.DictReader(f):
            for key in ("choice", "seed", "gpu", "rep", "targets", "eval_targets", "pct", "window", "fits"):
                r[key] = int(r[key])
            for key in ("test_loss", "seconds", "lr", "validation"):
                r[key] = float(r[key])
            rows.append(r)
            idx = (r["dataset"], r["model"], r["rep"], r["name"])
            check(idx not in table, "Duplicate paired observation")
            table[idx] = r
    check(len(rows) == 960, "Partial panel")
    for c in lock["confirmation"]:
        for name in FROZEN:
            r = table[c["dataset"], c["model"], c["rep"], name]
            check((r["seed"], r["gpu"]) == (c["seed"], c["gpu"]), "Pairing drift")
            check(lock["rates"][r["choice"]] == r["lr"] and r["fits"] == int(name[-1]),
                  "Wrong recipe identifier")
    valid = folder/"verified.json"
    payload = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    check(digest(valid) == summary["verified"] and sha256(payload).hexdigest() == read(valid)["ledger"],
          "Exported decisions differ from the GPU ledger")
    for k in COSTS:
        close(sum(r[k] for r in rows) + sum(f[k] for f in fees.values()), summary["total"][k])
    return summary, table, fees, lock


def high(x):
    check(len(x) == 24, "Need 24 works after pairing")
    return mean(x) + 1.713871527747048 * stdev(x) / sqrt(24)


def contrasts(summary, table, fees):
    """Use the CSV, four calibration totals and fixed design, without the trainer."""
    books = sorted({b for b, *_ in table})
    decisions = []
    for model in MODELS:
        methods = summary["by_model"][model]["methods"]
        costs = {}
        for name in FROZEN:
            for k in (*COSTS, "test_loss"):
                fee = sum(fees[model, i][k] for i in range(2)) if k in COSTS and name in LEARNED else 0.
                values = [mean(table[b, model, i, name][k] for i in range(2))+fee/48 for b in books]
                close(mean(values), methods[name][k])
                costs[name, k] = values
        for name, ref in product(FROZEN, REFS):
            if name == ref:
                continue
            expected = methods[name]["vs"][ref]
            bounds = {}
            for k in ("seconds", "targets", "test_loss"):
                a, b = costs[name, k], costs[ref, k]
                if k == "test_loss":
                    close(mean(a)-mean(b), expected["test_delta"])
                    bounds[k] = high([x-y for x,y in zip(a,b)])
                    close(bounds[k], expected["test_upper"])
                else:
                    close(1-mean(a)/mean(b), expected[k+"_saving"])
                    bounds[k] = high([x-y/2 for x,y in zip(a,b)])
                    close(bounds[k], expected[k+"_half_upper"])
            verdict = max(bounds.values()) <= 0
            check(verdict == expected["pass_zero"], "Incorrect strict decision")
            if name == "matched2":
                decisions.append(verdict)
    check(len(decisions) == 4 and all(decisions) == summary["primary_pass_zero"], "Joint gate mismatch")
    return all(decisions)


def minimum_targets(costs, k):
    """Hindsight lower bounds before calibration for one 24-work campaign."""
    check(k in (1, 2) and len(costs) == 24 and all(len(x) == 6 and min(x) > 0 for x in costs),
          "Expected 24 complete six-recipe panels")
    per_work = sum(sum(sorted(x)[:k]) for x in costs)
    per_recipe = [sum(col) for col in zip(*costs)]
    constant, choice = min((sum(per_recipe[j] for j in pair), pair) for pair in combinations(range(6), k))
    return dict(per_work=per_work, constant=constant, indices=list(choice))


def floors(root, table, fees, lock, summary):
    """Inspect paid training lengths only. No claim about time or quality."""
    check(digest(root/"freeze.json") == LOCK and digest(root/"verified.json") == summary["verified"]
          and digest(root/"sealed.json") == read(root/"verified.json")["sealed"], "Receipt binding drift")
    sealed = read(root/"sealed.json")
    check(digest(root/"selectors.json") == sealed["selectors"], "Selector binding drift")
    sel = read(root/"selectors.json")
    results = {}
    for model in MODELS:
        campaigns = []
        for rep in range(2):
            def here(c):
                return (c["model"], c["rep"]) == (model, rep)

            selector = next(entry for entry in sel["results"] if here(entry))
            dev = []
            for c in filter(here, lock["development"]):
                p = root/"dev"/(c["key"]+".json")
                check(digest(p) == sel["inputs"][f"runs/matched-2026-12-30/dev/{p.name}"], "Calibration drift")
                dev.append(read(p))
            check(len(dev) == 2, "Wrong setup")
            entries = [r for d in dev for r in d["receipts"].values()]
            fee = fees[model, rep]
            close(fee["targets"], sum(r["targets"] for r in entries))
            close(fee["seconds"], sum(d["seconds"] for d in dev)+selector["fit_seconds"])
            close(fee["eval_targets"], sum(r["eval_targets"] for r in entries)+16384*sum(len(d["extra"]) for d in dev))
            panels = []
            for c in filter(here, lock["confirmation"]):
                rel = f"picks/{c['key']}/wide6.json"
                check(digest(root/rel) == sealed["files"][rel], "Six-fit receipts changed")
                receipts = read(root/rel)["receipts"]
                lengths = [receipts[str(i)]["targets"] for i in range(6)]
                for name, idx in [("wide6", range(6)), ("fixed2", [0,5]), ("prior2", [4,5]),
                                  ("matched2", [lock["rates"].index(lr) for lr in selector["ranking"][:2]])]:
                    close(table[c["dataset"], model, rep, name]["targets"], sum(lengths[i] for i in idx))
                panels.append(lengths)
            campaigns.append(dict(rep=rep, setup=fee["targets"], single=minimum_targets(panels, 1),
                                  pair=minimum_targets(panels, 2)))
        result = results[model] = dict(campaigns=campaigns, max_training_saving={})
        for ref in REFS:
            base = sum(r["targets"] for r in table.values() if r["model"] == model and r["name"] == ref)
            result["max_training_saving"][ref] = {
                f"{kind}_{policy}_{billing}": 1-sum(c[kind][policy]+(c["setup"] if billing=="charged" else 0)
                                                   for c in campaigns)/base
                for kind, policy, billing in product(["single","pair"], ["per_work","constant"], ["warm","charged"])}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=OUT)
    parser.add_argument("--receipts", type=Path)
    args = parser.parse_args()
    report, rows, overhead, manifest = load(args.report)
    result = dict(primary_pass_zero=contrasts(report, rows, overhead), checked_rows=len(rows))
    if args.receipts:
        result["training_floors"] = floors(args.receipts, rows, overhead, manifest, report)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
