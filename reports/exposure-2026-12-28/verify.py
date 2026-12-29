"""Recompute the December 28 results from the public-facing decision table.

Run with PYTHONPATH=. from the repository root. Does not read weights or
the test corpus. The rank blend is a retrospective diagnostic only.
"""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean, median

from provenance import report_exposure as original
from scripts import exposure_bank, retrieval_policies

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEVELS = (60000, 180000, 540000)
TABLE = ("grid", "all", "qwen", "reversal_split", "split_low_reuse", "rp_local")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads((HERE / name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def reproduce():
    receipt = read("receipt.json")
    for name, expected in receipt["derived"].items():
        check(digest(HERE / name) == expected, name)
    for name, expected in receipt["files"].items():
        if name != "summary.json" and not name.startswith("catalog/"):
            check(digest(HERE / name) == expected, name)
    budget, freeze, choices = map(read, ("deployment-budget.json", "freeze.json", "choices.json"))
    result = receipt["summary"]
    check(budget == result["budget"] and digest(HERE / "choices.json") == budget["choices"]
          and result["freeze"] == choices["freeze"] == digest(HERE / "freeze.json"),
          "Frozen receipts")
    check(len(choices["queries"]) == result["physical"]["unique"]["count"] == 3132
          and len(choices["traces"]) == 1152 and freeze["policies"] == result["policies"],
          "Trial coverage")
    with (HERE / "decisions.csv").open() as f:
        rows = []
        deployments = {}
        for raw in csv.DictReader(f):
            r = {k: v if k in ("dataset", "book", "policy") else
                 int(v) if v.isdigit() else float(v) for k, v in raw.items()}
            d, p, j = r["dataset"], r["policy"], r["index"]
            stored = (r["strict_pass"], r["unused_search_s"], r["deploy_over_s"])
            original.check_row(r)
            check(choices["selected"][d][p] == j and freeze["rates"][j] == r["lr"]
                  and stored == (r["strict_pass"], r["unused_search_s"], r["deploy_over_s"]), d)
            check(all(r[k] == v for k, v in exposure_bank.metadata(d).items())
                  and r["search_seed"] == exposure_bank.row(d, j)["seed"]
                  and r["deploy_seed"] == exposure_bank.row(d, j, True)["seed"], d)
            rid = f"{d}-{j:02d}"
            outcome = tuple(r[k] for k in ("test", "deploy_s", "deploy_validation", "validation"))
            check(deployments.setdefault(rid, outcome) == outcome, rid)
            rows.append(r)
    check(len(rows) == 1152 and len(deployments) == budget["deployments"] == 203 and
          {k: x[1] for k, x in deployments.items() if x[1] > 75} == budget["over_reserve"],
          "Deployment coverage")
    result["panels"], result["compliance"], result["interaction"] = original.panels(rows)
    encoded = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    check(sha256(encoded).hexdigest() == receipt["files"]["summary.json"],
          "Recomputed report differs from the original JSON")
    print("Reproduced archived summary.json including all 32 policies and budget failures.")
    return result, rows


def diagnostics(rows):
    panels = read("first-round.json")
    check(set(panels) == {r["dataset"] for r in rows}, "Missing first round")
    ledger = {(r["dataset"], r["policy"]): r for r in rows}
    records, overlap, either = [], 0, 0
    for d, panel in panels.items():
        loss = panel["validation"]
        check(len(set(panel["proposals"])) == len(loss) == 4, d)
        orders = panel["orders"]
        local, split = orders["rp_local"], orders["reversal_split"]
        overlap += set(local[:2]) == set(split[:2])
        either += min(loss[j] for j in local[:2] + split[:2]) == min(loss)
        # Orders index ascending LR positions. Hold out final losses until both
        # rankings have been combined, using the prospective tie-breaker.
        orders["blend50"] = retrieval_policies._blend(local, split, 2)
        for p, order in orders.items():
            check(sorted(order) == [0, 1, 2, 3], (d, p))
            gap = min(loss[j] for j in order[:2]) - min(loss)
            if p != "blend50":
                row = ledger[d, p]
                check(isclose(gap, row["first_regret"]) and (gap == 0) == row["first_kept"], (d, p))
            records.append((ledger[d, "qwen"]["train_bytes"], p, gap))
    print(f"Identical finalist pairs in {overlap}/36, at least one hit in {either}/36.")
    check((overlap, either) == (23, 31), "Retrospective agreement")
    metrics = {}
    for policy in ("qwen", "early", "reversal_split", "split_low_reuse", "rp_local", "blend50"):
        by_size = [[g for level, p, g in records if p == policy and level == n] for n in LEVELS]
        gaps = sum(by_size, [])
        vals = [*[str(v.count(0)) for v in by_size], str(gaps.count(0)), f"{fmean(gaps):.5f}"]
        metrics[policy] = vals
        print(policy, *vals)
    return metrics


def policy_table(result):
    pooled = result["panels"]["pooled"]
    for p in sorted(pooled, key=lambda k: pooled[k]["average"]["test"]):
        a = pooled[p]["average"]
        losses = [result["panels"][str(l)][p]["average"]["test"] for l in LEVELS]
        fields = [f"`{p}`", *[f"{v:.5f}" for v in (*losses, a["test"])],
                  f"{a['input_tokens'] + a['output_tokens']:,.0f}", f"{a['usd']:.5f}",
                  str(result["compliance"]["pooled"][p]["pass_both"])]
        yield "| " + " | ".join(fields) + " |"


def check_paper(result, rows, metrics):
    tex = (ROOT / "paper/main.tex").read_text()
    check(list(policy_table(result)) == [line for line in (HERE / "README.md").read_text().splitlines()
                                        if line.startswith("| `")], "Report table drift")
    for p in TABLE:
        pooled = result["panels"]["pooled"][p]["average"]
        values = [result["panels"][str(l)][p]["average"]["test"] for l in LEVELS]
        cells = [*[f"{v:.4f}" for v in (*values, pooled["test"])],
                 f"{pooled['input_tokens'] + pooled['output_tokens']:,.0f}",
                 f"{pooled['usd']:.4f}", str(result["compliance"]["pooled"][p]["pass_both"])]
        check(" & ".join(cells) + r" \\ % reuse:" + p in tex, p)
    for p, values in metrics.items():
        check(" & ".join(values) + r" \\ % slate:" + p in tex, p)
    for level, a, b in (("60000", "reversal_split", "qwen"), ("pooled", "rp_local", "grid"),
                        ("pooled", "reversal_split", "qwen"), ("pooled", "reversal_split", "grid")):
        estimate = result["panels"][level][a]["paired"][b]
        low, high = estimate["bootstrap95"]
        check(f"{estimate['delta']:+.5f}" in tex and f"[{low:+.5f},{high:+.5f}]" in tex, (a, b))
    heavy = {(r["dataset"], r["policy"]): r["index"] for r in rows if r["train_bytes"] == 60000}
    check(all(heavy[d, "rp_local"] == heavy[d, "split_low_reuse"] for d, _ in heavy), "Guard drift")
    for p in ("qwen", "reversal_split"):
        rate = median(r["lr"] for r in rows if r["train_bytes"] == 60000 and r["policy"] == p)
        check(f"{rate:.5f}" in tex, "Median rate")
    for level, a, b in (("180000", "reversal_split", "qwen"), ("540000", "reversal_split", "qwen"),
                        ("60000", "split_low_reuse", "reversal_split")):
        check(f"{abs(result['panels'][level][a]['paired'][b]['delta']):.5f}" in tex, (level, a, b))
    for a, b, terms in (("reversal_split", "qwen", ["usd"]), ("rp_local", "grid", ["usd"]),
                        ("reversal_split", "qwen", ["input_tokens", "output_tokens"])):
        x, y = [sum(result["panels"]["pooled"][p]["average"][k] for k in terms) for p in (a, b)]
        check(f"{abs(100*(x/y-1)):.1f}\\%" in tex, (a, b, terms))
    check({r["completed"] for r in rows if r["policy"] == "grid"} == {4, 8}
          and result["compliance"]["pooled"]["reversal_split"]["paired"]["qwen"]["both"] == 4
          and result["interaction"]["qwen"]["wins"] == 6
          and len(result["budget"]["over_reserve"]) == 153, "Narrative counts")
    print("Checked all 32 report rows and the exposure and retrospective results in paper/main.tex.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true")
    args = parser.parse_args()
    report, decisions = reproduce()
    details = diagnostics(decisions)
    if args.paper:
        check_paper(report, decisions, details)
