"""Audit the three width-320 reduced-budget replays and their new deployments.

    python -m scripts.retrieval_limits_report BASE OUTPUT

Reads BASE/pair{0,1,2}/limits/{choices,outcomes}.json. No model, test data,
scale results or checkpoint access is needed for this summary.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts import agent_search as search, exposure_stats as stats
from scripts import retrieval_policies as rules, retrieval_shortcut as shortcut
from scripts.agent_bank import RATES
from scripts.agent_results import save_csv
from scripts.retrieval_frontier import CEILINGS, FULL
from scripts.retrieval_text import CORPORA, TRAIN_BYTES
from tdmodel.horizon_metrics import check, number, read
from tdmodel.trajectory_collect import file_sha, write_json


POLICIES = tuple(p for p in rules.POLICIES if p != "grid") + ("reuse_32",)
REFERENCES = ("qwen", "grid_full")
INTS = ("train_bytes", "seed_index", "search_seed", "deploy_seed", "cap", "index",
        "input_tokens", "output_tokens", "targets")
COUNTS = ("targets", "all_train_targets", "input_tokens", "output_tokens", "llm_tokens")
COSTS = ("search_s", "deploy_s", "total_s", "search_usd", "deploy_usd", "usd")
METRICS = ("test", "validation", "target_fraction", *COUNTS, *COSTS)
PRICE, RESERVE = 4.39 / 7200, 110


def _decision(r, books):
    check(isinstance(r, dict) and all(type(r.get(k)) is int and r[k] >= 0 for k in INTS)
          and all(number(r.get(k)) and r[k] >= 0 for k in ("lr", "test", "validation", "search_s", "deploy_s")),
          "Missing or invalid measurement")
    book, p, cap = r.get("book"), r.get("policy"), r["cap"]
    size, seed, i = r["train_bytes"], r["seed_index"], r["index"]
    check(book in books and size in TRAIN_BYTES and seed in (0, 1)
          and r.get("dataset") == f"{book}-{size//1000}k-s{seed}", "Unexpected context")
    offset = 2*CORPORA.index(book)+seed
    check(r["search_seed"] == 900000+offset and r["deploy_seed"] == 902000+offset, "Mismatched seeds")
    check(i < len(RATES) and r["lr"] == RATES[i], "Rate mismatch")
    check(p in POLICIES and cap in CEILINGS and r.get("width", 320) == 320, "Unexpected policy, cap or width")
    rounds = 5*cap//12  # whole 2.4-fit rounds only
    if p in ("grid_full", "reuse_32"):
        menu = search.NO_AGENT if p == "grid_full" else shortcut.rates(size)
        check(i in menu[:cap], "Rate outside funded menu")
        targets, outputs = min(cap, len(menu))*FULL, 0
    else:
        if p in rules.SLATES:
            check(i in rules.TAPE[:4*rounds], "Rate outside funded slate")
        outputs = rounds * (7*int(rules.uses_proposal(p)) + 4*int(p in ("qwen", "slate_qwen")))
        targets = rounds*12*FULL//5
    check(r["targets"] == targets and 0 < r["search_s"] <= 600 and r["deploy_s"] > 0,
          "Invalid target or time charge")
    check(r["output_tokens"] == outputs and (r["input_tokens"] > 0) == (outputs > 0),
          "Invalid token charge")
    total = r["search_s"] + r["deploy_s"]
    return dict(r, total_s=total, usd=PRICE*total, search_usd=PRICE*r["search_s"],
                deploy_usd=PRICE*r["deploy_s"], llm_tokens=r["input_tokens"]+outputs,
                all_train_targets=targets+FULL, target_fraction=targets/(cap*FULL))


def _load(root, books):
    choices, outcomes = root/"choices.json", root/"outcomes.json"
    plan, data = read(choices), read(outcomes)
    check(isinstance(data, dict) and data.get("choices") == file_sha(choices), "Changed choices")
    check(isinstance(data.get("rows"), list) and type(data.get("deployments")) is int, "Invalid outcomes")
    check(plan.get("source") == file_sha(Path(__file__).with_name("retrieval_limits.py")), "Changed runner")
    for path, field in ((root.parent/"choices.json", "parent"), (root.parent/"freeze.json", "freeze"),
                        (root/"freeze.json", "freeze")):
        if path.is_file():
            check(file_sha(path) == plan[field], "Changed parent inputs")
    cells, fits, selected = {}, {}, {}
    for raw in data["rows"]:
        r = _decision(raw, books)
        key = r["book"], r["train_bytes"], r["seed_index"], r["policy"], r["cap"]
        check(key not in cells, "Duplicate decision")
        cells[key] = r
        selected.setdefault(r["dataset"], {})[f"{r['policy']}@{r['cap']}"] = r["index"]
        fit = r["dataset"], r["index"]
        metrics = r["test"], r["deploy_s"], r["validation"]
        check(fits.setdefault(fit, metrics) == metrics, "Inconsistent shared outcome")
    check(set(cells) == set(product(books, TRAIN_BYTES, (0, 1), POLICIES, CEILINGS)), "Incomplete panel")
    check(len(fits) == data["deployments"], "Wrong unique deployment count")
    decision_rows = [{k: v for k, v in r.items() if k not in ("test", "deploy_s")} for r in data["rows"]]
    check(plan.get("rows") == decision_rows and selected == plan.get("selected"), "Sealed decisions changed")
    for context in product(books, TRAIN_BYTES, (0, 1), POLICIES):
        trace = [cells[(*context, k)] for k in CEILINGS]
        for a, b in zip(trace, trace[1:]):
            check(a["search_s"] < b["search_s"] and a["input_tokens"] <= b["input_tokens"]
                  and (b["validation"], b["index"]) <= (a["validation"], a["index"]),
                  "Inconsistent trace truncation")
    return cells, dict(choices=data["choices"], outcomes=file_sha(outcomes), deployments=len(fits),
                       deploy_s=sum(f[1] for f in fits.values()))


def _panel(cells, sizes, cap, draws):
    result = {}
    for p in POLICIES:
        rows = {b: [cells[b, n, s, p, cap] for n, s in product(sizes, (0, 1))] for b in CORPORA}
        flat = [r for group in rows.values() for r in group]
        by_book = {b: {k: fmean(r[k] for r in group) for k in METRICS} for b, group in rows.items()}
        result[p] = dict(contexts=len(flat), by_book=by_book,
                         average={k: fmean(r[k] for r in by_book.values()) for k in METRICS},
                         totals={k: sum(r[k] for r in flat) for k in (*COUNTS, *COSTS)},
                         over_reserve_count=sum(r["deploy_s"] > RESERVE for r in flat), paired={})
    for p, entry in result.items():
        for ref in REFERENCES:
            control = result[ref]
            diff = {b: entry["by_book"][b]["test"]-control["by_book"][b]["test"] for b in CORPORA}
            paired = (stats._paired(diff, draws) if p == rules.PRIMARY
                      else dict(delta=fmean(diff.values()), by_book=diff))
            entry["paired"][ref] = dict(
                **paired, within_reserve=not (entry["over_reserve_count"] or control["over_reserve_count"]),
                equal_targets=entry["average"]["targets"] == control["average"]["targets"],
                **{"delta_"+k: entry["average"][k]-control["average"][k] for k in (*COUNTS, *COSTS)})
    return result


def analyze(base):
    cells, inputs = {}, {}
    for i in range(3):
        pair = f"pair{i}"
        cohort, inputs[pair] = _load(Path(base)/pair/"limits", CORPORA[2*i:2*i+2])
        cells.update(cohort)
    draws = np.random.default_rng(stats.DRAW_SEED).integers(len(CORPORA), size=(stats.DRAWS, len(CORPORA)))
    groups = {"pooled": TRAIN_BYTES, **{str(size): (size,) for size in TRAIN_BYTES}}
    panels = {k: {str(cap): _panel(cells, sizes, cap, draws) for cap in CEILINGS}
              for k, sizes in groups.items()}
    design = dict(width=320, steps=6400, policies=list(POLICIES), controls=list(REFERENCES),
                  primary=rules.PRIMARY, train_bytes=list(TRAIN_BYTES), books=list(CORPORA), contexts=24,
                  limits=list(CEILINGS), targets_per_fit=FULL, replay_usd_per_s=PRICE, reserve=RESERVE,
                  bootstrap_draws=stats.DRAWS, bootstrap_seed=stats.DRAW_SEED,
                  endpoint="Deployment test nats per byte on fresh seeds. Negative policy minus control favors policy.",
                  exclusions="Width 512 repeats the first two works. The four-rate grid cannot run at the "
                             "smallest ceiling. Neither enters these panels.",
                  budget="Truncated 12-fit Qwen traces retain the original prompt. Complete rounds cost 2.4 fits. "
                         "Sequential grid uses k fits. The reuse rule uses up to ten. Each adds one deployment. "
                         "USD estimates use replay seconds, excluding cold starts and idle capacity.",
                  scope="Post hoc. The reuse rule used four works for discovery. Equal ceilings allow different "
                        "spending. The two sizes change content as well as reuse.",
                  uncertainty="Average within each work before resampling six paired works. Two share an author. "
                              "Descriptive 95% percentile intervals for blend50 only, without multiplicity adjustment.")
    return dict(design=design, panels=panels, inputs=inputs, decisions=len(cells),
                deployments=sum(x["deployments"] for x in inputs.values()), analysis_sha256=file_sha(__file__))


def report(base, output):
    summary, out = analyze(base), Path(output)
    rows = []
    for size, panels in summary["panels"].items():
        for cap, panel in panels.items():
            for p, entry in panel.items():
                row = dict(train_bytes=size, cap=int(cap), policy=p, contexts=entry["contexts"],
                           **entry["average"], over_reserve_count=entry["over_reserve_count"])
                for ref, pair in entry["paired"].items():
                    row["delta_test_vs_"+ref] = pair["delta"]
                    row["delta_usd_vs_"+ref] = pair["delta_usd"]
                    row["low95_vs_"+ref], row["high95_vs_"+ref] = pair.get("bootstrap95", ("", ""))
                rows.append(row)
    out.mkdir(exist_ok=True, parents=True)
    if (out/"limits.json").exists():
        raise FileExistsError(out/"limits.json")
    save_csv(out/"limits.csv", rows)
    summary["csv_sha256"] = file_sha(out/"limits.csv")
    write_json(out/"limits.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = report(args.base, args.output)
    print(summary["decisions"], "decisions,", summary["deployments"], "unique deployments")
