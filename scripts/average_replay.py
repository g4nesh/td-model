"""Exploratory validation-only replay. No access to the scores directory.

Repartition the 24 works within each seed. Calibrate raw vs averaged
selection on the same two books, then purchase one or two full patience
traces on each of the remaining 22. Both setups pay for two complete
six-recipe panels. Report training targets only, never time or test loss.
"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

from scripts.check_direct_costs import OUT, require

ROOT = Path("runs/average-2026-12-30")


def table(record):
    result = {}
    expected = set()
    for key, r in record["receipts"].items():
        lr = r["row"]["lr"]
        require(lr not in result, "Duplicate rate")
        raw = [(v, int(key), j*5, 1) for j, v in enumerate(r["validation"][1:], 1)]
        require(raw and len(raw)*163840 == r["targets"], "Inconsistent prefix cost")
        options = raw.copy()
        for _, i, pct, _ in raw:
            for window in range(2, min(3, pct//5)+1):
                label = f"{i}-{pct}-{window}"
                expected.add(label)
                options.append((record["extra"][label], i, pct, window))
        result[lr] = {"raw": min(raw), "averaged": min(options), "targets": r["targets"]}
    require(len(result) == 6 and expected == record["extra"].keys(), "Incomplete menu")
    require(list(min(r["averaged"] for r in result.values())) == record["best"], "Wrong winner")
    return result


def replay(panel, objective, k):
    books = sorted(panel)
    rates = sorted(panel[books[0]])
    require(len(books) > 2 and all(sorted(t) == rates for t in panel.values()), "Invalid panel")
    require(objective in ("raw", "averaged") and k in (1, 2), "Unknown rule")
    costs = {book: sum(r["targets"] for r in t.values()) for book, t in panel.items()}
    charges, menus, deltas, full = [], Counter(), [], 0
    total = sum(costs.values())
    reference, half = [], 0
    for pair in combinations(books, 2):
        purchased = sum(costs[book] for book in pair)
        reference.append(total - purchased)
        selected = sorted(rates, key=lambda lr: (
            fmean(panel[b][lr][objective][0] for b in pair), lr))[:k]
        menus[",".join(map(str, sorted(selected)))] += 1
        matched = True
        for book in books:
            if book in pair:
                continue
            trials = panel[book]
            purchased += sum(trials[lr]["targets"] for lr in selected)
            best = min(r["averaged"] for r in trials.values())
            choice = min(trials[lr]["averaged"] for lr in selected)
            require(best == choice or best[0] < choice[0], "Validation tie across recipes")
            deltas.append(choice[0]-best[0])
            matched &= best == choice
        charges.append(purchased)
        half += int(2*purchased <= reference[-1])
        full += int(matched)
    return dict(pairs=len(charges), exact_panels=full, menus=dict(menus),
                same_checkpoint=deltas.count(0.), heldout_choices=len(deltas),
                mean_validation_excess=fmean(deltas), max_validation_excess=max(deltas),
                half_when_setup_extra=half,
                training_saving_setup_extra=1-sum(charges)/sum(reference),
                training_saving_setup_serves_two_jobs=1-fmean(charges)/total)


def main():
    panels = [{}, {}]
    for c in json.loads((ROOT/"freeze.json").read_text())["confirmation"]:
        record = json.loads((ROOT/"picks"/c["key"]/"wideAvg.json").read_text())
        panel = panels[c["rep"]]
        require(c["dataset"] not in panel and record["key"] == c["key"], "Duplicate or wrong case")
        panel[c["dataset"]] = table(record)
    require(len(panels[0]) == 24 and panels[0].keys() == panels[1].keys(), "Missing work")
    result = dict(scope="Post hoc, validation only. Splits overlap. No wall time or test estimate.",
                  training_budget="2 calibration books plus 22 jobs vs 22 or 24 broad searches")
    for mode in ("raw", "averaged"):
        for k in (1, 2):
            result[f"{mode}_{k}"] = [replay(p, mode, k) for p in panels]
    (OUT/"average-replay.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
