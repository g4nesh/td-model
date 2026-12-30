"""Exploratory sensitivity analysis of the verified decisions.csv ledger.

A context is one work, menu and search seed. When choices differ, compare
candidate minus reference validation loss against the difference of the two
three-seed test means. A negative difference favors the candidate. Count a
reversal only for opposite, nonzero signs. A seed flip requires at least one
strict win and one strict loss among the three matched deployment seeds.
Ties use exact equality before CSV rounding. Reversal and flip counts can
overlap. Both tie counts also cover differing choices only. Same-choice
contexts enter all work means with zero difference. For a tied worst work,
the first work in alphabetical order supplies the displayed name.

Each leave-one-out estimate drops a whole work and retains 11 equally
weighted works. Upper limits use one-sided Student t with 10 degrees of
freedom. These correlated diagnostics never change the primary decision.
"""
import argparse
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from scripts import shortlist_analysis as base
from tdmodel.horizon_metrics import check

T95_10 = 1.812461122811676
PAIRS = {"plan3": base.REFERENCES, "plan2": base.REFERENCES,
         "live3": ("blind3", "early3", "plan3"), "qwen_plan3": ("qwen3",)}


def _pair(tier, candidate, reference, contexts):
    books = defaultdict(list)
    changed = val_win_test_loss = val_loss_test_win = flips = 0
    val_ties = test_ties = 0
    for arms in contexts.values():
        # The validated ledger aligns each arm by deployment seed.
        a, b = arms[candidate], arms[reference]
        pairs = list(zip(a, b, strict=True))
        books[a[0]["dataset"]].extend(pairs)
        if a[0]["choice"] == b[0]["choice"]:
            continue
        changed += 1
        v = a[0]["validation"] - b[0]["validation"]
        d = fmean(x["test"] for x in a) - fmean(y["test"] for y in b)
        val_win_test_loss += v < 0 < d
        val_loss_test_win += d < 0 < v
        val_ties += v == 0
        test_ties += d == 0
        gaps = [x["test"] - y["test"] for x, y in pairs]
        flips += min(gaps) < 0 < max(gaps)

    delta = {book: fmean(x["test"] for x, _ in pairs) - fmean(y["test"] for _, y in pairs)
             for book, pairs in sorted(books.items())}
    check(len(delta) == 12, "Expected 12 works for t(10) deletion diagnostics")
    means, upper = [], []
    for omit in delta:
        rest = [v for book, v in delta.items() if book != omit]
        means.append(fmean(rest))
        upper.append(means[-1] + T95_10 * stdev(rest) / sqrt(11))
    return dict(tier=tier, candidate=candidate, reference=reference,
                searches=len(contexts), different_choice=changed,
                reversals=val_win_test_loss + val_loss_test_win,
                val_win_test_loss=val_win_test_loss, val_loss_test_win=val_loss_test_win,
                validation_ties=val_ties, test_ties=test_ties, seed_flips=flips,
                test_delta=fmean(delta.values()), best_delta=min(delta.values()),
                worst_delta=max(delta.values()), worst_work=max(delta, key=delta.get),
                loo_delta_min=min(means), loo_delta_max=max(means),
                loo_upper95_t_min=min(upper), loo_upper95_t_max=max(upper))


def analyze(rows):
    ledger, present = base._ledger(rows)
    result = []
    for tier in ("main", *base.TIERS):
        tiers = ("rates", "novel") if tier == "main" else (tier,)
        names = set.intersection(*(present[t] for t in tiers))
        contexts = defaultdict(lambda: defaultdict(list))
        for row in ledger:
            if row["tier"] in tiers:
                contexts[row["key"]][row["policy"]].append(row)
        for name, refs in PAIRS.items():
            for ref in refs:
                if {name, ref} <= names:
                    result.append(_pair(tier, name, ref, contexts))
    return result


def export(directory=base.OUT, *, write=True):
    directory = Path(directory)
    rows = analyze(base.read_rows(directory / "decisions.csv"))
    path = directory / "stability.csv"
    data = base._csv(rows).encode()
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    check(path.read_bytes() == data, "Stability report drift")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=base.OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print("Verified", len(export(args.directory, write=not args.verify)), "stability comparisons")
