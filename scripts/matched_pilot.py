"""Exploratory one-pilot and two-pilot replays on completed searches.

For each of 24 books in turn, buy all six fits there and keep the selected
model. Use the validation winner's recipe on the other 23 jobs. In the
two-pilot variant rank by the mean best averaged validation on two paid
six-fit jobs. Refuse unsupported counterfactuals. Predictions never use
test outcomes. These overlapping orders are sensitivity checks only.
"""
import json
from itertools import combinations
from statistics import fmean

from scripts import check_matched as audit, matched_queue as study
from scripts.average_replay import table


def route(panel, pilots):
    """Choose before observing the outcomes of any other job."""
    audit.check(len(set(pilots)) == len(pilots) in (1, 2), "Invalid pilot count")
    rates = set(study.WIDE)
    audit.check(all(panel[p].keys() == rates for p in pilots), "Incomplete pilot")
    return min(rates, key=lambda lr: (fmean(panel[p][lr] for p in pilots), lr))


def replay(books, panel, rows, pilots):
    lr = route(panel, pilots)
    selected = []
    for b in books:
        ref = rows[b, "wide6"]
        if b in pilots:
            selected.append(ref)
        else:
            r = rows[b, "matched1"]
            # Only a one-fit, no-cap trace of the selected rate with the
            # original patience and identical paired seed is admissible.
            audit.check(r["lr"] == lr and r["fits"] == 1 and r["seed"] == ref["seed"]
                        and r["gpu"] == ref["gpu"], "Missing exactly matching deployment")
            selected.append(r)
    return selected


def comparison(a, b):
    audit.check(len(a) == len(b) and len(a) in (24,48), "Missing jobs")
    out = {}
    for k in ("seconds", "targets", "all_targets"):
        def total(records):
            if k == "all_targets":
                return sum(r["targets"] + r["eval_targets"] for r in records)
            return sum(r[k] for r in records)
        used, base = total(a), total(b)
        out[k] = 1-used/base
        if k == "seconds":
            out["extra_seconds_per_job_to_half"] = (base/2-used)/len(a)
    out.update(test_delta=fmean(x["test_loss"]-y["test_loss"] for x,y in zip(a,b)),
               identical_weights=sum(x["weights"]==y["weights"] for x,y in zip(a,b)))
    return out


def ranges(values):
    return {k: [min(v[k] for v in values), max(v[k] for v in values)] for k in values[0]}


def analyze(model, rows, books, wide, size):
    campaigns = {ref: {"paired": [], "separate": []} for ref in study.REFS}
    for pilots in combinations(books, size):
        selected = []
        for i in study.REPS:
            jobs = {(b,n):rows[b,model,i,n] for b in books for n in ("matched1", *study.REFS)}
            choices = replay(books, wide[model,i], jobs, pilots)
            selected.extend(choices)
            for ref in study.REFS:
                campaigns[ref]["separate"].append(comparison(choices, [jobs[b,ref] for b in books]))
        for ref in study.REFS:
            base = [rows[b,model,i,ref] for i in study.REPS for b in books]
            campaigns[ref]["paired"].append(comparison(selected, base))
    return {ref: dict(pilot_sets=len(g["paired"]), paired=ranges(g["paired"]),
                      separate=ranges(g["separate"])) for ref,g in campaigns.items()}


def run():
    summary, rows, fees, manifest = audit.load(audit.OUT)
    audit.contrasts(summary, rows, fees)
    root = study.ROOT
    audit.check(audit.digest(root/"verified.json") == summary["verified"] and
                audit.digest(root/"sealed.json") == audit.read(root/"verified.json")["sealed"],
                "Unverified decisions")
    files = audit.read(root/"sealed.json")["files"]
    books = sorted({b for b, *_ in rows})
    wide = {}
    for c in manifest["confirmation"]:
        pick = study.paths(c, "wide6")[0]
        audit.check(audit.digest(pick) == files[str(pick.relative_to(root))], "Changed pilot")
        recipes = table(audit.read(pick))
        wide.setdefault((c["model"], c["rep"]), {})[c["dataset"]] = {
            lr: info["averaged"][0] for lr, info in recipes.items()}
    return dict(scope="Exploratory replay using measured searches. No new independent runs. "
                      "One or two of the 24 jobs per seed serve as pilots. "
                      "No charge for new routing code. Timing is allocated from the original arms. "
                      "Paired pools both seeds for each pilot set. Separate reports individual seeds.",
                by_model={m: {str(k): analyze(m, rows, books, wide, k) for k in (1,2)}
                          for m in study.MODELS})


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False, indent=2))
