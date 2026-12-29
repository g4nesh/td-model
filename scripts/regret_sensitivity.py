"""Exploratory checks using frozen hybrid pairs and search-only outcomes.

This analysis never updates the registered policies or reads deployment loss.
It estimates the room for improvement after the first cut and tests whether
removing exact duplicates from training would change the second cut.
"""
import argparse
from collections import Counter
import json
from statistics import fmean

from scripts import regret_estimators as e, regret_analysis as a, regret_queue as q
from scripts.scale_plan import check, read, file_sha


def distinct(groups):
    """Match on work, recipes, both prefixes and endpoint at fit precision."""
    unique = {}
    for work, panel in groups:
        key = json.dumps([work, sorted(panel, key=lambda v: v[0]["lr"])], sort_keys=True)
        unique.setdefault(key, (work, panel))
    return list(unique.values())


def compare(acts, bank, c, alternative):
    """Attribute search regret to the 20% cut and conditional 60% cut."""
    original = acts[e.PRIMARY]
    hybrid = acts["blend50"]
    final = [r["validation"][-1] for r in bank]
    pairs = []
    for g in original["gates"]:
        lo, hi = g["pair"]
        ids = [lo, hi]
        keep = g["keep"]
        leader, = [i for i in ids if hybrid["seen"][i] == 100]
        data = [dict(**{k:bank[i]["row"][k] for k in e._FIELDS},
                     **{k:[round(v, 5) for v in bank[i][k][:13]] for k in ("train", "validation")})
                for i in ids]
        v = [d["validation"][-1] for d in data]
        check(leader == ids[int(v[1] < v[0])], "Different current-loss decision")
        y = [final[i] for i in ids]
        truth = e._drop(y[1]-y[0])
        naive = e._drop(v[1]-v[0])
        rerun = e.predict(alternative, data)[e.PRIMARY]
        alt = ids[int(rerun[1] > rerun[0])]
        pairs.append(dict(
            low=lo, high=hi, kept=keep, current=leader, deduplicated=alt,
            best=min(y), current_cost=final[leader]-min(y), cost=final[keep]-min(y),
            dedup_cost=final[alt]-min(y), zero_mae=float(truth.mean()),
            current_mae=float(abs(naive-truth).mean()),
            mae=float(abs(g["drop_cost"]-truth).mean()),
            dedup_mae=float(abs(rerun-truth).mean())))
    ceiling = min(r["best"] for r in pairs)
    def best(k):
        return min((r[k] for r in pairs), key=lambda i: (final[i], i))
    pick, current, dedup = best("kept"), best("current"), best("deduplicated")
    check(pick == original["choice"] and current == hybrid["choice"], "Choice drift")
    return dict(key=c["key"], tier=c["tier"], dataset=c["dataset"], train_bytes=c["train_bytes"],
                seed=c["seed"], cut20=ceiling-min(final), current_cut60=final[current]-ceiling,
                cut60=final[pick]-ceiling, dedup_cut60=final[dedup]-ceiling,
                choice=pick, current=current, deduplicated=dedup, pairs=pairs)


def summarize(rows):
    check(len(set(Counter(r["dataset"] for r in rows).values())) == 1, "Unbalanced data")
    panels = [p for r in rows for p in r["pairs"]]
    return dict(contexts=len(rows), panels=len(panels),
                changed_vs_hybrid=sum(r["current"] != r["choice"] for r in rows),
                changed_vs_dedup=sum(r["deduplicated"] != r["choice"] for r in rows),
                pair_changes=sum(p["current"] != p["kept"] for p in panels),
                pair_better=sum(p["cost"] < p["current_cost"] for p in panels),
                pair_worse=sum(p["cost"] > p["current_cost"] for p in panels),
                pair_dedup_changes=sum(p["deduplicated"] != p["kept"] for p in panels),
                **{k:fmean(p[k] for p in panels) for k in
                   ("zero_mae","current_mae","mae","dedup_mae","current_cost","cost","dedup_cost")},
                **{k:fmean(r[k] for r in rows) for k in ("cut20","cut60","current_cut60","dedup_cut60")})


def run(write=False):
    history = list(e._groups())
    clean = distinct(history)
    check(len(history) == 220 and len(clean) == 212, "History changed")
    alternative = e._fit(clean)
    binding = q.verify()
    seal = read(q.ROOT/"sealed.json")
    check(binding == seal["binding"] and file_sha(q.ROOT/"sealed.json") ==
          read(q.ROOT/"verified.json")["sealed"], "Bank unverified")
    rows = []
    for key, c in q.ITEMS.items():
        bank = [q.load(c, i, False, binding) for i in range(12)]
        actions = read(q.ROOT/"actions"/(key+".json"))
        check(q.policy.lm.digest([bank, actions]) == seal["hashes"][key], "Changed inputs")
        rows.append(compare(actions, bank, c, alternative))
    summary = {}
    for tier in ("rates", "shift"):
        sub = [r for r in rows if r["tier"] == tier]
        summary[tier] = {"all":summarize(sub)}
        for size in sorted({r["train_bytes"] for r in sub}):
            summary[tier][str(size)] = summarize([r for r in sub if r["train_bytes"] == size])
    result = dict(scope="Exploratory. Only observed validation, no additional fresh test.",
                  historical_panels=len(history), distinct_panels=len(clean), tiers=summary, rows=rows)
    dest = a.OUT/"sensitivity.json"
    if write and not dest.exists():
        with dest.open("x") as f:
            json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    check(read(dest) == result, "Sensitivity results changed")
    print("Verified",len(rows),"searches and",len(rows)*3,"pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
