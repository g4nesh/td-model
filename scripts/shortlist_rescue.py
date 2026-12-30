"""Post hoc replay of an extra four fits per batch of twelve two-fit searches.

The failure on Man and Nature motivated these diagnostics. No threshold or
policy from this analysis counts toward the original trial. Every policy
observes the two paid curves in each search. Either expand one search to
six fits or four searches to three. Each book appears once in each batch.
Also try fixed, local rebound thresholds without the shared budget.
"""
import argparse
import json
from collections import defaultdict
from statistics import fmean, stdev

from scripts import shortlist_analysis as stats, shortlist_queue as q
from scripts.shortlist_route import schedule
from tdmodel.horizon_metrics import check, read


def scores(two, predicted_gap=None):
    """No access to remaining trajectories or any fresh labels."""
    check(len(two) == 2, "Expected two completed fits")
    best, runner = sorted(two, key=lambda r: r["validation"][-1])
    v = best["validation"]
    out = dict(rebound=v[-1]-min(v[10:]), gap=v[-1]-best["train"][-1],
               validation=v[-1], separation=runner["validation"][-1]-v[-1])
    if predicted_gap is not None:
        out["static"] = -predicted_gap
    return out


def allocate(values, count):
    """Fixed pseudorandom tie order independent of loss or method."""
    from random import Random
    keys = sorted(values)
    Random(123033).shuffle(keys)
    return sorted(keys, key=values.get, reverse=True)[:count]


def plan(agent=False):
    groups, signals = defaultdict(list), {}
    items = {k: {} for k, v in q.ITEMS.items() if v["tier"]=="agent"} if agent else schedule()
    for k, c in items.items():
        tier, _, rep = k.split("-")
        groups[tier, rep].append(k)
        fits = read(q.ROOT/"search"/k/"plan2.json")["records"]
        signals[k] = scores(fits.values(), c.get("gap"))
    check(len(groups) == (2 if agent else 4) and all(len({q.ITEMS[k]["dataset"] for k in batch}) == 12
                                   for batch in groups.values()), "Expected four batches")
    routes = {}
    for name, count in (("plan3", 4), ("reuse6", 1)):
        routes[name] = {"uniform": dict.fromkeys(signals, count/12)}
        for signal in next(iter(signals.values())):
            selected = set()
            for batch in groups.values():
                selected.update(allocate({k: signals[k][signal] for k in batch}, count))
            routes[name][signal] = {k: int(k in selected) for k in signals}
    for threshold in (.005, .02, .05, .10):
        routes["reuse6"][f"local_{threshold}"] = {
            k: int(v["rebound"] > threshold) for k, v in signals.items()}
    return routes, signals


def evaluate(routes, rows, agent=False):
    main = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if (r["tier"] == "agent") == agent:
            main[r["key"]][r["policy"]].append(r)
    # Each expansion charges the initial two live timings plus incremental
    # fits with their setup and hashing. Bookkeeping overhead is estimated
    # conservatively by retaining the reference arm's full residual overhead.
    extra = {}
    for k in main:
        folder = q.ROOT/"search"/k
        base = read(folder/"plan2.json")["records"]
        for end in routes:
            other = read(folder/(end+".json"))
            rec = other["records"]
            check(set(base) < set(rec) and all(base[i]["state_sha256"] == rec[i]["state_sha256"]
                  and base[i]["validation"] == rec[i]["validation"] for i in base), "Non-nested fits")
            shared = read(q.ROOT/"proposals"/(k+".json"))["seconds"] if agent else 0.
            extra[k, end] = other["act"]["seconds"] - shared - sum(rec[i]["elapsed_s"] for i in base)
            check(extra[k, end] > 0, "Missing cost")

    def avg(k, arm, field):
        return fmean(r[field] for r in main[k][arm])

    result = []
    for end, rules in routes.items():
        for rule, weights in rules.items():
            fixed = not rule.startswith("local_")
            fits = 2 + fmean(weights.values())*(stats.FITS[end]-2)
            check(set(weights) == set(main) and (not fixed or abs(fits-7/3)<1e-8), "Wrong budget")
            times, by_book = [], defaultdict(list)
            for k, w in weights.items():
                b = q.ITEMS[k]["dataset"]
                x, y = avg(k, "plan2", "test"), avg(k, end, "test")
                by_book[b].append((1-w)*x+w*y)
                times.append(avg(k, "plan2", "search_s")+w*extra[k, end]+
                             (1-w)*avg(k, "plan2", "deploy_s")+w*avg(k, end, "deploy_s"))
            values = {b: fmean(v) for b, v in by_book.items()}
            rec = dict(expand_to=end, signal=rule, fits=fits, fixed=fixed, test=fmean(values.values()),
                       total_s=fmean(times), by_book=values, expanded=None if rule=="uniform" else
                       [k for k, w in weights.items() if w])
            for ref in stats.REFERENCES:
                totals = defaultdict(list)
                for k in weights:
                    totals[q.ITEMS[k]["dataset"]].append(avg(k, ref, "test"))
                diff = [values[b]-fmean(v) for b, v in totals.items()]
                rec[ref] = dict(delta=fmean(diff),
                                saving=1-rec["total_s"]/fmean(avg(k, ref, "total_s") for k in weights))
                # Only the local thresholds avoid cross-book allocation dependence.
                if not fixed:
                    rec[ref]["descriptive_upper"] = fmean(diff)+stats.T95*stdev(diff)/12**.5
            result.append(rec)
    return result


def prior_check():
    """Historical rate panel. Report missing paired outcomes without imputation."""
    from scripts import regret_queue as old, shortlist_policy as policy

    binding = old.verify()
    seal, verified = (read(old.ROOT/f"{name}.json") for name in ("sealed","verified"))
    digest = q.file_sha(old.ROOT/"sealed.json")
    check(binding == seal["binding"] and digest == verified["sealed"], "Previous study drift")
    rows = []
    for k, c in old.ITEMS.items():
        if c["tier"] != "rates":
            continue
        bank = [old.load(c, i, False, binding) for i in range(12)]
        acts = read(old.ROOT/"actions"/(k+".json"))
        check(old.policy.lm.digest([bank, acts]) == seal["hashes"][k], "Previous bank drift")
        pair = policy._shortlist(c, "plan2")
        val = lambda i: bank[i]["validation"][-1]
        early = min(pair, key=lambda i: (val(i), i))
        six = seal["choices"][k]["reuse_32"]
        rebound = scores([bank[i] for i in pair])["rebound"]
        selected = six if rebound > .05 else early
        diff = None
        if selected in seal["choices"][k].values():
            tests = []
            for i in (selected, six):
                receipt = old.load(c, i, True, digest)
                check(old.policy.lm.digest(receipt) == verified["deployments"][k][str(i)],
                      "Previous test drift")
                tests.append(receipt["test"])
            diff = tests[0]-tests[1]
        rows.append(dict(key=k, rebound=rebound, selected=selected, reference=six,
                         validation_delta=val(selected)-val(six), test_delta=diff))
    check(len(rows) == 36, "Incomplete historical cohort")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", action="store_true", help="Requires the previous regret snapshot")
    args = cli.parse_args()
    if args.prior:
        path = stats.OUT/"historical.json"
        records = prior_check()
        text = json.dumps(records, indent=2, sort_keys=True, allow_nan=False)+"\n"
        if not path.exists():
            path.write_text(text)
        check(path.read_text() == text, "Historical sensitivity changed")
        print(len(records), "previous searches,", sum(r["test_delta"] is None for r in records), "unpaired")
        raise SystemExit
    q.audit()
    rows, _ = stats._ledger(stats.read_rows(stats.OUT/"decisions.csv"))
    path = stats.OUT/"rescue.json"
    data = dict(scope="Post hoc replay after inspection. Four main and two agent 12-work batches. "
                      "28 search fits per batch except local thresholds. No timing of allocation. "
                      "Uniform is the exact random expectation. No formal inference.")
    for name in ("main", "agent"):
        routes, signals = plan(name=="agent")
        results = evaluate(routes, rows, name=="agent")
        data[name] = dict(signals=signals, results=results)
        for r in results:
            print(name, r["expand_to"], r["signal"], "%.3f" % r["fits"],
                  "%.6f" % r["test"], "%.3f" % r["total_s"],
                  *(tuple(round(v, 6) for v in r[ref].values()) for ref in stats.REFERENCES))
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n"
    if not path.exists():
        path.write_text(text)
    check(path.read_text() == text, "Rescue replay changed")
