"""Can a paid look at the third group help on the larger Qwen menus?

Exploratory batch replay after inspecting the two-fit failures. Buy two fits
and one 20% probe per search, then complete four probes per 12 searches.
Only the two initial 20% prefixes and the probe enter the ranking.
"""
from statistics import fmean
import json

from scripts import shortlist_analysis as stats, shortlist_queue as q
from scripts.shortlist_rescue import allocate
from tdmodel.horizon_metrics import read, check


def scores(prefixes):
    check(len(prefixes) == 3 and all(len(row[m]) == 5 for row in prefixes
          for m in ("train", "validation")), "Three paid 20% traces required")
    def features(x):
        v, t = x["validation"], x["train"]
        return dict(validation=-v[-1], train=-t[-1], small_gap=t[-1]-v[-1],
                    late_gain=v[-3]-v[-1])
    a, b, probe = map(features, prefixes)
    return {k: probe[k]-max(a[k], b[k]) for k in probe}


def schedule():
    signals, prefix, groups = {}, {}, [[], []]
    for k, c in q.ITEMS.items():
        if c["tier"] != "agent":
            continue
        groups[int(k[-1])].append(k)
        a,b = [read(q.ROOT/"search"/k/(name+".json"))["records"] for name in ("plan2","plan3")]
        extra, = set(b)-set(a)
        check(set(a)<set(b) and sorted(int(i)//4 for i in a) == [0,1] and int(extra)//4 == 2,
              "Expected third optimizer group")
        check(all(a[i]["state_sha256"] == b[i]["state_sha256"] for i in a), "Different starts")
        signals[k] = scores([q.trace(rec, 20) for rec in (*a.values(), b[extra])])
        prefix[k] = b[extra]["seconds"][4]
    check(all(len({q.ITEMS[k]["dataset"] for k in batch})==len(batch)==12 for batch in groups),
          "Expected twelve works per batch")
    routes = {"uniform": dict.fromkeys(signals, 1/3)}
    for signal in next(iter(signals.values())):
        chosen = {k for batch in groups for k in allocate({j:signals[j][signal] for j in batch},4)}
        routes[signal] = {k: int(k in chosen) for k in signals}
    return signals, prefix, routes


def run():
    signals, prefix, routes = schedule()
    rows, _ = stats._ledger(stats.read_rows(stats.OUT/"decisions.csv"))
    agent = [r for r in rows if r["tier"]=="agent"]
    def avg(k, p, field):
        return fmean(r[field] for r in agent if r["key"]==k and r["policy"]==p)

    out = {}
    for signal, weights in routes.items():
        check(len(weights)==24 and abs(sum(weights.values())-8)<1e-8, "Changed allocations")
        # If promoted, the probe becomes the third fit. Charge the live three-fit
        # arm once. Otherwise charge two full fits plus the observed prefix.
        def weighted(k, field):
            w = weights[k]
            two = avg(k, "plan2", field) + (prefix[k] if field=="total_s" else 0.)
            return (1-w)*two + w*avg(k, "plan3", field)
        test, sec = [fmean(weighted(k, field) for k in weights) for field in ("test","total_s")]
        out[signal] = dict(test=test, total_s=sec, delta=test-fmean(avg(k,"reuse6","test") for k in weights),
                           saving=1-sec/fmean(avg(k,"reuse6","total_s") for k in weights),
                           promoted=[k for k,w in weights.items() if w] if signal!="uniform" else None)
    return dict(scope="Post hoc Qwen pool only. Equal 29.6 search fits per 12 searches including probes. "
                      "Times exclude batch matching, synchronization and resume overhead. "
                      "Uniform is an expectation.", signals=signals, results=out)


if __name__=="__main__":
    q.audit()
    data = run()
    path = stats.OUT/"probe.json"
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n"
    if not path.exists():
        path.write_text(text)
    check(path.read_text()==text, "Probe analysis drift")
    for k,v in data["results"].items():
        print(k, v)
