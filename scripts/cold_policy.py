"""Two calibration searches learn one rate and one cap per optimizer."""
from statistics import fmean

from scripts import overnight_stop as stop
from scripts.retained_policy import WIDE
from tdmodel.horizon_metrics import check

NAMES = ("wide6", "paired", "single", "extremes", "race6", "probe3pat")


def fit(calibration):
    check(len(calibration)==2 and len({r["dataset"] for r in calibration}) == 2,
          "Need two distinct calibration works")
    tables = []
    for r in calibration:
        values = {}
        for receipt in r["receipts"].values():
            check(receipt["row"]["dataset"] == r["dataset"] and "test_loss" not in receipt,
                  "Invalid calibration fit")
            lr = receipt["row"]["lr"]
            curve = receipt["validation"]
            values[lr] = min((v,j*5) for j,v in enumerate(curve) if j)
        check(set(values) == set(WIDE), "Incomplete calibration")
        tables.append(values)

    def rank(rate):
        return (fmean(v[rate][0] for v in tables),rate)

    chosen = [min(rates, key=rank) for rates in (WIDE[:2], WIDE[2:])]
    return [dict(lr=r, cap=min(100,max(v[r][1] for v in tables)+5)) for r in sorted(chosen,key=rank)]


def decide(name, c, peek, model):
    check(name in NAMES and c["architecture"] == "swiglu" and c["menu"] == "optimizer"
          and (c["steps"],c["context_length"],c["width"],c["depth"],c["train_bytes"]) ==
          (1600,64,384,6,60000), "Outside study")
    if name == "probe3pat":
        return stop.decide(name,c,peek,model["prior"])
    ids = {v["lr"]:i for i,v in enumerate(c["configs"])}
    check(len(ids)==12 and all(v in ids for v in WIDE), "Invalid menu")
    observed = {}

    def buy(i,pct):
        check(0 < pct <= 100 and pct%5==0 and pct//5 >= len(observed.get(i,[])), "Bad purchase")
        arr = peek(i,pct)["validation"]
        prev = observed.get(i,[])
        check(len(arr)==1+pct//5 and arr[:len(prev)]==prev, "Invalid curve")
        observed[i] = list(arr)
        return arr[-1]

    if name in ("paired","single"):
        for p in model["pair"][:2 if name=="paired" else 1]:
            buy(ids[p["lr"]],p["cap"])
    else:
        pool = [ids[r] for r in ((min(WIDE),max(WIDE)) if name=="extremes" else WIDE)]
        if name=="race6":
            pool = [i for _,i in sorted((buy(i,10),i) for i in pool)[:2]]
        for i in pool:
            best = float("inf")
            for pct in stop.GRID:
                value = observed[i][pct//5] if len(observed.get(i,[])) > pct//5 else buy(i,pct)
                if value < best:
                    best, last = value,pct
                if pct-last == 10:
                    break
    _,choice,pct = min((v,i,j*5) for i,a in observed.items() for j,v in enumerate(a) if j)
    return choice,pct
