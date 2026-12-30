"""Descriptive comparisons, kept separate from the four frozen claims."""
from collections import defaultdict
from math import fsum
from statistics import fmean
from scripts import overnight_report as report

q = report.q


def more_cost(r):
    s = q.read(q.search_file(r, r["name"]))
    ts = [q.read(q.test_file(r,r["choice"],r["pct"],rep)) for rep in q.SEEDS]
    return dict(loop_s=fsum(v["train_s"] for v in s["receipts"].values())+
                fmean(x["receipt"]["train_s"] for x in ts),
                seconds=r["search_s"]+r["deployment_s"],
                targets=r["search_targets"]+r["deployment_targets"],
                all_targets=r["search_targets"]+r["deployment_targets"]+r["search_eval"]+r["deployment_eval"])


def paired(rows, a, b):
    by_key = defaultdict(dict)
    for r in rows:
        by_key[r["key"]][r["name"]] = r
    works = defaultdict(list)
    totals = defaultdict(lambda:[0.,0.])
    for key, choices in by_key.items():
        x,y = choices[a],choices[b]
        works[x["dataset"]].append(x["test_loss"]-y["test_loss"])
        for j,r in enumerate((x,y)):
            for k,v in r["cost"].items():
                totals[k][j] += v
    penalties = [fmean(v) for v in works.values()]
    return dict(works=len(works), contexts=len(by_key), delta=fmean(penalties),
                wins=sum(v<0 for v in penalties),ties=penalties.count(0.),losses=sum(v>0 for v in penalties),
                max_loss=max(penalties), worst_work=max(works,key=lambda k:fmean(works[k])),
                **{k+"_saved":1-x/y for k,(x,y) in totals.items()})


def run():
    rows = q.audit()
    for r in rows:
        r["cost"] = more_cost(r)
    panels = {}
    for menu in q.MENUS:
        group = [r for r in rows if r["menu"]==menu]
        panels[menu] = {}
        for a,b in (("tuned1","probe3pat"),("budget1","probe3pat"),("tuned1","patience6"),
                    ("probe3pat","patience6"),("budget1","patience6"),("adaptive","reuse6"),
                    ("history2","gp6")):
            data = dict(all=paired(group,a,b))
            for field in ("train_bytes","architecture"):
                for cat in sorted({r[field] for r in group}):
                    data[str(cat)] = paired([r for r in group if r[field]==cat],a,b)
            panels[menu][a+"_vs_"+b] = data
        pool = {}
        for r in group:
            if r["name"]!="probe3pat":
                continue
            seen = q.read(q.search_file(r,"patience6"))["seen"]
            pool[r["key"]]=bool(seen[r["choice"]])
        panels[menu]["coverage"] = {label:paired([r for r in group if pool[r["key"]] == flag],
                                                       "probe3pat","patience6")
                                     for label,flag in [("inside",True),("outside",False)]
                                     if flag in pool.values()}
    report.save("contrasts.json",panels)


if __name__=="__main__":
    run()
