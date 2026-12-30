"""Recompute the transfer study results after receiving both private bundles."""
import csv
from datetime import datetime
from statistics import fmean
from scripts import overnight_report as main, retained_queue as study


def run():
    rows = study.audit()
    result = study.stats.summarize(rows)
    result["verified"] = study.sha(study.ROOT/"verified.json")
    result["freeze"] = study.sha(study.ROOT/"freeze.json")
    result["failed_attempts"] = sorted(p.name for p in (study.ROOT/"attempts").glob("*.json"))
    main.OUT.mkdir(exist_ok=True, parents=True)
    (main.OUT/"retained-freeze.json").write_bytes((study.ROOT/"freeze.json").read_bytes())
    lookup = {c["seed"]:c for c in study.cases()}
    charged = []
    for r in rows:
        c = lookup[r["seed"]]
        p, _ = study.paths(c,r["name"])
        pick = study.read(p)
        charged.append(dict(**r, train_bytes=c["train_bytes"], gpu=c["gpu"], **c["configs"][r["choice"]],
                            weights=pick["weights"], validation=pick["validation"], fits=len(pick["receipts"]),
                            finish=sum(v == 100 for v in pick["paid"])))
    main.write_csv("retained-searches.csv",charged)
    result["total"] = {k:sum(r[k] for r in charged) for k in ("seconds","targets","eval_targets","fits","finish")}
    samples = {0:[], 1:[]}
    times = []
    with (study.ROOT/"telemetry.csv").open() as f:
        for r in csv.reader(f):
            if not r or r[0] == "timestamp":
                continue
            times.append(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f"))
            samples[int(r[1])].append(float(r[2].split()[0]))
    result["telemetry"] = {g:dict(n=len(v), mean_utilization=fmean(v)) for g,v in samples.items()}
    result["study_window_seconds"] = (max(times)-min(times)).total_seconds()
    result["estimated_window_usd"] = result["study_window_seconds"] * 4.39/3600
    main.save("retained.json", result)
    print(result["methods"][result["primary"]], flush=True)


if __name__ == "__main__":
    run()
