"""Build the calibration-cost ledger after all receipts are available locally."""
import csv
from datetime import datetime
from statistics import fmean
from scripts import cold_queue as study, cold_stats, overnight_report as report


def run():
    rows, overhead = study.audit()
    result = cold_stats.summarize([{k:v for k,v in r.items() if k in cold_stats.FIELDS} for r in rows], overhead)
    result["verified"] = study.sha(study.ROOT/"verified.json")
    result["freeze"] = study.sha(study.ROOT/"freeze.json")
    result["failed_attempts"] = sorted(p.name for p in (study.ROOT/"attempts").glob("*.json"))
    result["calibrations"] = study.read(study.ROOT/"selectors.json")["results"]
    result["calibration_cost"] = overhead
    report.OUT.mkdir(exist_ok=True, parents=True)
    (report.OUT/"cold-freeze.json").write_bytes((study.ROOT/"freeze.json").read_bytes())
    by_seed = {c["seed"]:c for c in study.cases()}
    ledger = []
    for r in rows:
        c = by_seed[r["seed"]]
        pick = study.read(study.live.paths(c,r["name"])[0])
        ledger.append(dict(**r, gpu=c["gpu"], **c["configs"][r["choice"]], weights=pick["weights"],
                           validation=pick["validation"], fits=len(pick["receipts"])))
    report.write_csv("cold-searches.csv", ledger)
    result["total"] = {k:sum(r[k] for r in rows)+sum(r[k] for r in overhead)
                       for k in ("seconds","targets","eval_targets")}
    result["total"]["fits"] = sum(r["fits"] for r in ledger)+36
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
    report.save("cold.json", result)
    print(result["methods"]["paired"]["vs"]["wide6"])


if __name__ == "__main__":
    run()
