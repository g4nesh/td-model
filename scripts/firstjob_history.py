"""Falsification check for the 10% shortcut using earlier validation-only panels."""
from collections import Counter
import json
from pathlib import Path

from scripts.firstjob_replay import early_choice, OUT
from scripts.firstjob_queue import ROOT, cases
from tdmodel.horizon_metrics import check, read, sha

HISTORY = Path("runs/matched-2026-12-30")


def compare(records):
    result = {}
    for cap in (5,10,20,30,40,50,60,80,100):
        picks = [early_choice(r,cap,True)[0] for r in records]
        result[str(cap)] = dict(choices=dict(Counter(picks)),
                                correct=sum(p==r["best"][1] for p,r in zip(picks,records)))
    check(result["100"]["correct"] == len(records), "Inconsistent menu")
    return result


def run():
    verified = read("reports/matched-2026-12-30/matched.json")["verified"]
    check(sha(HISTORY/"verified.json") == verified and
          sha(HISTORY/"sealed.json") == read(HISTORY/"verified.json")["sealed"], "Historical seal")
    manifest = read("reports/matched-2026-12-30/matched-freeze.json")
    check(manifest == read(HISTORY/"freeze.json"), "Historical schedule")
    files = read(HISTORY/"sealed.json")["files"]
    data = dict(verified=verified, scope="Historical validation only. Two seeds per book. "
                "Agreement with the six-fit recipe, no time or test loss estimate.", models={})
    for model in ("s640","g768"):
        records = []
        for c in manifest["confirmation"]:
            if c["model"] == model:
                p = f"picks/{c['key']}/wide6.json"
                check(sha(HISTORY/p)==files[p], "Changed historical record")
                records.append(read(HISTORY/p))
        check(len(records)==48, "Incomplete model")
        data["models"][model] = dict(jobs=len(records),caps=compare(records))
    OUT.mkdir(exist_ok=True,parents=True)
    current = read(OUT/"firstjob.json")
    check(sha(ROOT/"verified.json")==current["verified"] and
          sha(ROOT/"sealed.json")==read(ROOT/"verified.json")["sealed"], "Current seal")
    data["current_verified"] = current["verified"]
    data["scope"] = ("Validation-only replay of prefix choice against eventual six-fit recipe. "
                     "Two seeds per historical work, one per new job. No cost or test estimate.")
    signed = read(ROOT/"sealed.json")["files"]
    for label in ("main","stress"):
        records = []
        count = current["campaigns"][label]["jobs"]
        for c in cases(label)[:count]:
            p = f"picks/{c['key']}/wide6.json"
            check(sha(ROOT/p)==signed[p], "Changed current record")
            records.append(read(ROOT/p))
        check(len(records)==count, "Incomplete campaign")
        if records:
            data["models"][label] = dict(jobs=count, caps=compare(records))
    (OUT/"historical-check.json").write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")


if __name__ == "__main__":
    run()
