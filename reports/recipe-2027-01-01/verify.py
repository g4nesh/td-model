"""Check the paper from the compact ledgers, without downloading the private archive."""
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def ledger(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def verify():
    raw = ledger("stability.csv")
    assert len(raw) == 24*(8+8+8+7)
    results = defaultdict(dict)
    for r in raw:
        a = (r["experiment"],r["arm"])
        task = r["task"]
        assert task not in results[a]
        results[a][task] = r
        assert float(r["loss"]) == (float(r["first"])+float(r["second"]))/2
    settings = {}
    for r in ledger("extra_paired.csv")+ledger("paired.csv"):
        v = results[r["experiment"],r["arm"]][r["task"]]
        assert v["fit"] == r["fit"] and v["first"] == r["test_loss"]
        key = (r["task"],r["fit"])
        choice = tuple(r[k] for k in ("optimizer","lr","schedule","wd"))
        assert settings.setdefault(key,choice) == choice
    assert len(settings)==195 and len(results)==31
    s = json.loads((ROOT/"stability.json").read_bytes())
    assert sum(k["completed"] for k in s["physical"].values()) == 872
    assert all(not k["failed"] and not k["incomplete"] for k in s["physical"].values())
    for (mode,arm),rows in results.items():
        assert len(rows) == 24
        ref = results[mode,"qwen"]
        grouped = defaultdict(list)
        for t,v in rows.items():
            assert float(v["qwen"]) == float(ref[t]["loss"])
            diff = float(v["loss"])-float(ref[t]["loss"])
            assert isclose(diff,float(v["difference"]),abs_tol=1e-12)
            grouped[v["book"]].append(diff)
        assert len(grouped)==12 and all(len(g)==2 for g in grouped.values())
        data = s["panels"]["all"][mode][arm]
        assert isclose(mean(float(v["loss"]) for v in rows.values()),data["mean_test"],abs_tol=1e-12)
        assert isclose(mean(mean(g) for g in grouped.values()),data["delta"],abs_tol=1e-12)
    def loss(mode,arm):
        return mean(float(v["loss"]) for v in results[mode,arm].values())
    assert [round(loss("unwrapped",arm),4) for arm in ("qwen","trace")] == [1.7173,1.8586]
    assert [round(loss("menu",arm),4) for arm in ("qwen","trace","grid")] == [1.6209,1.8027,1.7358]
    assert [round(loss("revise",arm),4) for arm in ("qwen","projected","keep","static")] == [
        2.0053,1.7154,1.7173,1.6610]
    proj, static = results["revise","projected"], results["revise","static"]
    assert {t for t,v in proj.items() if v["fit"] != static[t]["fit"]} == {"b573r0"}
    for t,v in proj.items():
        for seed in ("first","second"):
            assert (float(v[seed]) < float(results["revise","qwen"][t][seed])) == (v["reuse"]=="high")
        for arm in ("projected","static","qwen"):
            opt,lr,sched,wd = settings[t,results["revise",arm][t]["fit"]]
            assert (opt,sched,wd) == ("AdamW","cosine","0.075")
        if v["reuse"]=="low":
            assert settings[t,v["fit"]][1]=="0.0022"
    assert all(r["fallback"]=="1" for r in ledger("paired.csv")
               if r["experiment"]=="gen" and int(r["input_tokens"]))
    assert json.loads((ROOT/"extra_summary.json").read_bytes())["unwrap_counts"]["recovered"]==120
    for mode in ("unwrapped","revise","menu"):
        print(mode, {k:round(loss(mode,k),5) for exp,k in results if exp==mode})
    print("Verified 195 distinct selections, two evaluation seeds and the 12-book reversal.")


if __name__ == "__main__":
    verify()
