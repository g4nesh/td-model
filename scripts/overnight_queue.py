"""Run the Transformer confirmation study and independently audit its receipts.

Use 'freeze' on a clean source revision, then 'run' with that freeze on the
verified two-GPU machine. 'audit' is CPU-only and never loads checkpoint code.
"""
from __future__ import annotations

from collections import defaultdict
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean
import subprocess
import sys
import time
import traceback

from scripts import overnight_cv as cv, overnight_stop as stop
from scripts import overnight_stats as stats
from scripts.overnight_dev import (ARCH, MENUS, ROOT, books, check, check_profiles, contexts,
                                   engine, parallel, read, row, save, sha)

SEEDS = (1, 2, 3)
FIXED = ("reuse6", "gp6", "grid6", "adaptive", "plan2", "probe10", "probe20",
         "random20", "lower20", "history2", "portfolio10", "ridge6x5")
FLEX = ("patience6", "patience2", "budget1", "tuned1", "probe3pat")
ITEMS = contexts(books.CONFIRMATION)
DEV = contexts(books.DEVELOPMENT)
SOURCES = (["scripts/overnight_"+m+".py" for m in
            ("dev", "cv", "stop", "policy", "learn", "fit", "stats", "queue", "text")]
           + ["scripts/"+m+".py" for m in ("scale_controls", "agent_train", "regret_estimators",
                                             "scale_kernel", "scale_text", "portfolio_text", "transfer_data")]
           + ["tdmodel/branching.py", "tdmodel/horizon_metrics.py", "tdmodel/trajectory_collect.py",
              "docs/overnight-search.md", "reports/regret-2026-12-29/predictor.json",
              "catalog/overnight-text-20261230/sources.json"])


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def contract(revision):
    return dict(source=revision, files={p: sha(p) for p in SOURCES}, development=DEV,
                confirmation=ITEMS, seeds=list(SEEDS), fixed=list(FIXED), flex=list(FLEX),
                price_per_device_s=stats.USD_PER_SECOND, margin=.005, one_sided_alpha=.0125,
                development_source="6490f06", candidate_names=list(cv.NAMES)+list(stop.NAMES))


def verify():
    p = ROOT/"freeze.json"
    frozen = read(p)
    check(contract(frozen["source"]) == frozen, "Source, corpus contract or design changed")
    return sha(p)


def freeze():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *SOURCES], check=True)
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *SOURCES],
                   check=True, stdout=subprocess.DEVNULL)
    save(ROOT/"freeze.json", contract(subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                              text=True).strip()))
    print(verify())


def files(folder):
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT/folder).rglob("*.json"))}


def gpu_id(c):
    i = books.CONFIRMATION.index(c["dataset"])
    return (i//2 + MENUS.index(c["menu"])+list(ARCH).index(c["architecture"])) % 2


def run_order(c, locked):
    names = list(locked["arms"][c["menu"]])
    random.Random(107+c["seed"]).shuffle(names)
    return names


def cheap_enough(cl, menu, dev, flexible=False):
    # Screen out high *measured* setup costs at the development stage only.
    # A matched fit is the proxy for a fresh deployment. Test scoring is not
    # available until all confirmation selections have been committed.
    idx = {c["key"]: receipts for c, receipts in dev}
    times = defaultdict(list)
    for r in cl["rows"]:
        if r["menu"] == menu:
            bank = idx[r["key"]]
            active = sum(s["elapsed_s"] if p == 100 else s["seconds"][p//5]
                         for p, s in zip(r["seen"], bank) if p)
            chosen = bank[r["choice"]]
            pct = r.get("pct", 100)
            times[r["policy"]].append(active + (chosen["elapsed_s"] if pct == 100
                                                else chosen["seconds"][pct//5]))
    relative = {k: fmean(v)/min(fmean(times[ref]) for ref in (("patience6",) if flexible else ("gp6", "reuse6")))
                for k, v in times.items()}
    eligible = [n for n in cl["ranking"][menu] if relative[n] <= .49]
    check(bool(eligible), "No affordable challenger")
    return dict(fractions=relative, winner=eligible[0])


def bank():
    data = []
    check_profiles()
    for c in DEV:
        expected = {k: engine.train._bytes_sha(v) for k, v in books.load_subset(c)[0].items()}
        rs = [read(ROOT/f"dev/{c['key']}/{i}.json") for i in range(12)]
        for i, r in enumerate(rs):
            check(r["row"] == row(c, i) and r["data_sha256"] == expected and r["status"] == "completed" and not
                  any("test" in k for k in r), "Development contamination")
        data.append((c, rs))
    check(len(files("dev")) == 576, "Incomplete bank")
    return data


def train_policies():
    path = ROOT/"selectors.json"
    if not path.exists():
        check(not (ROOT/"search").exists() and not (ROOT/"tests").exists(), "Already started")
        tick = time.time()
        dev = bank()
        cl, flex = cv.lock(dev), stop.lock(dev)
        screens = {m: cheap_enough(cl, m, dev) for m in MENUS}
        flex_screen = {m: cheap_enough(flex, m, dev, True) for m in MENUS}
        arms = {}
        for m in MENUS:
            arms[m] = list(dict.fromkeys((*FIXED, screens[m]["winner"], cl["winners"][m], cl["probe_winners"][m],
                                          *FLEX, flex["winners"][m], flex_screen[m]["winner"])))
        save(path, dict(binding=verify(), dev=files("dev"), profiles=files("profile"),
                        fixed=cl, flex=flex, screen=screens, flex_screen=flex_screen, arms=arms, started=tick, ended=time.time()))
    lock = checked_lock()
    print("Selectors frozen", sha(path), lock["arms"],
          {k:v["winner"] for k, v in lock["screen"].items()}, {k:v["winner"] for k, v in lock["flex_screen"].items()}, flush=True)


def checked_lock():
    lock = read(ROOT/"selectors.json")
    check(lock["binding"] == verify() and lock["dev"] == files("dev")
          and lock["profiles"] == files("profile"), "Changed lock")
    for k in ("fixed", "flex"):
        check(sorted(lock[k]["model"]["works"]) == sorted(books.DEVELOPMENT),
              "Work from outside training fold")
    return lock


def decide(name, c, peek, lock):
    if name in cv.NAMES:
        return cv.decide(name, c, peek, lock["fixed"]["model"]), 100
    return stop.decide(name, c, peek, lock["flex"]["model"])


def search(c, name, lock):
    """Time a fresh, isolated controller with no shared candidate cache."""
    stamp = time.time()
    tick = time.perf_counter()
    data = books.load_subset(c)[0]
    live, records, calls = {}, {}, []
    seen = [0]*12

    def peek(i, pct):
        check(type(i) is int and i in range(12) and type(pct) is int and pct % 5 == 0
              and seen[i] < pct <= 100, "Invalid promotion")
        if i not in live:
            live[i] = engine.Live(row(c, i), data)
        r = records[str(i)] = live[i].advance(pct)
        seen[i] = pct
        calls.append([i, pct])
        if pct == 100:
            live.pop(i).close()
        return {key: list(r[key]) for key in ("train", "validation")}

    try:
        choice, pct = decide(name, c, peek, lock)
    finally:
        for obj in live.values():
            obj.close()
        live.clear()
        engine.train._sync("cuda")
    seconds = time.perf_counter()-tick
    return dict(key=c["key"], name=name, choice=choice, pct=pct, seen=seen, calls=calls,
                receipts=records, search_s=seconds, search_targets=sum(r["targets"] for r in records.values()),
                search_eval=sum(r["eval_targets"] for r in records.values()), start=stamp, end=time.time())


def deploy(c, i, pct, repeat, keep=False):
    """Train again from scratch. Evaluation is never used for promotion."""
    stamp = time.time()
    tick = time.perf_counter()
    data = books.load_subset(c)[0]
    live = engine.Live(row(c, i, repeat), data)
    receipt = live.advance(pct)
    test = books.load_test(c["dataset"])
    loss = live.test_prefix(test, pct)
    engine.train._sync("cuda")
    model_file = None
    excluded = 0.
    if keep:
        # Archival checkpoint IO and exact reload checks are study overhead.
        begin = time.perf_counter()
        path = ROOT/"example.pt"
        if not path.exists():
            live.save(path)
        restored = engine.Live.restore(path, data)
        check(restored.test_prefix(test, pct) == loss and
              restored._checkpoint()["state_sha256"] == receipt["state_sha256"], "Checkpoint drift")
        restored.close()
        model_file = sha(path)
        excluded = time.perf_counter()-begin
    live.close()
    engine.train._sync("cuda")
    return dict(key=c["key"], choice=i, pct=pct, repeat=repeat, receipt=receipt, test_loss=loss,
                test_sha256=engine.train._bytes_sha(test), test_targets=((len(test)-1)//64)*64,
                deployment_s=time.perf_counter()-tick-excluded, archive_s=excluded, checkpoint=model_file,
                start=stamp, end=time.time())


def search_file(c, name):
    return ROOT/f"search/{c['key']}/{name}.json"


def test_file(c, i, pct, rep):
    return ROOT/f"tests/{c['key']}/{i}-{pct}-{rep}.json"


def tasks(c, seal):
    return sorted({(j, p, n) for j, p in seal["choices"][c["key"]].values() for n in SEEDS})


def kept(c, seal):
    return (*seal["choices"][c["key"]]["reuse6"], SEEDS[0]) if c == ITEMS[0] else None


def worker(phase, gpu):
    lock = checked_lock()
    selector = sha(ROOT/"selectors.json")
    if phase == "tests":
        seal = read(ROOT/"sealed.json")
        check(seal["selectors"] == selector and seal["search"] == files("search"), "Unsealed tests")
    else:
        check(phase == "search" and not (ROOT/"tests").exists(), "Phase mismatch")
    jobs = [c for c in ITEMS if gpu_id(c) == gpu]
    random.Random(1439+gpu).shuffle(jobs)
    # First-time CUDA initialization and library warmup are overhead for
    # the study. All fresh model construction and graph captures are charged.
    engine.preflight(row(jobs[0], 0))
    for c in jobs:
        todo = run_order(c, lock) if phase == "search" else tasks(c, seal)
        if phase == "tests":
            random.Random(c["seed"]+17).shuffle(todo)
        for k in todo:
            search_phase = phase == "search"
            p = search_file(c, k) if search_phase else test_file(c, *k)
            if p.exists():
                check(read(p)["selectors"] == selector, "Partial run from another lock")
                continue
            out = search(c, k, lock) if search_phase else deploy(c, *k, keep=(k == kept(c, seal)))
            save(p, dict(out, gpu=gpu, selectors=selector))
            print(phase, gpu, c["key"], k, time.time(), round(out["end"]-out["start"], 3), flush=True)


def validate_fit(c, i, pct, r, repeat=0):
    cfg = row(c, i, repeat)
    steps = cfg["steps"]*pct//100
    size = 1+pct//5
    check(r["row"] == cfg and r["updates"] == steps and r["targets"] == steps*64*cfg["batch"]
          and r["grid"] == [j*cfg["steps"]//20 for j in range(size)]
          and r["status"] == ("completed" if pct == 100 else "paused")
          and r["eval_targets"] == 2*size*128*64 and len(r["telemetry"]) == size-1
          and r["parameters"] == engine.parameters(c["architecture"], c["width"], c["depth"])
          and r["runtime"]["backend"] == "cuda" and r["runtime"]["gpu"] == str(gpu_id(c))
          and all(len(r[k]) == size and all(0 < v < math.inf for v in r[k])
                  for k in ("train", "validation", "seconds"))
          and (len(r["state_sha256"]) == 64 if pct == 100 else r["state_sha256"] is None)
          and r["elapsed_s"] >= r["seconds"][-1] >= r["setup_s"] > 0, "Invalid training receipt")


def verify_choice(c, name, s, lock, selector):
    seen = [0]*12
    calls = []
    def peek(i, pct):
        check(seen[i] < pct <= s["seen"][i] and pct % 5 == 0, "Unpaid observation")
        seen[i] = pct
        calls.append([i, pct])
        return {k: s["receipts"][str(i)][k][:1+pct//5] for k in ("train", "validation")}
    choice, pct = decide(name, c, peek, lock)
    check(s["key"] == c["key"] and s["name"] == name and s["selectors"] == selector
          and s["gpu"] == gpu_id(c) and s["choice"] == choice and s["pct"] == pct
          and s["calls"] == calls and s["seen"] == seen and 0 < s["search_s"] < math.inf
          and (name == "budget1" or pct <= seen[choice])
          and s["start"] >= lock["ended"] and set(s["receipts"]) == {str(i) for i, v in enumerate(seen) if v},
          "Search decision mismatch")
    if name in cv.NAMES:
        check(pct == 100 and sum(seen) in ((200, 600) if name == "adaptive" else (cv.LIMITS[name],)),
              "Invalid fixed-horizon budget")
    else:
        check(sum(seen) <= stop.LIMITS[name], "Stop budget exceeded")
    rs = s["receipts"]
    for i, r in rs.items():
        validate_fit(c, int(i), seen[int(i)], r)
    check(sum(r["targets"] for r in rs.values()) == s["search_targets"]
          and sum(r["eval_targets"] for r in rs.values()) == s["search_eval"]
          and sum(r["elapsed_s"] for r in rs.values()) <= s["search_s"]+.001,
          "Uncharged search work")
    return [choice, pct]


def decisions(lock):
    selector = sha(ROOT/"selectors.json")
    choices = {}
    for c in ITEMS:
        chosen, curves = {}, {}
        data = books.load_subset(c)[0]
        hashes = {k: engine.train._bytes_sha(v) for k, v in data.items()}
        prev = -1.
        for name in run_order(c, lock):
            s = read(search_file(c, name))
            chosen[name] = verify_choice(c, name, s, lock, selector)
            check(s["start"] >= prev, "Overlapping search timers")
            prev = s["end"]
            for i, r in s["receipts"].items():
                check(r["data_sha256"] == hashes, "Wrong search split")
                for j in range(len(r["train"])):
                    key = (i, j)
                    point = (r["train"][j], r["validation"][j])
                    check(curves.setdefault(key, point) == point, "Shared prefix differed")
                if r["state_sha256"]:
                    check(curves.setdefault(i, r["state_sha256"]) == r["state_sha256"], "Shared state differed")
        choices[c["key"]] = chosen
    disk = files("search")
    check(len(disk) == sum(map(len, choices.values())), "Unexpected searches")
    return dict(binding=verify(), selectors=selector, choices=choices, search=disk)


def seal_choices():
    lock = checked_lock()
    p = ROOT/"sealed.json"
    record = decisions(lock)
    if p.exists():
        check(read(p) == dict(record, time=read(p)["time"]), "Choices changed")
    else:
        check(not (ROOT/"tests").exists(), "Early test access")
        save(p, dict(record, time=time.time()))
    print("Sealed", sha(p), len(record["search"]), sum(len(tasks(c, record)) for c in ITEMS), flush=True)


def results():
    lock = checked_lock()
    seal = read(ROOT/"sealed.json")
    check(seal == dict(decisions(lock), time=seal["time"]), "Broken choice seal")
    ledger, n = [], 0
    for c in ITEMS:
        key = c["key"]
        data = books.load_subset(c)[0]
        hashes = {k: engine.train._bytes_sha(v) for k, v in data.items()}
        test = books.load_test(c["dataset"])
        digest = engine.train._bytes_sha(test)
        by_recipe = defaultdict(list)
        for i, pct, rep in tasks(c, seal):
            t = read(test_file(c, i, pct, rep))
            n += 1
            r = t["receipt"]
            validate_fit(c, i, pct, r, rep)
            check((t["choice"], t["pct"], t["repeat"]) == (i, pct, rep) and
                  t["gpu"] == gpu_id(c) and t["selectors"] == seal["selectors"] and t["key"] == key
                  and t["test_sha256"] == digest and t["test_targets"] == (len(test)-1)//64*64
                  and r["data_sha256"] == hashes and 0 < t["test_loss"] < math.inf
                  and t["start"] >= seal["time"] and t["deployment_s"] >= r["elapsed_s"]
                  and t["checkpoint"] == (sha(ROOT/"example.pt") if (i, pct, rep) == kept(c, seal) else None),
                  "Invalid fresh evaluation")
            by_recipe[i, pct].append(t)
        for name, (i, pct) in seal["choices"][key].items():
            s = read(search_file(c, name))
            trials = by_recipe[i, pct]
            check(len(trials) == len(SEEDS), "Missing fresh fits")
            ledger.append(dict(key=key, name=name, menu=c["menu"], architecture=c["architecture"],
                               dataset=c["dataset"], train_bytes=c["train_bytes"], seed=c["seed"],
                               choice=i, pct=pct, **c["configs"][i], paid=sum(s["seen"]),
                               search_s=s["search_s"], search_targets=s["search_targets"],
                               search_eval=s["search_eval"], deployment_s=fmean(t["deployment_s"] for t in trials),
                               deployment_targets=trials[0]["receipt"]["targets"],
                               deployment_eval=trials[0]["receipt"]["eval_targets"]+trials[0]["test_targets"],
                               test_loss=fmean(t["test_loss"] for t in trials),
                               losses=[t["test_loss"] for t in trials]))
    check(len(files("tests")) == n, "Unexpected test runs")
    return ledger


def audit():
    bank()
    ledger = results()
    v = dict(sealed=sha(ROOT/"sealed.json"), ledger=fingerprint(sorted(ledger, key=lambda r:(r["key"],r["name"]))),
             tests=files("tests"), checkpoint=sha(ROOT/"example.pt"), searches=len(ledger))
    save(ROOT/"verified.json", v)
    print("Verified", len(ledger), "searches and", len(v["tests"]), "fresh deployments", v["ledger"], flush=True)
    return ledger


def run():
    with (ROOT/"controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify()
        train_policies()
        if not (ROOT/"sealed.json").exists():
            parallel("scripts.overnight_queue", "search")
        seal_choices()
        if not (ROOT/"verified.json").exists():
            parallel("scripts.overnight_queue", "tests")
        audit()


if __name__ == "__main__":
    command = sys.argv[1]
    if command in ("search", "tests"):
        worker(command, int(sys.argv[2]))
    elif command == "freeze":
        freeze()
    elif command == "audit":
        audit()
    elif command == "run":
        try:
            run()
        except Exception:
            save(ROOT/f"attempts/{time.time_ns()}.json", dict(when=time.time(), error=traceback.format_exc()))
            raise
    else:
        raise ValueError(command)
