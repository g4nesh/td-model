"""Prospective optimizer transfer with direct, in-memory checkpoint deployment."""
import fcntl
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

from scripts import overnight_queue as q, retained_policy as policy, retained_stats as stats
from scripts.overnight_dev import check, read, sha, save, engine, parallel

ROOT = Path("runs/retained-2026-12-30")
SELECTORS = "cba3b06ec4b909422370836c9c41e1c8c2f1b34bd11ef393a7d158da0b1eef52"
SOURCES = ["scripts/retained_"+name+".py" for name in ("policy", "stats", "queue")] + [
    "scripts/overnight_queue.py", "docs/retained-checkpoint.md"]
WIDTH, DEPTH = 512, 8


def cases():
    out = []
    for j, work in enumerate(q.books.CONFIRMATION):
        for r in range(3):
            c = q.contexts([work])[3]
            check(c["architecture"] == "swiglu" and c["menu"] == "optimizer", "Changed design")
            names = list(policy.NAMES)
            seed = 910000 + j*100 + r
            random.Random(seed).shuffle(names)
            out.append(dict(c, width=WIDTH, depth=DEPTH, rep=r, seed=seed,
                            key=f"{work}-retained-{r}", gpu=(j+r)%2, order=names))
    random.Random(3991).shuffle(out)
    return out


def contract(source):
    return dict(source=source, files={p:sha(p) for p in SOURCES}, selectors=SELECTORS, primary="probe3pat",
                references=["patience6","wide6"], cases=cases(), base=q.verify(), repeats=3)


def freeze():
    subprocess.run(["git","diff","--exit-code","HEAD","--",*SOURCES], check=True)
    subprocess.run(["git","ls-files","--error-unmatch","--",*SOURCES], check=True, stdout=subprocess.DEVNULL)
    rev = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    save(ROOT/"freeze.json", contract(rev))
    print(sha(ROOT/"freeze.json"))


def settings():
    f = read(ROOT/"freeze.json")
    check(contract(f["source"]) == f and sha(q.ROOT/"selectors.json") == SELECTORS, "Drift")
    return q.checked_lock()["flex"]["model"]


def fixture(g, opt):
    c = cases()[0]
    return dict(q.row(c, 0), optimizer=opt, wd=.0001 if opt=="adam" else .075)


def profiles():
    for opt in ("adam", "adamw"):
        states = set()
        for g in (0, 1):
            p = read(ROOT/f"profile/{g}-{opt}.json")
            check(p["config"] == fixture(g, opt) and p["status"] == "passed" and
                  p["runtime"]["gpu"] == str(g) and p["parameters"] == engine.parameters("swiglu", WIDTH, DEPTH),
                  "Preflight mismatch")
            states.add(p["state_sha256"])
        check(len(states) == 1, "Preflight disagreed between cards")


def paths(c, name):
    return tuple(ROOT/f"{kind}/{c['key']}/{name}.json" for kind in ("picks", "scores"))


def run_one(c, name, model, device="cuda"):
    """Buy in 5% increments, even if the controller requests two at once.

    Keep a model-only snapshot of the best observed point on the GPU.
    No optimizer rewind is needed since this point is only ever evaluated.
    """
    pick, score = paths(c, name)
    start = time.time()
    tick = time.perf_counter()
    data = q.books.load_subset(c)[0]
    live, receipts, calls, paid = {}, {}, [], [0]*12
    best, weights = (math.inf, -1, -1), None

    def peek(i, pct):
        nonlocal best, weights
        check(type(i) is int and 0 <= i < 12 and type(pct) is int and pct % 5 == 0
              and paid[i] < pct <= 100, "Invalid purchase")
        if i not in live:
            live[i] = engine.Live(q.row(c, i), data, device)
        candidate = live[i]
        for j in range(paid[i]+5, pct+1, 5):
            rec = receipts[str(i)] = candidate.advance(j)
            point = (rec["validation"][-1], i, j)
            if point < best:
                best = point
                weights = {k: v.detach().clone() for k, v in candidate.model.state_dict().items()}
        paid[i] = pct
        calls.append([i, pct])
        return {k:list(rec[k]) for k in ("train","validation")}

    try:
        i, pct = policy.decide(name, c, peek, model)
        check(best[1:] == (i, pct), "Selected a different point")
        winner = live[i]
        winner.model.load_state_dict(weights)
        # Only restore the inference weights. The trainer step and optimizer
        # stay untouched. Score in a separate, inference-only view.
        v = winner._score(winner.probes).view(2, engine.PROBES).mean(1)/engine.CONTEXT
        check(v.tolist()[1] == best[0], "Restored validation drift")
        digest = engine.kernel._digest(winner.model.state_dict())
        lock = dict(binding=sha(ROOT/"freeze.json"), key=c["key"], name=name, choice=i, pct=pct,
                    validation=best[0], weights=digest, calls=calls, paid=paid, receipts=receipts,
                    start=start, locked=time.time())
        save(pick, lock)
        test = q.books.load_test(c["dataset"])
        view = Inference(winner, pct)
        loss = view.test_prefix(test, pct)
        test_sha = engine.train._bytes_sha(test)
        del view, weights
    finally:
        for obj in live.values():
            obj.close()
        engine.train._sync(device)
    elapsed = time.perf_counter()-tick
    save(score, dict(pick=sha(pick), loss=loss, test_sha=test_sha, seconds=elapsed, end=time.time()))
    print(c["gpu"], c["key"], name, sum(paid), round(elapsed, 4), time.time(), flush=True)


class Inference:
    """Expose the selected checkpoint to the same scorer with no training API."""
    _score = engine.Live._score
    test_prefix = engine.Live.test_prefix

    def __init__(self, winner, pct):
        self.model, self.device = winner.model, winner.device
        self.hashes, self.row = winner.hashes, winner.row
        self.step = self.row["steps"]*pct//100
        self.closed = False


def checked(c, name, model, hashes, digest, test_targets, shared):
    pick, score = paths(c, name)
    r, v = read(pick), read(score)
    check(r["binding"] == sha(ROOT/"freeze.json") and r["key"] == c["key"] and r["name"] == name
          and v["pick"] == sha(pick) and v["test_sha"] == digest and 0 < v["loss"] < math.inf
          and r["start"] <= r["locked"] <= v["end"] and abs(v["end"]-r["start"]-v["seconds"]) < 1
          and 0 < v["seconds"] < math.inf and len(r["weights"]) == 64, "Invalid pick or score")
    seen, calls = [0]*12, []
    def peek(i, pct):
        check(seen[i] < pct <= r["paid"][i], "Unpaid prefix")
        seen[i] = pct
        calls.append([i, pct])
        return {k:r["receipts"][str(i)][k][:1+pct//5] for k in ("train", "validation")}

    i, pct = policy.decide(name, c, peek, model)
    check((i, pct) == (r["choice"], r["pct"]) and calls == r["calls"] and seen == r["paid"]
          and set(r["receipts"]) == {str(j) for j,p in enumerate(seen) if p}, "Changed selection")
    best = (math.inf, -1, -1)
    rows = r["receipts"]
    for key, rec in rows.items():
        j = int(key)
        p = seen[j]
        n = 1+p//5
        check(rec["row"] == q.row(c, j) and rec["grid"] == [80*k for k in range(n)]
              and rec["updates"] == 16*p and rec["targets"] == 32768*p
              and rec["eval_targets"] == 16384*n and rec["data_sha256"] == hashes
              and rec["parameters"] == engine.parameters("swiglu", WIDTH, DEPTH)
              and rec["status"] == ("completed" if p == 100 else "paused")
              and rec["runtime"]["gpu"] == str(c["gpu"]) and rec["runtime"]["backend"] == "cuda"
              and len(rec["telemetry"]) == n-1 and rec["elapsed_s"] >= rec["seconds"][-1] > 0
              and all(len(rec[k]) == n and all(0 < x < math.inf for x in rec[k])
                      for k in ("train","validation","seconds")), "Invalid receipt")
        for k, value in enumerate(rec["validation"]):
            item = (value, rec["train"][k])
            check(shared.setdefault((j, k), item) == item, "Training drift")
            if k:
                best = min(best, (value, j, 5*k))
    obj = (r["weights"],v["loss"])
    check(shared.setdefault(("model", i, pct), obj) == obj and best == (r["validation"], i, pct)
          and sum(t["elapsed_s"] for t in rows.values()) <= v["seconds"]+.001, "Best state or time mismatch")
    return dict(dataset=c["dataset"], seed=c["seed"], name=name, seconds=v["seconds"],
                targets=sum(seen)*32768, eval_targets=sum(t["eval_targets"] for t in rows.values())+
                16384+test_targets, test_loss=v["loss"], choice=i, pct=pct)


def audit():
    model = settings()
    profiles()
    rows, files = [], {}
    for c in cases():
        hashes = {k:engine.train._bytes_sha(v) for k,v in q.books.load_subset(c)[0].items()}
        test = q.books.load_test(c["dataset"])
        digest = engine.train._bytes_sha(test)
        shared = {}
        for name in c["order"]:
            rows.append(checked(c,name,model,hashes,digest,64*((len(test)-1)//64),shared))
            for f in paths(c,name):
                files[str(f.relative_to(ROOT))] = sha(f)
    check(len(files) == sum(len(list((ROOT/k).glob("*/*.json"))) for k in ("picks","scores")),
          "Unexpected receipts")
    save(ROOT/"sealed.json", dict(files=files, freeze=sha(ROOT/"freeze.json")))
    save(ROOT/"verified.json", dict(sealed=sha(ROOT/"sealed.json"), ledger=q.fingerprint(rows)))
    print("Verified",len(rows),sha(ROOT/"verified.json"),flush=True)
    return rows


def worker(phase, g):
    model = settings()
    if phase == "profile":
        for opt in ("adam","adamw"):
            p = ROOT/f"profile/{g}-{opt}.json"
            if not p.exists():
                f = fixture(g,opt)
                save(p,dict(engine.preflight(f),config=f))
        return
    profiles()
    engine.preflight(fixture(g,"adamw"))
    for c in cases():
        if c["gpu"] != g:
            continue
        for name in c["order"]:
            pick, score = paths(c,name)
            if score.exists():
                continue
            if pick.exists():
                # Preserve a crash before test and charge its work separately.
                to = ROOT/f"attempts/{time.time_ns()}-{pick.stem}.json"
                to.parent.mkdir(exist_ok=True)
                pick.rename(to)
            run_one(c,name,model)


def run():
    with (ROOT/"controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings()
        check(read(q.ROOT/"verified.json")["sealed"] == sha(q.ROOT/"sealed.json"), "Main study pending")
        parallel("scripts.retained_queue","profile")
        profiles()
        parallel("scripts.retained_queue","measure")
        audit()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("profile","measure"):
        worker(cmd,int(sys.argv[2]))
    elif cmd == "freeze":
        freeze()
    elif cmd == "audit":
        audit()
    elif cmd == "run":
        try:
            run()
        except Exception:
            save(ROOT/f"attempts/{time.time_ns()}.json",dict(when=time.time(),error=traceback.format_exc()))
            raise
    else:
        raise ValueError(cmd)
