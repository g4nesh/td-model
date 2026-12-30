"""Reconstruct the four frozen Transformer search claims from a completed run.

Run with Python 3.9+ from the repository root. No GPU, NumPy, model loading,
training code, policy imports or generated tables are needed. The freeze is
pinned here independently. The checked-in corpus catalog supplies split hashes
and test lengths. Receipt validation treats the recorded losses as measurements.
It checks purchases, selection and costs without refitting the controllers.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean, stdev

ROOT = Path("runs/overnight-2026-12-30")
FREEZE_SHA = "76aa4f97d9614604518440fe6bdc11db823de3df9d198047c1e644a3128a0ffd"
CATALOG = "catalog/overnight-text-20261230/sources.json"
MENUS = ("rate", "optimizer")
ARCHS = ("gelu", "swiglu")
REFS = {"fixed": ("reuse6", "gp6"), "flex": ("reuse6", "gp6", "patience6")}
# One-sided 98.75% across four claims and ordinary two-sided 95%, both df=23.
CRITICAL, T95 = 2.397875064657099, 2.06865761


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def _number(text):
    x = float(text)
    require(math.isfinite(x), "Nonfinite JSON number")
    return x


def _load(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_float=_number, parse_constant=_number)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _catalog(freeze):
    raw = (Path(__file__).resolve().parents[1]/CATALOG).read_bytes()
    require(_sha(raw) == freeze["files"][CATALOG], "Changed corpus catalog")
    return {d["dataset"]: d for d in _load(raw)["datasets"]}


def _manifest(root, name, hashes):
    """Read only expected working-tree members and require a complete manifest."""
    members = {}
    for path in (root/name).rglob("*"):
        require(not path.is_symlink(), f"Linked receipt in {name}")
        if path.is_file():
            members[path.relative_to(root).as_posix()] = path
    require(set(members) == set(hashes), f"Missing or extra {name} files")

    def read(key):
        require(key in members, f"Unregistered or duplicate receipt {key}")
        raw = members.pop(key).read_bytes()
        require(_sha(raw) == hashes[key], f"Changed receipt {key}")
        return _load(raw)

    return read, members


def _fit(c, r, i, pct, gpu, book, rep=0):
    """Compute train and probe counts from the schedule, not policy totals."""
    key = c["key"]
    config = {k: c[k] for k in ("dataset", "architecture", "width", "depth", "steps", "train_bytes")}
    config.update(c["configs"][i], seed=c["seed"]+rep, run_id=f"{key}-{i}-{rep}")
    hashes = {"train": book["prefix_sha256"][str(c["train_bytes"])],
              "validation": book["split_files"]["validation"]["sha256"]}
    require(r["row"] == config and r["data_sha256"] == hashes and
            r["runtime"]["gpu"] == str(gpu) and r["runtime"]["backend"] == "cuda",
            f"Wrong fit, seed, data or device for {config['run_id']}")
    steps = c["steps"]*pct//100
    grid = list(range(0, steps+1, c["steps"]//20))
    train, probes = steps*config["batch"]*64, len(grid)*2*128*64
    require(r["updates"] == steps and r["targets"] == train and r["eval_targets"] == probes
            and r["grid"] == grid and [v["step"] for v in r["telemetry"]] == grid[1:]
            and r["status"] == ("completed" if pct == 100 else "paused")
            and all(len(r[k]) == len(grid) and min(r[k]) > 0 for k in ("train", "validation", "seconds"))
            and r["elapsed_s"] >= r["seconds"][-1] >= r["seconds"][0] >= r["setup_s"] > 0
            and all(a < b for a, b in zip(r["seconds"], r["seconds"][1:]))
            and (len(r["state_sha256"]) == 64 if pct == 100 else r["state_sha256"] is None),
            f"Invalid trajectory or cost for {config['run_id']}")
    return train, probes


def _purchases(row):
    paid = [0]*12
    for i, pct in row["calls"]:
        require(type(i) is int and i in range(12) and type(pct) is int
                and paid[i] < pct <= 100 and pct % 5 == 0, "Invalid or repeated purchase")
        paid[i] = pct
    require(paid == row["seen"], "Calls and billed prefixes disagree")
    return paid


def _development(root, plan, lock, books):
    profile, unused = _manifest(root, "profile", lock["profiles"])
    for arch in ARCHS:
        for opt in ("adam", "adamw"):
            states = set()
            for gpu in (0, 1):
                p = profile(f"profile/{gpu}-{arch}-{opt}.json")
                require(p["status"] == "passed" and p["runtime"]["gpu"] == str(gpu)
                        and p["config"]["architecture"] == arch and p["config"]["optimizer"] == opt,
                        "Invalid device profile")
                states.add(p["state_sha256"])
            require(len(states) == 1, "Profile state mismatch between devices")
    require(not unused, "Extra profiles")
    read, unused = _manifest(root, "dev", lock["dev"])
    bank = {}
    for c in plan["development"]:
        key, book = c["key"], books[c["dataset"]]
        gpu = (MENUS.index(c["menu"])+list(books).index(c["dataset"])) % 2
        bank[key] = [read(f"dev/{key}/{i}.json") for i in range(12)]
        for i, r in enumerate(bank[key]):
            require(not any("test" in k for k in r), "Test outcome in development")
            _fit(c, r, i, 100, gpu, book)
    require(not unused and len(bank) == 48, "Incomplete development bank")
    return bank


def _price(fit, pct):
    return fit["elapsed_s"] if pct == 100 else fit["seconds"][pct//5]


def _screen(plan, lock, bank, family):
    """Independently rank the logged out-of-fold calls and apply the 49% screen."""
    fixed = family == "fixed"
    methods = plan["candidate_names"]
    boundary = methods.index("patience6")
    methods = methods[:boundary] if fixed else methods[boundary:]
    block = lock[family]
    screens = lock["screen" if fixed else "flex_screen"]
    contexts = {c["key"]: c for c in plan["development"]}
    works = {c["dataset"] for c in contexts.values()}
    require(set(block["model"]["works"]) == works and
            block["folds"] == {w: sorted(works-{w}) for w in works}, "Wrong training fold")
    rows = {(r["key"], r["policy"]): r for r in block["rows"]}
    require(len(rows) == len(block["rows"]) == len(methods)*len(contexts), "Incomplete selector replay")
    for menu in MENUS:
        times, scores = {}, {}
        for name in methods:
            costs = []
            paid, losses, regrets = defaultdict(list), defaultdict(list), defaultdict(list)
            for key, c in contexts.items():
                if c["menu"] != menu:
                    continue
                r, runs, work = rows[key, name], bank[key], c["dataset"]
                seen = _purchases(r)
                i, p = r["choice"], r.get("pct", 100)
                require(r["fold"] == work == r["dataset"] and r["menu"] == menu
                        and (not fixed or p == 100) and (name == "budget1" or p <= seen[i]),
                        "Invalid held-out choice")
                loss = runs[i]["validation"][p//5]
                best = min(v["validation"][-1] if fixed else min(v["validation"][1:]) for v in runs)
                require(r["validation"] == loss and r["oracle"] == best, "Wrong selector outcome")
                losses[work].append(loss)
                regrets[work].append(loss-best)
                paid[work].append((sum(seen)+(0 if fixed else p))/100)
                active = sum(_price(fit, pct) for fit, pct in zip(runs, seen) if pct)
                costs.append(active + _price(runs[i], p))
            times[name] = fmean(costs)
            score = (fmean(map(fmean, losses.values())) +
                     .5*stdev(map(fmean, regrets.values()))/math.sqrt(len(works)))
            scores[name] = score, fmean(map(fmean, paid.values())), name
        controls = {"adaptive", "grid6", "gp6", "reuse6"} if fixed else {"patience6"}
        ranking = sorted(set(methods)-controls, key=scores.get)
        reference = min(times[n] for n in REFS["fixed"]) if fixed else times["patience6"]
        ratios = {name: t/reference for name, t in times.items()}
        eligible = [n for n in ranking if ratios[n] <= .49]
        require(ranking == block["ranking"][menu] and ranking[0] == block["winners"][menu]
                and eligible and eligible[0] == screens[menu]["winner"]
                and all(math.isclose(v, screens[menu]["fractions"][n], rel_tol=1e-12)
                        for n, v in ratios.items()), f"Changed {menu} {family} screen")
    return set(methods)


def _search(c, s, name, selected, fixed, gpu, book, prefixes):
    seen = _purchases(s)
    ids = {j for j, pct in enumerate(seen) if pct}
    receipts = s["receipts"]
    require(set(receipts) == set(map(str, ids)), "Missing or unpaid fit")
    counts = []
    for j in ids:
        r = receipts[str(j)]
        counts.append(_fit(c, r, j, seen[j], gpu, book))
        for k, point in enumerate(zip(r["train"], r["validation"])):
            require(prefixes.setdefault((j, k), point) == point, "Different shared prefixes")
        if seen[j] == 100:
            require(prefixes.setdefault(j, r["state_sha256"]) == r["state_sha256"], "Different final states")
    train = sum(t for t, _ in counts)
    require(s["search_targets"] == train and s["search_eval"] == sum(e for _, e in counts)
            and s["search_s"] > 0 and s["search_s"]+.001 >= sum(r["elapsed_s"] for r in receipts.values()),
            "Incorrect search cost")
    require([s["choice"], s["pct"]] == selected, "Search and seal disagree")
    if name in ("reuse6", "gp6", "grid6"):
        require(len(ids) == 6 and sum(seen) == 600, "Invalid six-fit comparator")
    if name in ("reuse6", "patience6"):
        start = int(c["steps"]*32*64 < 32*c["train_bytes"])
        require(ids == {start+j for j in (0, 1, 4, 5, 8, 9)}, "Wrong reuse pool")
    if name == "patience6":
        for r in receipts.values():
            v = r["validation"][1:]
            # A stop is due once neither of the last two observations
            # improves upon the best previous deployable checkpoint.
            first = next((n for n in range(3, len(v)+1) if min(v[n-2:n]) >= min(v[:n-2])), 20)
            require(len(v) == first, "Invalid patience stop")
    if name == "budget1":
        require(not ids, "Search work in zero-search rule")
    else:
        options = [(v, j, k*5) for j in ids for k, v in enumerate(receipts[str(j)]["validation"])
                   if (k == 20 if fixed else k > 0)]
        require(options and list(min(options)[1:]) == selected, "Unobserved or inferior choice")
    return train


def _context(c, choices, lock, sealed, selector, search, deploy, checkpoint, gpu, book, fixed, timers):
    key = c["key"]
    trials, prefixes = defaultdict(list), {}
    test = book["split_files"]["test"]
    for i, p in sorted(set(map(tuple, choices.values()))):
        require(type(i) is int and i in range(12) and type(p) is int and p in range(5, 101, 5),
                "Invalid selected recipe or horizon")
        for rep in (1, 2, 3):
            t = deploy(f"tests/{key}/{i}-{p}-{rep}.json")
            require((t["key"], t["choice"], t["pct"], t["repeat"], t["gpu"], t["selectors"])
                    == (key, i, p, rep, gpu, selector) and sealed <= t["start"] < t["end"]
                    and t["deployment_s"] >= t["receipt"]["elapsed_s"] and t["test_loss"] > 0
                    and t["test_targets"] == (test["bytes"]-1)//64*64 and t["test_sha256"] == test["sha256"]
                    and t["checkpoint"] == (checkpoint if rep == 1 and choices["reuse6"] == [i, p] else None),
                    "Invalid deployment, test fold or checkpoint")
            timers[gpu].append((t["start"], t["end"]))
            _fit(c, t["receipt"], i, p, gpu, book, rep)
            trials[i, p].append(t)
    order = lock["arms"][c["menu"]].copy()
    random.Random(107+c["seed"]).shuffle(order)
    prior = lock["ended"]
    for name in order:
        s = search(f"search/{key}/{name}.json")
        require((s["key"], s["name"], s["gpu"], s["selectors"]) == (key, name, gpu, selector)
                and prior <= s["start"] < s["end"] <= sealed, "Wrong timing or binding")
        prior = s["end"]
        timers[gpu].append((s["start"], s["end"]))
        train = _search(c, s, name, choices[name], name in fixed, gpu, book, prefixes)
        i, pct = choices[name]
        group = trials[i, pct]
        receipt = group[0]["receipt"]
        losses = [t["test_loss"] for t in group]
        # Reassemble the canonical ledger to check its SHA-256 digest.
        yield dict(key=key, name=name, menu=c["menu"], dataset=c["dataset"], architecture=c["architecture"],
                   seed=c["seed"], train_bytes=c["train_bytes"], choice=i, pct=pct, **c["configs"][i],
                   paid=sum(s["seen"]), search_s=s["search_s"], search_targets=train, search_eval=s["search_eval"],
                   deployment_s=fmean(t["deployment_s"] for t in group), deployment_targets=receipt["targets"],
                   deployment_eval=receipt["eval_targets"]+group[0]["test_targets"], test_loss=fmean(losses),
                   losses=losses)


def _ledger(root, plan, lock, seal, verified):
    books = _catalog(plan)
    bank = _development(root, plan, lock, books)
    fixed = _screen(plan, lock, bank, "fixed")
    _screen(plan, lock, bank, "flex")
    for menu, arms in lock["arms"].items():
        expected = set(plan["fixed"] + plan["flex"] + [lock["screen"][menu]["winner"],
                       lock["flex_screen"][menu]["winner"], lock["fixed"]["winners"][menu],
                       lock["fixed"]["probe_winners"][menu], lock["flex"]["winners"][menu]])
        require(len(arms) == len(expected) and set(arms) == expected, "Changed search arms")
    search, searches = _manifest(root, "search", seal["search"])
    deploy, tests = _manifest(root, "tests", verified["tests"])
    require({c["key"] for c in plan["confirmation"]} == set(seal["choices"]), "Missing sealed context")
    timers, rows = defaultdict(list), []
    works = [w for w in books if books[w]["partition"] == "confirmation"]
    for j, c in enumerate(plan["confirmation"]):
        menu = c["menu"]
        choices = seal["choices"][c["key"]]
        require(set(choices) == set(lock["arms"][menu]), "Missing or additional decision")
        gpu = (works.index(c["dataset"])//2 + MENUS.index(menu) + ARCHS.index(c["architecture"])) % 2
        rows.extend(_context(c, choices, lock, seal["time"], seal["selectors"], search, deploy,
                             verified["checkpoint"] if j == 0 else None, gpu, books[c["dataset"]], fixed, timers))
    require(not tests and not searches and len(rows) == verified["searches"], "Extra or missing outcomes")
    for slots in timers.values():
        slots.sort()
        require(all(end <= start for (_, end), (start, _) in zip(slots, slots[1:])), "Overlapping GPU work")
    rows.sort(key=lambda r: (r["key"], r["name"]))
    digest = _sha(json.dumps(rows, sort_keys=True, allow_nan=False).encode())
    require(digest == verified["ledger"], "Reconstructed ledger digest differs")
    return rows


def _interval(xs):
    mean = fmean(xs)
    # Direct sample variance of work-level paired differences.
    se = math.sqrt(math.fsum((x-mean)**2 for x in xs)/(24*23))
    return mean, [mean-T95*se, mean+T95*se], mean+CRITICAL*se


def _works(records):
    grouped = defaultdict(list)
    for r in records:
        grouped[r["dataset"]].append(r)
    require(len(grouped) == 24 and all(sorted(r["architecture"] for r in v) == list(ARCHS)
                                       for v in grouped.values()), "Expected 24 paired works")
    return {w: (fmean(r["test_loss"] for r in pair),
                fmean(r["search_s"] for r in pair)+fmean(r["deployment_s"] for r in pair),
                fmean(r["search_targets"]+r["deployment_targets"] for r in pair))
            for w, pair in grouped.items()}


def _compare(candidate, baseline):
    require(candidate.keys() == baseline.keys(), "Unmatched works")
    deltas = [c[0]-baseline[w][0] for w, c in candidate.items()]
    mean, ci, upper = _interval(deltas)
    out = dict(test_delta=mean, test_ci95=ci, family_test_upper=upper,
               wins=sum(x < 0 for x in deltas), ties=deltas.count(0), losses=sum(x > 0 for x in deltas),
               family_zero_margin=upper <= 0, family_pass=upper < .005)
    for j, label in enumerate(("seconds", "targets"), 1):
        # The ratio compares sums. The gate uses a paired difference, not
        # a confidence interval on individual work-level ratios.
        ratio = math.fsum(x[j] for x in candidate.values()) / math.fsum(y[j] for y in baseline.values())
        differences = [c[j]-.5*baseline[w][j] for w, c in candidate.items()]
        delta, ci, upper = _interval(differences)
        out[label+"_ratio"] = ratio
        out[label+"_saving"] = 1-ratio
        out[label+"_half_delta"] = delta
        out[label+"_half_ci95"] = ci
        out["family_"+label+"_upper"] = upper
        out["family_pass"] &= upper <= 0
    return out


def _claims(rows, lock):
    panels = defaultdict(list)
    for r in rows:
        panels[r["menu"], r["name"]].append(r)
    result = {m: {} for m in MENUS}
    for menu in MENUS:
        for family, refs in REFS.items():
            name = lock["screen" if family == "fixed" else "flex_screen"][menu]["winner"]
            candidate = _works(panels[menu, name])
            vs = {ref: _compare(candidate, _works(panels[menu, ref])) for ref in refs}
            loss, seconds, targets = map(fmean, zip(*candidate.values()))
            result[menu][family] = dict(winner=name, works=24, contexts=48, test_loss=loss,
                                        total_s=seconds, total_targets=targets, vs=vs,
                                        family_pass=all(v["family_pass"] for v in vs.values()))
    return result


def compare(result, summaries):
    """Optionally compare with a combined stats.summarize output for all arms."""
    for menu, claims in result.items():
        for family, claim in claims.items():
            row = summaries[menu][claim["winner"]]
            for k in ("works", "contexts", "test_loss", "total_s", "total_targets"):
                require(math.isclose(claim[k], row[k], rel_tol=1e-12, abs_tol=1e-12),
                        f"Discrepant {menu} {family} {k}")
            for ref, values in claim["vs"].items():
                expected = row["vs"][ref]
                for k, value in values.items():
                    if k.endswith("_ratio") or k == "family_zero_margin":
                        continue
                    a, b = (value, expected[k]) if isinstance(value, list) else ([value], [expected[k]])
                    require(len(a) == len(b) and all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
                                                     for x, y in zip(a, b)), f"Discrepant {menu} {family} {ref} {k}")


def run(root=ROOT, summaries=None):
    """Fail closed on incomplete, changed or unaccounted attempts. Never write."""
    root = Path(root)
    required = {"freeze.json", "selectors.json", "sealed.json", "verified.json", "example.pt",
                "controller.lock", "profile", "dev", "search", "tests"}
    require(not root.is_symlink() and root.is_dir(), "Missing run")
    members = {p.name for p in root.iterdir()}
    require("attempts" not in members, "Recorded attempts require separate time and cost review")
    if "telemetry.csv" in members:
        require((root/"telemetry.csv").is_file(), "Invalid GPU telemetry")
    require(members-{"session", "telemetry.csv"} == required and not any(p.is_symlink() for p in root.iterdir()),
            "Incomplete run or unexpected top-level member")
    if "session" in members:
        logs = list((root/"session").iterdir())
        require({p.name for p in logs} == {"corpus.log", "queue.log"}
                and all(p.is_file() and not p.is_symlink() for p in logs), "Unexpected session logs")
    raw = {k: (root/(k+".json")).read_bytes() for k in ("freeze", "selectors", "sealed", "verified")}
    require(_sha(raw["freeze"]) == FREEZE_SHA, "Different protocol freeze")
    plan, lock, seal, verified = map(_load, raw.values())
    require(FREEZE_SHA == lock["binding"] == seal["binding"] and
            _sha(raw["selectors"]) == seal["selectors"] and _sha(raw["sealed"]) == verified["sealed"],
            "Broken seal chain")
    checkpoint = hashlib.sha256()
    with (root/"example.pt").open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            checkpoint.update(block)
    require(checkpoint.hexdigest() == verified["checkpoint"], "Changed checkpoint")
    output = _claims(_ledger(root, plan, lock, seal, verified), lock)
    if summaries is not None:
        compare(output, summaries)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, nargs="?", default=ROOT)
    args = cli.parse_args()
    print(json.dumps(run(args.root), sort_keys=True, allow_nan=False, indent=2))
