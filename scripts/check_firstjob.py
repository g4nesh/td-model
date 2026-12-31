"""Rebuild the first-job report from sealed receipts with the standard library.

Run python -B -m scripts.check_firstjob after firstjob_report. The independent
check covers selection, timing and target accounting. Test losses and weight
digests are measured inputs. This does not rerun the models.
"""
import csv
from datetime import datetime
from hashlib import sha256
import json
from math import fsum, inf
from pathlib import Path
import re

ROOT = Path("runs/firstjob-2026-12-31")
OUT = Path("reports/firstjob-2026-12-31")
CATALOG = Path("catalog/firstjob-text-20261231/sources.json")
LOCK = "b3b5374f781dadd186cdff6b5ac096a2a24d3e6199b7a6e095e83ab5a501319e"
REFS = ("fixed2", "wide6", "default")
ARMS = ("pilot", *REFS)
PROBE = 128 * 64  # targets on one side of a train + validation probe


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), f"Duplicate JSON key in {path}")
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def candidates(pick, menu, case, book, rates, shared):
    """Generate the paid checkpoint menu from the actual curves, including ties."""
    fits = pick["receipts"]
    check(set(fits) == set(map(str, menu)), "Unpaid or missing recipe")
    options, averages = [], set()
    updates = raw = 0
    for i in menu:
        fit = fits[str(i)]
        vals = fit["validation"]
        n = len(vals)-1
        recipe = {k: case[k] for k in ("dataset", "architecture", "width", "depth",
                                       "seed", "train_bytes", "steps")}
        recipe.update(run_id=f"{case['key']}-{i}", lr=rates[i], batch=32,
                      optimizer="adam" if i < 2 else "adamw", wd=(.0001, .075, .2)[i//2])
        hashes = dict(train=book["prefix_sha256"][str(case["train_bytes"])],
                      validation=book["split_files"]["validation"]["sha256"])
        check(fit["row"] == recipe and fit["data_sha256"] == hashes and fit["parameters"] == 71_253_504 and
              fit["runtime"]["gpu"] == str(case["gpu"]) and fit["runtime"]["backend"] == "cuda"
              and "test_loss" not in fit, "Trial binding mismatch")
        steps = list(range(0, 80*n+1, 80))
        check(3 <= n <= 20 and len(fit["train"]) == n+1 and fit["grid"] == steps
              and [p["step"] for p in fit["telemetry"]] == steps[1:]
              and fit["updates"] == 80*n and fit["targets"] == 80*n*32*64
              and fit["eval_targets"] == 2*PROBE*(n+1), "Raw target or probe mismatch")
        raw += n+1
        updates += n*80
        best, stale = inf, 0
        curve = [*vals, *fit["train"]]
        for j, v in enumerate(vals[1:], 1):
            stale = 0 if v < best else stale+1
            best = min(v, best)
            check((stale == 2 or j == 20) == (j == n), "Incorrect stopping point")
            options.append((v, i, 5*j, 1))
            for w in (2, 3):
                if j >= w:
                    key = f"{i}-{5*j}-{w}"
                    averages.add(key)
                    check(key in pick["extra"], "Missing averaged probe")
                    loss = pick["extra"][key]
                    options.append((loss, i, 5*j, w))
                    curve.append(loss)
        check(all(0 < x < inf for x in curve) and shared.setdefault(i, curve) == curve,
              "Inconsistent raw or averaged curve")
    check(averages == pick["extra"].keys() and list(min(options)) == pick["best"],
          "Checkpoint selection mismatch")
    # Raw step zero, every raw checkpoint, every average and the restored
    # winner all run BOTH halves of the probe. Test uses full windows only.
    test_bytes = book["split_files"]["test"]["bytes"]
    probes = dict(raw=2*PROBE*raw, averaged=2*PROBE*len(averages),
                  winner_recheck=2*PROBE, test=64*((test_bytes-1)//64))
    return min(options), updates*32*64, probes


def rebuild(root, lock):
    check(digest(CATALOG) == lock["files"][str(CATALOG)], "Changed corpus catalog")
    books = {d["dataset"]: d for d in read(CATALOG)["datasets"]}
    done = read(root/"completion.json")
    count = done["stress"]
    check(type(count) is int and count in range(0, 13, 2) and len(done["admissions"]) == count//2
          and all(0 <= t < lock["stress_admit_s"] for t in done["admissions"])
          and (count == 12 or done["elapsed"] >= lock["stress_admit_s"]), "Invalid stress prefix")
    jobs = lock["main"] + lock["stress"][:count]
    sealed = read(root/"sealed.json")["files"]
    paths = {f"{d}/{c['key']}/{a}.json" for d in ("picks", "scores", "timing")
             for c in jobs for a in ARMS}
    check(paths == {str(p.relative_to(root)) for d in ("picks", "scores", "timing")
                    for p in (root/d).rglob("*.json")}, "Missing or extra search")
    paths.update(f"profile/g768-{g}-{opt}.json" for g in range(2) for opt in ("adam", "adamw"))
    paths.update(("started.json", "completion.json", "selectors.json", "freeze.json", "main-route.json"))
    if count:
        paths.add("stress-route.json")
    check(paths == sealed.keys() and all(digest(root/p) == sealed[p] for p in paths),
          "Unsealed or changed receipt")
    check(read(root/"selectors.json") == dict(frozen=LOCK, rule="first_validation_winner",
                                              campaigns=["main", "stress"]), "Wrong selector")
    last = [read(root/"started.json")["start"]]*2
    rows, charges = [], {}
    for c in jobs:
        label, g = c["campaign"], c["gpu"]
        book = books[c["dataset"]]
        route = root/(label+"-route.json")
        rule = read(route)
        menus = dict(fixed2=[0, 5], wide6=range(6), default=[2],
                     pilot=[rule["choice"]] if c["ordinal"] else range(6))
        shared, winners = {}, {}
        for name in c["order"]:
            p, s, t = [f"{d}/{c['key']}/{name}.json" for d in ("picks", "scores", "timing")]
            pick, score, clock = (read(root/path) for path in (p, s, t))
            sec, fee = clock["seconds"], clock["routing_s"]
            check(pick["name"] == name and pick["key"] == c["key"] and pick["dataset"] == c["dataset"]
                  and pick["binding"] == LOCK
                  and pick["selector"] == sealed["selectors.json"] and score["pick"] == sealed[p]
                  and clock["score"] == sealed[s] and score["test_sha"] == book["split_files"]["test"]["sha256"]
                  and 0 < score["loss"] < inf, "Broken decision chain")
            check(last[g] <= clock["start"] <= pick["start"] <= pick["locked"] <= score["end"]
                  <= clock["end"] <= done["end"] and 0 < score["seconds"] <= sec < inf
                  and abs(clock["end"]-clock["start"]-sec) < 1
                  and abs(score["end"]-pick["start"]-score["seconds"]) < 1
                  and fsum(r["elapsed_s"] for r in pick["receipts"].values()) <= score["seconds"]+.001,
                  "Clock mismatch")
            last[g] = clock["end"]
            winner, train, parts = candidates(pick, menus[name], c, book, lock["rates"], shared)
            loss, i, pct, window = winner
            state = (pick["weights"], score["loss"])
            check(re.fullmatch("[0-9a-f]{64}", state[0]) and winners.setdefault(winner, state) == state,
                  "Different deployments for the same checkpoint")
            if name == "pilot":
                check(rule["frozen"] == LOCK and rule["choice"] == i and clock["route"] == digest(route)
                      and 0 < fee < sec, "Incorrect transfer")
                if c["ordinal"] == 0:
                    check(rule["pick"] == sealed[p] and pick["locked"] <= rule["locked"] <= score["end"],
                          "Invalid first lock")
                else:
                    check(rule["locked"] <= clock["start"], "Early use of pilot")
            else:
                check(clock["route"] is None and fee == 0, "Routed baseline")
            rows.append(dict(campaign=label, ordinal=c["ordinal"], dataset=c["dataset"], name=name,
                             seed=c["seed"], gpu=g, seconds=sec, routing_s=fee, targets=train,
                             eval_targets=sum(parts.values()), test_loss=state[1], choice=i, pct=pct,
                             window=window, lr=lock["rates"][i], fits=len(menus[name]), weights=state[0],
                             validation=loss))
            totals = charges.setdefault((label, name), dict.fromkeys(parts, 0))
            for k, v in parts.items():
                totals[k] += v
    return rows, charges


def totals(rows, price):
    out = {k: sum(r[k] for r in rows) for k in ("targets", "eval_targets", "fits")}
    for k in ("seconds", "routing_s"):
        out[k] = fsum(r[k] for r in rows)
    return dict(out, all_targets=out["targets"]+out["eval_targets"], usd=out["seconds"]*price/7200)


def compare(a, b):
    delta = [x["test_loss"]-y["test_loss"] for x, y in zip(a, b, strict=True)]
    crossings = {}
    for n in range(1, len(delta)+1):
        x, y = totals(a[:n], 1), totals(b[:n], 1)
        time_ok, train_ok = (2*x[k] <= y[k] for k in ("seconds", "targets"))
        loss_ok = fsum(delta[:n]) <= 0
        parity = x["seconds"] <= y["seconds"] and x["targets"] <= y["targets"]
        half = time_ok and train_ok
        for k, ok in (("parity", parity), ("half_cost", half), ("half_cost_no_loss", half and loss_ok)):
            if ok:
                crossings.setdefault(k, n)
    savings = {k+"_saving": 1-x[k]/y[k] for k in ("seconds", "targets", "all_targets")}
    return dict(savings, same_weights=sum(p["weights"] == q["weights"] for p, q in zip(a, b)),
                better=sum(d < 0 for d in delta), worse=sum(d > 0 for d in delta), ties=delta.count(0),
                test_delta=fsum(delta)/n, worst_delta=max(delta), pass_seconds=time_ok,
                pass_targets=train_ok, pass_loss=loss_ok, pass_zero=half and loss_ok,
                first_cumulative_job={k: crossings.get(k) for k in ("parity", "half_cost", "half_cost_no_loss")})


def campaign(label, rows, charges, report, price):
    groups = {a: [r for r in rows if r["campaign"] == label and r["name"] == a] for a in ARMS}
    n = len(groups["pilot"])
    planned = 24 if label == "main" else 12
    status = "complete" if n == planned else "partial" if n else "not_run"
    check(report["jobs"] == n and report["planned"] == planned and report["status"] == status
          and report["complete"] is (n == planned), "Invalid coverage")
    result = dict(jobs=n, status=status)
    if not n:
        check("methods" not in report, "Reported unrun stress")
        return result
    primary = groups["pilot"][0]
    pilot = {k: primary[k] for k in ("dataset", "choice", "lr")}
    check(report["pilot"] == pilot and set(report["methods"]) == set(ARMS), "Pilot mismatch")
    methods = {}
    for name, group in groups.items():
        cost = totals(group, price)
        test = fsum(r["test_loss"] for r in group)/n
        vs = {k: compare(group, groups[k]) for k in REFS if k != name}
        expected = dict(total=cost, per_job={k: x/n for k, x in cost.items()}, test_loss=test, vs=vs)
        check(expected == report["methods"][name], f"Aggregate mismatch {label} {name}")
        methods[name] = dict(cost, test_loss=test, evaluation_breakdown=charges[label, name])
        if name == "pilot":
            result["vs"] = vs
    passed = all(result["vs"][k]["pass_zero"] for k in ("fixed2", "wide6"))
    check(report["passes_both_references"] is passed, "Invalid joint decision")
    return dict(result, pilot=pilot, methods=methods, passes_both_references=passed)


def verify(root=ROOT, out=OUT, price=4.39):
    summary = read(out/"firstjob.json")
    check(digest(root/"freeze.json") == digest(out/"freeze.json") == summary["freeze"] == LOCK and
          digest(root/"verified.json") == digest(out/"verified.json") == summary["verified"],
          "Report binding mismatch")
    verified = read(root/"verified.json")
    check(verified["sealed"] == digest(root/"sealed.json"), "Broken seal")
    check(not any((root/"attempts").glob("*.json")) and summary["failed_attempts"] == []
          and summary["requires_cost_reconciliation"] is False, "Unreconciled attempts")
    rows, charges = rebuild(root, read(root/"freeze.json"))
    ledger = sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
    check(ledger == verified["ledger"], "Reconstructed ledger mismatch")
    with (out/"firstjob-searches.csv").open(newline="") as f:
        csv_rows = csv.DictReader(f)
        check(len(csv_rows.fieldnames) == len(rows[0])
              and list(csv_rows) == [{k: str(v) for k, v in row.items()} for row in rows], "CSV mismatch")
    check(set(summary["campaigns"]) == {"main", "stress"}
          and summary["primary"] == "pilot" and summary["references"] == ["fixed2", "wide6"]
          and summary["pod_usd_per_hour"] == price
          and summary["total"] == dict(totals(rows, price), searches=len(rows)), "Overall totals mismatch")
    times, samples = [], {"0": [], "1": []}
    with (root/"telemetry.csv").open() as f:
        for r in csv.reader(f):
            if r and r[0] != "timestamp":
                times.append(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f"))
                samples[r[1].strip()].append(float(r[2].split()[0]))
    span = (max(times)-min(times)).total_seconds()
    devices = {k: dict(n=len(v), mean_utilization=fsum(v)/len(v)) for k, v in samples.items()}
    check(span > 0 and summary["study_window_seconds"] == span and summary["telemetry"] == devices
          and summary["estimated_window_usd"] == span*price/3600, "Telemetry mismatch")
    campaigns = {k: campaign(k, rows, charges, summary["campaigns"][k], price) for k in ("main", "stress")}
    passed = campaigns["main"]["passes_both_references"]
    check(summary["primary_pass_zero"] is passed, "Invalid primary decision")
    return dict(freeze=LOCK, ledger=ledger, report=digest(out/"firstjob.json"), checked_rows=len(rows),
                primary_pass_zero=passed, campaigns=campaigns,
                scope="Receipt reconstruction. Each probe count includes train and validation. "
                      "Weight digests and test losses are recorded measurements.")


if __name__ == "__main__":
    result = verify()
    (OUT/"independent.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False, indent=2)+"\n")
    print("Verified", result["checked_rows"], "rows. Main strict pass", result["primary_pass_zero"])
