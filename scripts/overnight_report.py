"""Create the held-out search tables from the verified private archive."""
import csv
from datetime import datetime
import json
from math import ceil, isclose
from pathlib import Path
from statistics import fmean

from scripts import overnight_queue as q

OUT = Path("reports/overnight-2026-12-30")
ROOT, stats = q.ROOT, q.stats


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n")


def write_csv(name, rows):
    with (OUT/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def accounting(lock, ledger):
    bank = [q.read(p) for p in (ROOT/"dev").glob("*/*.json")]
    searches = [q.read(p) for p in (ROOT/"search").glob("*/*.json")]
    tests = [q.read(p) for p in (ROOT/"tests").glob("*/*.json")]
    compute = {}
    for key, seconds, records in (
        ("development", sum(r["elapsed_s"] for r in bank), bank),
        ("search", sum(s["search_s"] for s in searches), [r for s in searches for r in s["receipts"].values()]),
        ("test", sum(t["deployment_s"] for t in tests), [t["receipt"] for t in tests])):
        compute[key] = dict(count=len(records), complete_schedule=sum(r["status"]=="completed" for r in records),
                            device_seconds=seconds, usd=seconds*stats.USD_PER_SECOND,
                            train_targets=sum(r["targets"] for r in records),
                            probe_targets=sum(r["eval_targets"] for r in records))
    compute["test"]["test_targets"] = sum(t["test_targets"] for t in tests)
    samples = {0: [], 1: []}
    stamps = []
    with (ROOT/"telemetry.csv").open() as f:
        for r in csv.reader(f):
            if not r or r[0]=="timestamp":
                continue
            stamps.append(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f"))
            samples[int(r[1])].append(float(r[2].split()[0]))
    measured = (max(stamps)-min(stamps)).total_seconds()
    return dict(compute=compute, cv_seconds=lock["ended"]-lock["started"],
                study_window_seconds=measured, estimated_window_usd=measured*4.39/3600,
                telemetry={g:dict(n=len(values), mean_utilization=fmean(values)) for g,values in samples.items()},
                heldout_search_count=len(ledger), distinct_deployments=len(tests), fits_per_decision=len(q.SEEDS),
                sealed=q.sha(ROOT/"sealed.json"), selectors=q.sha(ROOT/"selectors.json"),
                binding=q.verify(), verified=q.sha(ROOT/"verified.json"), source=q.read(ROOT/"freeze.json")["source"],
                failed_attempts=sorted(q.files("attempts")))


def amortization(account, a, ref):
    """Conservative illustration with all new development fits charged to one use case."""
    out = {}
    setup = account["compute"]["development"]
    for unit, key, initial in (("time", "total_s", setup["device_seconds"] + 2*account["cv_seconds"]),
                               ("targets", "total_targets", setup["train_targets"])):
        diff, half = ref[key]-a[key], ref[key]*.5-a[key]
        out[unit] = dict(setup=initial, break_even=ceil(initial/diff) if diff > 0 else None,
                         half_cost=ceil(initial/half) if half > 0 else None,
                         saving_at_48=1-(a[key]+initial/48)/ref[key])
    return out


def summarize(ledger, lock, account, independent):
    fixed = stats.summarize([r for r in ledger if r["name"] in q.cv.NAMES])
    flex = stats.summarize(ledger, controls=(*stats.CONTROLS, "patience6"),
                           primary=(*stats.PRIMARY, "patience6"))
    claims = []
    for menu in q.MENUS:
        for label, group, screen, refs in (("fixed", fixed, "screen", stats.PRIMARY),
                                            ("flex", flex, "flex_screen", (*stats.PRIMARY, "patience6"))):
            winner = lock[screen][menu]["winner"]
            a, b = group[menu][winner], independent[menu][label]
            q.check(winner == b["winner"] and a["family_pass"] == b["family_pass"],
                    "Disagreement with independent analysis")
            for ref in refs:
                v = a["vs"][ref]
                for name in ("test_delta", "seconds_saving", "targets_saving", "family_test_upper",
                             "family_seconds_upper", "family_targets_upper"):
                    q.check(isclose(v[name], b["vs"][ref][name], abs_tol=1e-8), f"Cross-check failed {name}")
                other = group[menu][ref]
                am = amortization(account, a, other)
                claims.append(dict(menu=menu, task=label, winner=winner, reference=ref,
                                   claim_pass=a["family_pass"], pair_pass=v["family_pass"],
                                   zero_loss_increase_bound=v["family_test_upper"]<=0,
                                   test_loss=a["test_loss"], ref_loss=other["test_loss"], delta=v["test_delta"],
                                   lower95=v["test_ci95"][0], upper95=v["test_ci95"][1], upper=v["family_test_upper"],
                                   seconds=a["total_s"], ref_seconds=other["total_s"], time_saved=v["seconds_saving"],
                                   time_half_upper=v["family_seconds_upper"], targets=a["total_targets"],
                                   ref_targets=other["total_targets"], targets_saved=v["targets_saving"],
                                   targets_half_upper=v["family_targets_upper"], usd=a["usd"], ref_usd=other["usd"],
                                   wins=v["wins"], ties=v["ties"], losses=v["losses"],
                                   time_break_even=am["time"]["break_even"], time_half=am["time"]["half_cost"],
                                   target_break_even=am["targets"]["break_even"], target_half=am["targets"]["half_cost"]))
    return fixed, flex, claims


def run():
    from scripts import overnight_crosscheck, overnight_diagnostics
    ledger = q.audit()
    lock = q.checked_lock()
    independent = overnight_crosscheck.run(ROOT)
    account = accounting(lock, ledger)
    fixed, flex, claims = summarize(ledger, lock, account, independent)
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv("claims.csv", claims)
    save("independent.json", independent)
    save("compute.json", account)
    save("fixed.json", fixed)
    save("combined.json", flex)
    save("diagnostics.json", overnight_diagnostics.analyze(ledger, ROOT))
    save("development.json", dict(screen=lock["screen"], flex_screen=lock["flex_screen"], arms=lock["arms"],
        scores={label: lock[label]["scores"] for label in ("fixed", "flex")}))
    save("predictor.json", dict(source=account["source"], binding=account["binding"],
         selectors=account["selectors"], fixed=lock["fixed"]["model"], flex=lock["flex"]["model"],
         winners={m: {task:lock[k][m]["winner"] for task,k in (("fixed","screen"),("flex","flex_screen"))}
                  for m in q.MENUS}))
    (OUT/"freeze.json").write_bytes((ROOT/"freeze.json").read_bytes())
    rows = []
    for r in ledger:
        flat = {k:v for k,v in r.items() if k != "losses"}
        flat.update({f"test{j}": v for j, v in enumerate(r["losses"],1)})
        rows.append(flat)
    write_csv("searches.csv", rows)
    methods = []
    for menu in q.MENUS:
        for name, m in flex[menu].items():
            matched = [r for r in ledger if r["name"] == name and r["menu"] == menu]
            methods.append(dict(menu=menu, name=name, work_count=m["works"], contexts=m["contexts"],
                                search_fits=fmean(r["paid"] for r in matched)/100,
                                deployment_pct=fmean(r["pct"] for r in matched), loss=m["test_loss"],
                                search_s=m["search_s"], deployment_s=m["deployment_s"], total_s=m["total_s"],
                                targets=m["total_targets"], eval_targets=fmean(r["search_eval"]+r["deployment_eval"]
                                                                             for r in matched), usd=m["usd"],
                                **{f"{ref}_{field}": v[field] for ref,v in m["vs"].items()
                                   for field in ("test_delta", "family_test_upper", "seconds_saving", "targets_saving")}))
    write_csv("methods.csv", methods)
    print((OUT/"claims.csv").read_text())


if __name__ == "__main__":
    run()
