"""Rebuild the decision and elimination ledgers from verified GPU receipts."""
import argparse
from datetime import datetime
import json

from scripts import regret_analysis as stats, regret_queue as q, scale_report as old
from scripts.regret_transport import complete
from scripts.scale_plan import read, check, file_sha


def gates(c, acts, losses):
    """Use observed prefixes to identify each pair independently of the scorer."""
    for name in stats.SCREEN:
        act = acts[name]
        for group, j in enumerate(q.policy.base.GROUPS):
            seen = act["seen"][j:j+4]
            check(sorted(seen) == [20, 20, 60, 100], "Invalid gate budget")
            ids = [j+i for i, pct in enumerate(seen) if pct >= 60]
            lo, hi = ids
            keep = j + seen.index(100)
            scores = None
            if name not in q.policy.base.SCREEN:
                g = act["gates"][group]
                check(g["pair"] == ids and g["keep"] == keep, "Inconsistent decision record")
                scores = g["drop_cost"]
            yield dict(key=c["key"], tier=c["tier"], dataset=c["dataset"],
                       train_bytes=c["train_bytes"], seed=c["seed"], group=group, policy=name,
                       lo=lo, hi=hi, keep=keep, drop_low=None if scores is None else scores[0],
                       drop_high=None if scores is None else scores[1],
                       loss_low=losses[lo], loss_high=losses[hi], panel_best=min(losses[j:j+4]))


def verify_attempts(seal):
    """Cross-check starts, ends, seeds and release order for every unique fit."""
    root = q.ROOT/"curves"
    done = {phase: datetime.fromisoformat(read(q.ROOT/(phase+".done.json"))["completed"])
            for phase in ("profile", "search", "select", "deploy")}
    check(done["search"] <= done["select"], "Invalid selection window")
    expected = set()
    panels = []
    selection = file_sha(q.ROOT/"sealed.json")
    for key, c in q.ITEMS.items():
        losses = []
        for deploy in (False, True):
            ids = sorted(set(seal["choices"][key].values())) if deploy else range(12)
            before, after = ("select", "deploy") if deploy else ("profile", "search")
            for i in ids:
                rec = q.load(c, i, deploy, selection if deploy else seal["binding"])
                name = rec["row"]["run_id"]
                expected.update((name+".start.json", name+".json"))
                attempt = read(root/(name+".start.json"))
                check(attempt["binding"] == rec["binding"] and attempt["row"] == rec["row"]
                      and done[before] <= datetime.fromisoformat(attempt["started"])
                      <= datetime.fromisoformat(rec["completed"]) <= done[after], "Invalid attempt")
                if not deploy:
                    losses.append(rec["validation"][-1])
        panels.extend(gates(c, read(q.ROOT/"actions"/(key+".json")), losses))
    check(expected == {f.name for f in root.glob("*.json")}, "Unaccounted fit")
    return panels


def run(write=False):
    complete()
    seal = read(q.ROOT/"sealed.json")
    # rows_for replays all observations, model receipts and cost ledgers.
    rows = list(old.rows_for(q))
    panels = verify_attempts(seal)
    stats.validate(rows, panels, q.ITEMS)
    info = old.timing(q.ROOT)
    search = sum(len(c["configs"]) for c in q.ITEMS.values())
    deploy = len({(r["key"], r["choice"]) for r in rows})
    check(info["attempts"] == search + deploy, "Fit count mismatch")
    check(old.COST == read(q.ROOT/"freeze.json")["usd_per_second"], "Price drift")
    info.update(search_fits=search, deploy_fits=deploy, decisions=len(rows), panels=len(panels),
                contexts=len(q.ITEMS), source=read(q.ROOT/"freeze.json")["source"],
                forecast=file_sha(q.policy.MODEL), freeze=seal["binding"],
                sealed=file_sha(q.ROOT/"sealed.json"), profiles=len(seal["profiles"]),
                search_over=sum(r["over_search"] for r in rows),
                deploy_over=sum(r["over_deploy"] for r in rows))
    files = {"decisions.csv": old.ledger(rows), "gates.csv": old.ledger(panels),
             "timing.json": json.dumps(info, sort_keys=True, allow_nan=False, indent=2)+"\n"}
    for name, payload in files.items():
        path = stats.OUT/name
        if write and not path.exists():
            with path.open("x") as f:
                f.write(payload)
        check(path.read_text() == payload, "Receipt mismatch for "+name)
    print(f"Verified {search} bank fits, {deploy} fresh fits and {len(rows)} choices")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="Create missing ledgers")
    run(ap.parse_args().write)
