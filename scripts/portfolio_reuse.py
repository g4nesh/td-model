"""One-way transfer of a learning rate, selected on seed zero and used on seed one."""
import sys
from pathlib import Path
from statistics import mean

from scripts.portfolio_analysis import save
from scripts.portfolio_followup import setting
from tdmodel.horizon_metrics import check, read, sha

COMMON = ("early", "gap_ratio", "reversal_split", "guarded", "rp_local")
PATHS = ("traj_blend", "traj_progress", "traj_split")


def choose(rates, ranks, validation):
    """Return LR and target fraction. Nothing from seed one enters this function."""
    low, _, _, high = rates
    check(len(set(rates)) == 4 and sorted(rates) == rates, "Bad grid")

    def pick(options):
        return min(options, key=lambda lr: (validation[lr], lr))

    choices = {f"fixed_{i}": (r, .2) for i, r in enumerate(rates, 1)}
    choices["exhaustive"] = pick(rates), 1.
    choices["extremes"] = pick([low, high]), .6
    for name, order in ranks.items():
        check(sorted(order) == rates, "Bad ranking")
        if name == "rp_local_recipe":
            choices["recipe"] = pick(order[:2]), .6
            continue
        choices[name] = pick(order[:2]), .68
        for anchor, label in ((low, "low"), (high, "high")):
            other = next(x for x in order if x != anchor)
            choices[label + "_" + name] = pick([anchor, other]), .68
    return choices


def replay(plan, gate, curves):
    rows, panels = plan["rows"], plan["panels"]
    items = {}
    for p in sorted(panels):
        if not p.endswith("0"):
            continue
        q = p[:-1] + "1"
        first, second = [{rows[i]["lr"]: i for i in panels[key]} for key in (p, q)]
        check(len(first) == 4 and first.keys() == second.keys(), "Different rate grids")
        a, b = (rows[panels[key][0]] for key in (p, q))
        check(a["seed"] != b["seed"], "Duplicate seed")
        for key, ref in ((p, a), (q, b)):
            for i in panels[key]:
                check(rows[i]["seed"] == ref["seed"] and all(
                    rows[i][k] == a[k] for k in a if k not in ("run_id", "lr", "seed")
                ), "Not a matched pair")
        names = COMMON + ("rp_local_recipe",) + (PATHS if p[0] in "CDEF" else ())
        ranks = {m: [rows[i]["lr"] for i in gate["rankings"][m][p]] for m in names}
        costs = choose(sorted(first), ranks, {lr: curves[i]["validation"][-1] for lr, i in first.items()})
        deployed = {lr: curves[i]["test"] for lr, i in second.items()}
        baseline = costs["exhaustive"][0]
        outcome = {}
        for name, (lr, fraction) in costs.items():
            gap = deployed[lr] - deployed[baseline]
            outcome[name] = dict(lr=lr, fraction=fraction, difference=gap, test=deployed[lr],
                                 regret=deployed[lr]-min(deployed.values()), same=int(lr == baseline),
                                 large=int(gap > .01))
        items[p] = dict(target=q, text=a["dataset"], setting=setting(p), policies=outcome)
    check(2*len(items) == len(panels) and items, "Incomplete pairs")
    return items


def summarize(items):
    methods = set.intersection(*(set(row["policies"]) for row in items))
    summary = {}
    for method in sorted(methods):
        scores = [x["policies"][method] for x in items]
        summary[method] = {k: mean(x[k] for x in scores) for k in ("fraction", "difference", "test", "regret")}
        summary[method].update({k: sum(x[k] for x in scores) for k in ("same", "large")})
    return dict(n=len(items), settings=len({x["setting"] for x in items}), methods=summary)


def run(root):
    rows, files = {}, {}
    for s in "ABCDEF":
        loc = root / s
        paths = [loc/(k+".json") for k in ("plan", "gate", "trajectories", "audit")]
        plan, gate, truth, audit = map(read, paths)
        check(audit["status"] == "passed" and audit["gate"] == sha(paths[1])
              and gate["plan"] == sha(paths[0]) and gate["issued"] == sha(loc/"issued.json"),
              "Broken issue lock")
        files[s] = {f.stem: sha(f) for f in paths}
        rows.update(replay(plan, gate, truth))
    result = dict(records=rows, files=files, code=sha(Path(__file__)),
                  protocol=sha(Path(__file__).with_suffix(".md")))
    for group in ("ABCDEF", "CDEF"):
        items = [v for i, v in rows.items() if i[0] in group]
        result[group] = summarize(items)
        result[group]["by_text"] = {t: summarize([v for v in items if v["text"] == t])
                                    for t in sorted({v["text"] for v in items})}
    save(root/"reuse.json", result)
    return result


if __name__ == "__main__":
    for group, info in run(Path(sys.argv[1])).items():
        if "methods" in info:
            print(group, info["n"], "seed transfers")
            for m, v in sorted(info["methods"].items(), key=lambda pair: pair[1]["regret"]):
                print(f"{m:24} {v['fraction']:.0%} {v['same']:3} {v['large']:3} "
                      f"{v['difference']:+.6f} {v['regret']:.6f}")
