"""Ablate the curve and fixed anchor in the post hoc first-to-second seed replay."""
from itertools import combinations
from pathlib import Path
import sys

from scripts import portfolio_reuse as reuse
from scripts.portfolio_analysis import save
from tdmodel.horizon_metrics import check, read, sha


def direct(rates, recipe, validation):
    check(sorted(recipe) == rates and len(set(rates)) == 4, "Bad ranking")
    pairs = {f"pair_{a+1}{b+1}": (rates[a], rates[b]) for a, b in combinations(range(4), 2)}
    for anchor, tag in ((rates[0], "low_recipe"), (rates[-1], "high_recipe")):
        pairs[tag] = (anchor, next(lr for lr in recipe if lr != anchor))
    return {k: min(v, key=lambda r: (validation[r], r)) for k, v in pairs.items()}


def run(root):
    original = read(root/"reuse.json")
    out = {}
    for s in "ABCDEF":
        folder = root/s
        for k, h in original["files"][s].items():
            check(sha(folder/(k+".json")) == h, "Changed study")
        plan, gate, truth = [read(folder/(k+".json")) for k in ("plan", "gate", "trajectories")]
        panels, rows = plan["panels"], plan["rows"]
        for p in sorted(k for k in panels if k.endswith("0")):
            base = original["records"][p]
            result = {k:base["policies"][k] for k in
                      ("exhaustive", "recipe", "high_rp_local", "rp_local", "early")}
            source = {rows[i]["lr"]: truth[i]["validation"][-1] for i in panels[p]}
            recipe = [rows[i]["lr"] for i in gate["rankings"]["rp_local_recipe"][p]]
            choice = direct(sorted(source), recipe, source)
            target = {rows[i]["lr"]: truth[i]["test"] for i in panels[base["target"]]}
            for k, lr in choice.items():
                delta = target[lr] - result["exhaustive"]["test"]
                result[k] = dict(lr=lr, fraction=.6, difference=delta, test=target[lr],
                                 regret=target[lr]-min(target.values()),
                                 same=int(lr == result["exhaustive"]["lr"]), large=int(delta > .01))
            check(result["pair_14"] == base["policies"]["extremes"], "Wrong seed or rate")
            out[p] = dict(base, policies=result)
    report = dict(records=out, code=sha(Path(__file__)), source=sha(root/"reuse.json"))
    for grp in ("ABCDEF", "CDEF"):
        group = [x for p, x in out.items() if p[0] in grp]
        report[grp] = reuse.summarize(group)
        report[grp]["by_text"] = {t: reuse.summarize([x for x in group if x["text"] == t])
                                  for t in sorted({x["text"] for x in group})}
    save(root/"anchors.json", report)
    return report


if __name__ == "__main__":
    report = run(Path(sys.argv[1]))["ABCDEF"]
    for k, m in sorted(report["methods"].items(), key=lambda item: item[1]["regret"]):
        print(f"{k:16} {m['fraction']:.0%} {m['same']:3} {m['large']:2} {m['difference']:+.6f}")
    for t, rec in report["by_text"].items():
        print(t, rec["n"], *(f"{rec['methods'][m]['difference']:+.6f}"
              for m in ("high_rp_local", "high_recipe", "pair_14")))
