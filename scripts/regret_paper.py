"""Check the elimination table, the worked example and the Overleaf sources."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from scripts import regret_analysis as stats, regret_predict as predictor, regret_queue as study
from tdmodel.horizon_metrics import check, read


LABELS = {
    "cost_ensemble": "Hybrid + elimination predictor",
    "cost_plan": "Hybrid + plan only",
    "blend50": "Original hybrid",
    "reuse_32": "Six-fit reuse rule",
    "reuse_cost": "Reuse pair + elimination predictor",
    "gp_ei": "GP with expected improvement",
    "qwen_direct": "Direct Qwen",
    "qwen": "Qwen ranking",
}


def main():
    out = stats.OUT
    stats.run(out, study.ITEMS)
    with (out/"methods.csv").open() as f:
        methods = {(d["tier"],d["policy"]):d for d in csv.DictReader(f) if d["train_bytes"] == "all"}
    tex = Path("paper/main.tex").read_text()
    section = tex.split(r"\section{What does it cost to drop a finalist?}")[1]
    table = section.split("% begin elimination\n")[1].split("% end elimination")[0]
    for name, label in LABELS.items():
        numbers = [float(methods[tier,name][k]) for tier in ("rates","shift") for k in ("test","usd")]
        expected = " & ".join([label, *(f"{x:.5f}" for x in numbers)]) + r" \\"
        check(expected in table.splitlines(), f"Bad paper row {name}")
    results = read(out/"contrasts.json")["tiers"]["rates"]["all"]
    for ref in ("blend50","reuse_32"):
        x = results[ref]["test"]
        check(all(f"{v:+.5f}" in section for v in [x["delta"], *x["descriptive95"]]),
              "Paired comparison changed")
    primary = study.policy.PRIMARY
    cuts = {(r["key"],r["group"],r["policy"]):r for r in stats.read_gates(out/"gates.csv")}
    counts = {}
    for name in (primary, "blend50"):
        for tier in ("rates","shift"):
            counts[tier,name] = int(methods[tier,name]["pair_correct"])
    check([counts[t,n] for t in ("rates","shift") for n in (primary,"blend50")] ==
          [101,59,36,23], "Elimination accuracy changed")
    check(int(methods["shift",primary]["pair_hits"]) == 24, "First-cut recall changed")
    before, after = [], []
    for k,c in study.ITEMS.items():
        if c["tier"] == "rates":
            for j in range(3):
                before.append(stats.gate_metrics(cuts[k,j,"blend50"])["pair_correct"])
                after.append(stats.gate_metrics(cuts[k,j,primary])["pair_correct"])
    check(sum(b < a for b,a in zip(before,after)) == 44 and
          sum(b > a for b,a in zip(before,after)) == 2, "Reversal counts changed")
    choices = {(d["key"],d["policy"]):d for d in stats.report.parse(out/"decisions.csv")}
    check(sum(choices[k,primary]["choice"] == choices[k,"cost_plan"]["choice"]
              for k,c in study.ITEMS.items() if c["tier"] == "rates") == 33, "Plan-only control")
    key = "rates-history-105k-0"
    pair = json.loads((out/"example.json").read_text())
    prediction = predictor.forecast(pair)
    gate = cuts[key,2,primary]
    check((gate["lo"],gate["hi"],gate["keep"]) == (9,10,9)
          and prediction["keep_index"] == 0
          and all(abs(a-b) < 1e-7 for a,b in zip(prediction["cost_if_dropped"],
                  [gate["drop_low"],gate["drop_high"]],strict=True)), "Worked example drift")
    for i, (arm, field) in enumerate(((primary,"loss_low"),("blend50","loss_high"))):
        d = choices[key,arm]
        check(pair[i]["lr"] == d["lr"] and d["choice"] == 9+i and
              d["validation"] == gate[field] and f'{d["lr"]:.5f}' in section
              and all(f"{x:.3f}" in section for x in
                      (pair[i]["validation"][-1],gate[field],d["test"])), "Worked example mismatch")
    with ZipFile("paper/search-elimination-2026-12-29.zip") as z:
        check(set(z.namelist()) == {"main.tex","neurips_2025.sty"} and
              all(z.read(name) == (Path("paper")/name).read_bytes() for name in z.namelist()),
              "Overleaf sources differ")
    print("Verified Table 10, paired estimates, decision counts, example and source bundle")


if __name__ == "__main__":
    main()
