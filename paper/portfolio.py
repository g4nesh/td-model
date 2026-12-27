"""Reproduce the A–D transfer results and render the paper's data-dependent TeX.

    python -m paper.portfolio --write
    python -m paper.portfolio

Use --panels A B for a visibly marked interim draft. No reports are written.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

from scripts import portfolio_analysis as analysis, portfolio_paths as paths
from tdmodel.horizon_metrics import check, read, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "reports" / "portfolio-2026-12-27"
PILOT = ROOT.parent / "reversal-2026-12-27" / "fitted.json"
PANELS = ("A", "B", "C", "D")
SPLIT, LOCAL, STATIC = "reversal_split", "rp_local", "rp_local_recipe"
RULE, VOTE, EARLY = "three_case", "guarded", "early"
COMPETITORS = {
    RULE: "Three-case rule", STATIC: "Recipe retrieval",
    EARLY: "Early validation", "race": "Best race", "gap_ratio": "Gap ratio",
    SPLIT: "Split", LOCAL: "Retrieval", VOTE: "Rank vote",
}
BLEND = "traj_blend"


@dataclass
class Study:
    name: str
    scores: dict
    audit: dict
    paths: dict
    swaps: dict
    endpoint_kept: int

    def best_race(self, k):
        policies = self.scores["metrics"][str(k)]
        races = [m for m in policies if m.startswith("race_")]
        check(len(races) == 3, "Expected three matched schedules")
        return min(races, key=lambda m: (policies[m]["regret"], m))

    def measure(self, method, k=2, field="regret"):
        if method == "race":
            method = self.best_race(k)
        if method in (STATIC, RULE):
            method = "direct_" + method
        return self.scores["metrics"][str(k)][method][field]

    def kept(self, method, k=2):
        return round(self.measure(method, k, "retained") * self.scores["n"])


def audited(folder):
    """Read the bound forecasts and independently rebuild scores from rankings."""
    name = folder.name
    plan, fit, gate, issue, truth, audit, scored, reported, swaps = (
        read(folder / (stem + ".json")) for stem in
        ("plan", "fit", "gate", "issued", "trajectories", "audit", "scores", "paths", "substitutions"))
    n = 16 if name == "D" else 32
    retrospective = name in ("A", "B")
    check(audit["status"] == "passed" and audit["runs"] == len(truth) == 4*n
          and audit["forecasts"] == len(gate["rankings"]) == (57 if retrospective else 77)
          and plan["frozen"] == sha(PILOT) and fit["old"] == read(PILOT)
          and plan["fit"] == sha(folder / "fit.json")
          and gate["plan"] == sha(folder / "plan.json") and gate["issued"] == sha(folder / "issued.json")
          and audit["gate"] == sha(folder / "gate.json"), f"{name} incomplete audit or changed bindings")
    history = fit["new"]["training"]
    check(history["runs"] == 320 and history["panels"] == 80
          and history["retrieval_panels"] == len(fit["new"]["bank"]) == 48
          and all(sha(ROOT.parent / f) == h for f, h in history["source_sha256"].items()),
          f"{name} changed historical records")
    check(len(plan["panels"]) == n and set(plan["rows"]) == set(truth) == set(issue["inputs"])
          and all(sorted(plan["rows"][i]["lr"] for i in ids) == [.00167, .0026, .00410, .00640]
                  for ids in plan["panels"].values()), f"{name} changed comparison set")
    total = 512*sum(row["steps"] for row in plan["rows"].values())
    stages = audit["stages"]
    check(audit["training_targets"] == total and audit["screen_targets"] == 3*total//5
          and math.isclose(audit["screen_wall_s"], stages["prefix"] + stages["selected"])
          and math.isclose(audit["training_wall_s"], audit["screen_wall_s"] + stages["rest"]),
          f"{name} changed timing or budget")
    details = analysis.trials(plan, gate, truth)
    check(scored == analysis.summarize(details) and swaps == analysis.substitutions(plan, gate, truth),
          f"{name} selection replay differs")
    for k in ("1", "2"):
        policies = scored["metrics"][k]
        for method in COMPETITORS.keys() - {"race"}:
            check(policies[method]["fraction"] == (1 + int(k))/5, "Budget drift")
        for method in (RULE, STATIC):
            check(policies["direct_"+method] == dict(policies[method], fraction=int(k)/4),
                  "Direct control differs from static order")

    # Reuse the saved A/B replays and the originally issued C/D predictions.
    required = {"plan", "gate", "issued", "audit", "fit", "trajectories"}
    if retrospective:
        required.add("path-replay")
    check(reported["series"] == name and set(reported["files"]) == required
          and reported["regime"] == ("retrospective" if retrospective else "prospective")
          and reported["future_percent"] == list(range(25, 101, 5))
          and all(sha(folder / (stem+".json")) == h for stem, h in reported["files"].items()),
          f"{name} path provenance differs")
    prediction = (read(folder / "path-replay.json") if retrospective else
                  {i: f["paths"] for i, f in issue["forecasts"].items()})
    records = paths._records(name, plan, issue, prediction, truth)
    metrics = paths._summarize(records, reported["bands"]["radius"], horizons=True)
    check(all(reported[k] == v for k, v in metrics.items()), f"{name} trajectory replay differs")

    # Decisions and path accuracy must refer to the same forecaster here.
    # The A/B orders are retrospective. In C/D verify the sealed rankings.
    orders = {p: sorted(ids, key=lambda i: (prediction[i][BLEND][-1], plan["rows"][i]["lr"]))
              for p, ids in plan["panels"].items()}
    covered = sum(analysis.outcome(ids, orders[p][:2], truth, .60)["retained"]
                  for p, ids in plan["panels"].items())
    if not retrospective:
        check(orders == gate["rankings"][BLEND]
              and covered == n*scored["metrics"]["2"][BLEND]["retained"], "Endpoint ordering changed")
    return Study(name, scored, audit, reported, swaps, covered)


def row(*values):
    return " & ".join(map(str, values)) + r" \\"


def signed(v):
    return "$" + (f"{v:+.5f}" if v else "0.00000") + "$"


def decision_rows(studies):
    for k in (2, 1):
        if k == 1:
            yield r"\midrule"
        for i, (method, title) in enumerate(COMPETITORS.items()):
            fraction = 25*k if method in (RULE, STATIC) else 20*(k+1)
            errors = [f"{s.measure(method,k):.5f}" for s in studies]
            tests = [signed(s.measure(method,k,"test_difference")) for s in studies]
            missing = [""] * (len(PANELS) - len(studies))
            yield row(k if i == 0 else "", title, rf"{fraction}\%", *errors, *missing, *tests, *missing)


def paired_rows(studies):
    for s in studies:
        # Prespecified gate is per series. C/D are joint shifts, never new iid books.
        base = [p for p in s.scores["paired"]
                if p["method"] == SPLIT and p["finish"] == 2 and p["metric"] == "regret"]
        intervals = []
        for comparator in (RULE, EARLY):
            rec, = [p for p in base if p["baseline"] == comparator]
            low, high = rec["interval"]
            intervals.append(f"$[{low:.5f}, {high:.5f}]$")
        yield row(s.name, *intervals, "Pass" if s.scores["primary_pass"] else "Fail")


def audit_rows(studies):
    for s in studies:
        a = s.audit
        screen, full = a["screen_wall_s"], a["training_wall_s"]
        yield row(s.name, a["runs"], a["forecasts"], f"{a['training_targets']/1e6:.2f}",
                  f"{screen:.1f}", f"{full:.1f}", rf"{100*screen/full:.1f}\%",
                  f"{a['query_s']:.2f}", f"{a['test_wall_s']:.1f}")


def retention_rows(studies):
    for s in studies:
        races = [s.best_race(k).split("_", 1)[1].replace("_", "/") for k in (1, 2)]
        yield row(s.name, s.scores["n"], *[s.kept(m) for m in COMPETITORS], *races)


def path_rows(studies):
    for s in studies:
        m = s.paths["metrics"]
        errors = [f"{m['traj_'+name]['path_mae']:.4f}"
                  for name in ("last", "power", "recipe", "neighbor_gain", "blend")]
        blend = m[BLEND]
        yield row(s.name, s.audit["runs"], *errors, f"{blend['terminal_mae']:.4f}",
                  blend["terminal_within_5pct_ppl"], blend["path_within_5pct_ppl"],
                  f"{s.endpoint_kept}/{s.scores['n']}")


def path_chart(studies):
    """Training fraction versus blend MAE, keeping replays apart from issued paths."""
    yield r"\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\footnotesize}]"
    for col, group in enumerate((studies[:2], studies[2:])):
        if not group:
            continue
        values = [s.paths["metrics"][BLEND]["mae_by_horizon"] for s in group]
        maximum = max(map(max, values))
        step = next(i for i in (.01, .02, .025, .05, .1, .15, .2, .25, .5, 1, 2, 5) if 4*i >= maximum)
        unit = .58 / step
        yield rf"\begin{{scope}}[xshift={6.75*col}cm]"
        for j in range(5):
            yield rf"\draw[black!14] (0,{j*.58:.2f})--(5.5,{j*.58:.2f});"
            yield rf"\node[left] at (0,{j*.58:.2f}) " + "{" + f"{j*step:.3f}".rstrip("0").rstrip(".") + "};"
        for j in range(4):
            x = 5.5*j/3
            yield rf"\node[below] at ({x:.4f},0) " + "{" + rf"{25*(j+1)}\%" + "};"
        yield r"\draw[black!45] (0,2.32)--(0,0)--(5.5,0);"
        for j, (s, path) in enumerate(zip(group, values)):
            style = "ocean" if j == 0 else "copper,dashed"
            label = ("Replay " if col == 0 else "Issued ") + s.name
            yield rf"\draw[{style},line width=1pt] ({.35+2.75*j},2.68)--({1.05+2.75*j},2.68);"
            yield rf"\node[right] at ({1.05+2.75*j},2.68) " + "{" + label + "};"
            trace = "--".join(f"({5.5*i/15:.4f},{v*unit:.4f})" for i,v in enumerate(path))
            yield rf"\draw[{style},line width=1pt] {trace};"
        yield r"\end{scope}"
    yield r"\end{tikzpicture}"


def meta(studies):
    pending = PANELS[len(studies):]
    n = sum(s.scores["n"] for s in studies)
    screening = sum(s.audit["screen_wall_s"] for s in studies)
    full = sum(s.audit["training_wall_s"] for s in studies)
    issued = studies[2:]
    within = sum(s.paths["metrics"][BLEND]["path_within_5pct_ppl"] for s in issued)
    issued_total = sum(s.audit["runs"] for s in issued)
    points = sum(s.paths["metrics"][BLEND]["points_within_5pct_ppl"] for s in issued)
    endpoint = sum(s.paths["metrics"][BLEND]["terminal_within_5pct_ppl"] for s in issued)
    path_sum = sum(s.paths["metrics"][BLEND]["path_mae"]*s.audit["runs"] for s in issued)
    local_wins = sum(s.measure(LOCAL, 1) < s.measure("race", 1) for s in issued)
    vote_wins = sum(s.measure(VOTE) < s.measure("race") for s in issued)
    challenge = (rf"Across C and D, retrieval beat the best race at 40\% of targets in "
                 rf"{local_wins} of 2 series. The vote did so at 60\% in {vote_wins} of 2."
                 if len(issued) == 2 else "A complete comparison on C and D is pending.")
    count = len(studies)
    values = {
        "SeriesCount": count,
        "TransferRuns": n*4,
        "TransferMenus": n,
        "PassCount": sum(s.scores["primary_pass"] for s in studies),
        "WinsEarly": sum(s.measure(SPLIT) < s.measure(EARLY) for s in studies),
        "WinsRecipe": sum(s.measure(LOCAL,1) < s.measure(STATIC,1) for s in studies),
        "WinsVote": sum(s.measure(VOTE) < s.measure(RULE) for s in studies),
        "WinsBestRace": sum(s.measure(SPLIT) < s.measure("race") for s in studies),
        "CheaperResult": (rf"In C, the split predictor passed the declared test, yet recipe retrieval "
                          rf"had lower regret ({issued[0].measure(STATIC):.5f} versus "
                          rf"{issued[0].measure(SPLIT):.5f}) on a smaller budget."
                          if issued else ""),
        "TimingShare": rf"{100*screening/full:.1f}\%",
        "TotalSeconds": f"{full:,.0f}",
        "ScreenSeconds": f"{screening:,.0f}",
        "TotalTargets": f"{sum(s.audit['training_targets'] for s in studies)/1e6:,.2f}",
        "ChallengeResult": challenge,
        "IssuedDetail": (rf"The median had path MAE {path_sum/issued_total:.4f} on {issued_total} runs. "
                         rf"It met the tolerance at {points:,} of {16*issued_total:,} future observations, "
                         rf"at the endpoint of {endpoint} runs and at all 16 checks on {within} runs."
                         if issued else "Prospective results are pending."),
        "IssuedPrecision": (rf"A five-model median forecast stayed within 5\% of byte perplexity at "
                            rf"all 16 future checks on {within} of {issued_total} prospective runs."
                            if issued else "Prospective trajectory evaluation is pending."),
        "Pending": (r"\textbf{Interim analysis.} Awaiting audits for " + " and ".join(pending)
                    + r". Blank cells mark missing results.\par" if pending else ""),
    }
    for name, value in values.items():
        yield r"\newcommand{" + "\\" + name + "}{" + str(value) + "}"


def build(panels):
    check(tuple(panels) in (PANELS[:2], PANELS[:3], PANELS), "Expected A B, A B C or A B C D")
    studies = [audited(ROOT / letter) for letter in panels]
    out = {}
    for name, render in (("meta", meta), ("decisions", decision_rows), ("paired", paired_rows),
                         ("timing", audit_rows), ("kept", retention_rows), ("paths", path_rows),
                         ("chart", path_chart)):
        out["portfolio-"+name+".tex"] = "\n".join(render(studies)) + "\n"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the generated LaTeX fragments")
    parser.add_argument("--panels", nargs="+", default=PANELS, help="Use only audited panels, starting at A")
    args = parser.parse_args()
    generated = build(args.panels)
    for name, contents in generated.items():
        path = HERE / "generated" / name
        if args.write:
            path.write_text(contents, encoding="utf-8")
        check(path.read_text(encoding="utf-8") == contents, "Stale paper fragment " + name)
    print(f"Verified {len(generated)} fragments from " + ", ".join(args.panels))


if __name__ == "__main__":
    main()
