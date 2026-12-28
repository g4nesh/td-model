"""Generate the F comparison from the separately held-out experiment."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "reports/portfolio-2026-12-27"
OUTPUT = ROOT/"generated/cross-results.tex"
LABELS = {
    "direct_rp_fixed_14": "Direct extremes",
    "early": "Early validation",
    "gap_ratio": "Gap ratio",
    "reversal_split": "Original split",
    "traj_progress": "Progress (primary)",
    "traj_split": "Split path (secondary)",
    "progress_vote": "Progress and original split vote",
    "progress_plus_reversal_split": "Progress then original split",
    "progress_plus_rp_local": "Progress then retrieval",
}


def table():
    study = json.loads((DATA/"followup.json").read_text())["cross"]
    assert study["settings"]==8 and study["menus"]==16
    scores = json.loads((DATA/"F/scores.json").read_text())["metrics"]["2"]
    rows = []
    for key, label in LABELS.items():
        values = scores[key]
        assert values == study["metrics"][key+"/2"]
        rows.append(rf"{label} & {values['fraction']:.0%} & {16*values['retained']:.0f} & "
                    rf"{values['regret']:.5f} & $ {values['test_difference']:+.5f}$ \\")
    body = "\n".join(rows).replace("%", r"\%")
    s, p, base = [scores[k] for k in ("traj_split","traj_progress","direct_rp_fixed_14")]
    lower = min(base["regret"],scores["early"]["regret"])
    assert study["progress_pass"] == (p["regret"] < min(lower,scores["reversal_split"]["regret"])
                                        and p["test_difference"] <= .005)
    secondary = s["regret"] < lower and s["test_difference"] <= base["test_difference"]
    def status(flag):
        return "met" if flag else "missed"
    return r"""\begin{table}[ht]
\centering
\caption{Joint transfer on F. Sixteen comparisons, two rates completed. The last three combinations are exploratory. The vote sums ranks, breaking ties by progress. Sequential pairs keep the progress leader and the first distinct candidate from the second ranking.}
\label{tab:joint}
\small
\begin{tabular*}{.94\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
Choice & Targets & Kept & $\regret_2$ & $D_2$\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular*}
\end{table}
""" + f"The progress predictor {status(study['progress_pass'])} its joint criterion. " \
       + f"The split path forecast {status(secondary)} its separate criterion. " \
       + "Both decisions cover only two texts and two architectures.\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        OUTPUT.write_text(table())
    elif OUTPUT.read_text()!=table():
        raise SystemExit("F results differ from the issued evaluation")
