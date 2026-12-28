"""Generate a compact vector comparison from audited deployment decisions."""
from __future__ import annotations
import csv
from html import escape
from pathlib import Path
from statistics import mean
import sys

from scripts.agent_bank import CORPORA
from scripts.agent_search import POLICIES, PRIMARY
from tdmodel.horizon_metrics import check

LABELS = {
    "qwen": "Qwen · rank at 20%",
    "qwen_direct": "Qwen · first two proposals",
    "high_recipe": "Plan only + highest rate",
    "extremes": "Lowest + highest rate",
    "all": "Qwen · finish all four",
    "halving": "Successive halving",
    "high_rp_local": "Local match + highest rate",
    "early": "Early validation",
    "gap_ratio": "Gap ratio",
    "reversal_split": "Split reversal",
    "traj_progress": "Training progress",
    "traj_blend": "Curve blend",
    "rp_local": "Local match",
    "rp_local_hedge": "Local match · hedge",
    "rp_paired": "Paired regression",
    "rp_vote": "Rank vote",
    "rp_local_curves": "Local curves",
    "fusion75_gap_ratio": "Gap ratio + Qwen · 75/25",
    "fusion75_traj_progress": "Progress + Qwen · 75/25",
    "rank50_rp_local": "Local rank + Qwen · 50/50",
    "grid": "Fixed grid · no agent"
}
BOOKS = ("Grant", "Ulysses", "Germinal", "Honglou", "Sposi", "Kant", "Federalist", "Maias")


def svg(rows, cap=600):
    data = {(r["policy"], r["dataset"]): r for r in rows if int(r["cap"]) == cap}
    check(set(data) == {(k, d) for k in POLICIES for d in CORPORA}, "Incomplete figure")
    def value(k, d, f="test"):
        return float(data[k, d][f])
    def average(k, f):
        return mean(value(k, d, f) for d in CORPORA)
    def delta(k, d):
        return 1000*(value(k, d)-value("qwen", d))
    ink, mid = "#152c42", "#466074"
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1300 966" width="1300" height="966">',
             '<title>Paired test loss versus Qwen3-32B screening across eight texts</title>',
             '<rect width="1300" height="966" fill="white"/>',
             '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">']
    def text(x, y, body, size=15, color=ink, weight=400, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(body))}</text>')
    def box(x, y, w, h, fill, tip=""):
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}">'
                     f'<title>{escape(tip)}</title></rect>')
    text(30, 39, "Which searches beat Qwen’s own 20% screen?", 28, weight=700)
    text(30, 70, "Fresh-seed test loss by book   /   Difference in thousandths of a nat per byte   /   Lower is better", 17, mid)
    for i, (color, title) in enumerate([("#087266","Lower loss"), ("#e8eef1","Tie"), ("#b9462e","Higher loss")]):
        x = (30, 165, 253)[i]
        box(x, 90, 18, 15, color)
        text(x+25, 103, title, 14, mid)
    text(1267, 103, f"Each search has up to {cap} GPU seconds plus 75 for retraining and test", 14, mid, anchor="end")
    text(30, 140, "Strategy", 15, mid, 700)
    for j, book in enumerate(BOOKS):
        text(314+77*j, 140, book, 13, mid, 700, "middle")
    for x, name in [(939,"Mean Δ"),(1034,"Test loss"),(1134,"Cost ($)"),(1265,"LM tokens")]:
        text(x,140,name,14,mid,700,"end")
    for i, k in enumerate(sorted(POLICIES, key=lambda m:(average(m,"test"), average(m,"usd")))):
        y = 151+34*i
        highlight = k in (PRIMARY, "qwen")
        box(22, y, 1256, 33, "#e0eaf2" if highlight else ("#f5f8fa" if i%2 == 0 else "#ffffff"))
        text(30, y+22, LABELS[k]+(" *" if k == PRIMARY else ""), 15, ink, 700 if highlight else 400)
        for j, d in enumerate(CORPORA):
            v = delta(k, d)
            shade = min(1., abs(v)/10)
            tip = f"{LABELS[k]} on {BOOKS[j]} • test {value(k,d):.6f} • peak LR {value(k,d,'lr')}"
            start = (222,244,239) if v < 0 else (252,232,222)
            end = (8,114,102) if v < 0 else (185,70,46)
            color = "#%02x%02x%02x" % tuple(round(a+(b-a)*shade) for a,b in zip(start,end))
            box(276+77*j, y+1, 75, 31, color if v else "#e8eef1", tip)
            num = "–" if v == 0 else (f"{v:+.1f}" if abs(v)<100 else f"{v:+.0f}")
            text(314+77*j,y+22,num,14,"#ffffff" if shade>.68 else ink,400,"middle")
        lm = average(k,"input_tokens")+average(k,"output_tokens")
        for x, val in [(939,f'{mean(delta(k,d) for d in CORPORA):+.2f}'),
                       (1034,f'{average(k,"test"):.5f}'), (1134,f'{average(k,"usd"):.4f}'),
                       (1265,f'{lm:,.0f}')]:
            text(x,y+22,val,15,ink,700 if highlight else 400,"end")
    text(30,899,"* Preselected predictor. All strategies except the fixed grid use Qwen3-32B proposals. Ties use the same measured outcome.",15,mid)
    text(30,924,"Right columns show means per book. Cost includes one fresh deployment at the allocated A100 rate. LM tokens include input and output.",15,mid)
    text(30,949,"The 300 and 450 second views truncate the original searches at completed rounds. Each book contributes one paired comparison.",15,mid)
    return "\n".join([*lines, "</g></svg>"])+"\n"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root/"decisions.csv").open() as f:
        rows = list(csv.DictReader(f))
    for cap in (300, 450, 600):
        (root/f"comparison-{cap}.svg").write_text(svg(rows, cap))
