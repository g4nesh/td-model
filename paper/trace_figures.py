"""Rebuild the preprint figures from the public, frozen ledgers.

Run from the checkout with Python 3.10+ and Matplotlib. PDFs are vector
artwork for LaTeX. The same rendering at 360 dpi is used in Word and on GitHub.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
MATCH = ROOT / "reports/gap-match-2026-12-27"
RECIPE = ROOT / "reports/recipe-2027-01-01"
OUT = PAPER / "generated"
INK, SLATE, GUIDE = "#192732", "#465865", "#d7dfe3"
BLUE, ORANGE = "#086888", "#ad451a"


def read(path):
    return json.loads(path.read_bytes())


def canvas(height, left, right, bottom, top):
    fig = Figure(figsize=(5.5, height))
    ax = fig.add_axes([left, bottom, right-left, top-bottom])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0, pad=4)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"trace-{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"trace-{name}.png", dpi=360)


def reversal():
    """Compare the two schedules at their actual validation checkpoints."""
    plan = read(MATCH / "plan.json")["rows"]
    gate = read(MATCH / "gate.json")["rankings"]
    issued = read(MATCH / "issued.json")
    curves = read(MATCH / "trajectories.json")["validation"]
    flat, cosine = (gate[key]["G021"][0] for key in ("llm", "llm_advice"))
    assert (flat, cosine) == ("G021b", "G021c")
    assert (plan[flat]["schedule"], plan[cosine]["schedule"]) == ("flat", "cosine")
    for key in set(plan[flat]) - {"schedule", "run_id"}:
        assert plan[flat][key] == plan[cosine][key]
    for rid in (flat, cosine):
        assert len(curves[rid]) == 21 and plan[rid]["steps"] == 4800
        assert issued["inputs"][rid]["validation"] == curves[rid][:5]
    xs = [i*240 for i in range(21)]
    ys = [c-f for c, f in zip(curves[cosine], curves[flat])]
    fore = issued["forecasts"]["gap_ensemble"]
    pred = fore[cosine]["validation"] - fore[flat]["validation"]
    assert ys[4] > 0 > ys[-1] > pred

    fig, ax = canvas(1.78, .104, .771, .235, .865)
    ax.set(xlim=(0, 4800), ylim=(-.064, .023))
    ax.set_xticks([0, 960, 1920, 2880, 3840, 4800], ["0", "960", "1,920", "2,880", "3,840", "4,800"])
    ax.set_xlabel("Training step", labelpad=3)
    ax.set_yticks([-.06, -.04, -.02, 0, .02])
    ax.yaxis.set_major_formatter(FuncFormatter(signed))
    ax.grid(axis="y", color=GUIDE, lw=.48)
    ax.axvspan(0, 960, color="#e3eff2", zorder=0)
    ax.axhline(0, color=SLATE, lw=.8)
    ax.axvline(960, color=SLATE, lw=.85, ls=(0, (3, 2)))
    ax.plot(xs, ys, lw=1.35, color=BLUE, marker="o", ms=2.9, mew=0, clip_on=False)
    ax.plot(960, ys[4], "o", color=BLUE, markersize=5.2, mec="white", mew=.65)
    ax.text(0, 1.075, "Validation loss difference (cosine − steady)", va="bottom",
            transform=ax.transAxes, weight="bold", fontsize=8.2)
    ax.text(480, -.028, "First\n20%", color=SLATE, ha="center", va="center", fontsize=7.7)
    ax.text(3200, .011, "Steady rate leads", ha="center", va="center", color=SLATE)
    ax.text(1920, -.05, "Cosine decay leads", ha="center", va="center", color=BLUE)
    for val, name, color, marker, dy in (
        (ys[-1], "Actual", BLUE, "o", 7.5), (pred, "Forecast", ORANGE, "D", -6.5)
    ):
        ax.plot(4800, val, marker=marker, color=color, ms=4.7, mew=.55,
                mec="white", clip_on=False, zorder=5)
        ax.annotate(f"{name}  {val:+.3f}".replace("-", "−"), (4800, val), xytext=(9, dy),
                    textcoords="offset points", color=color, va="center", weight="bold", fontsize=7.4,
                    arrowprops=dict(arrowstyle="-", lw=.75, color=color, shrinkA=1, shrinkB=3))
    save(fig, "reversal")


def signed(x, pos):
    return f"{x:+.2f}".replace("-", "−") if x else "0"


def revisions():
    """Pair the two training spans, using each book once per length."""
    catalog = read(ROOT / "catalog/recipe-20270101/sources.json")
    titles = {str(r["ebook"]): r["title"] for r in catalog}
    titles.update({"1259": "Twenty Years After", "286": "Laddie", "1661": "Sherlock Holmes"})
    by_book = {}
    with (RECIPE / "stability.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["experiment"], r["arm"]) != ("revise", "projected"):
                continue
            group = by_book.setdefault(r["book"], {})
            assert r["reuse"] not in group
            change = mean(float(r[s]) - float(r["qwen_"+s]) for s in ("first", "second"))
            assert abs(change-float(r["difference"])) < 1e-12
            group[r["reuse"]] = change
    assert len(by_book) == 12 and all(set(v) == {"high", "low"} for v in by_book.values())
    books = sorted(by_book, key=lambda book: by_book[book]["high"])
    fig, ax = canvas(2.44, .323, .983, .171, .882)
    ax.set_yticks(range(12), [titles[book] for book in books], fontstyle="italic", fontsize=7.25)
    ax.set(xlim=(-1.5, .30), ylim=(11.6, -.6))
    ax.set_xticks([-1.5, -1, -.5, 0, .25], ["−1.50", "−1.00", "−0.50", "0", "+0.25"])
    ax.grid(axis="x", color=GUIDE, lw=.52)
    ax.axvline(0, lw=.9, color=SLATE)
    ax.set_xlabel("Change in test loss with advice (nats per byte)", labelpad=3)
    marks = [("high", "Short extract", "o", BLUE), ("low", "Longer extract", "^", ORANGE)]
    for row, book in enumerate(books):
        pair = by_book[book]
        assert -1.5 < pair["high"] < 0 < pair["low"] < .30
        ax.plot([pair["high"], pair["low"]], [row, row], lw=.8, color="#9bacb6", zorder=1)
        for k, _, marker, color in marks:
            ax.plot(pair[k], row, marker=marker, color=color, ms=4.7, mec="white", mew=.4)
    handles = [Line2D([], [], ls="none", marker=m, ms=5.3, color=c, label=name)
               for _, name, m, c in marks]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.648, 1), ncol=2,
               frameon=False, handlelength=1.1, handletextpad=.35, borderaxespad=.15)
    save(fig, "revision")


if __name__ == "__main__":
    with mpl.rc_context({"font.size": 7.6, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": SLATE, "ytick.color": SLATE}):
        reversal()
        revisions()
