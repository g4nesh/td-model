"""Plot paired loss curves for the two-page forecast preprint.

Default: read only the public reports. With --check-private, also verify the
book means against both fresh starts in the restored recipe-design archive.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FormatStrFormatter

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
MATCH = ROOT / "reports/gap-match-2026-12-27"
RECIPE = ROOT / "reports/recipe-2027-01-01"
CURVES = RECIPE / "revision-validation.csv"
STEPS = tuple(range(0, 1601, 80))
ARMS = ("keep", "qwen", "projected")
STYLES = {
    "keep": ("#0B7A60", (0, (5, 1.5, 1.1, 1.5))),
    "qwen": ("#1B63AA", "-"),
    "projected": ("#D64420", (0, (3.3, 1.9))),
}


def read(path):
    return json.loads(path.read_bytes())


def ledger():
    with (RECIPE / "stability.csv").open() as f:
        rows = [r for r in csv.DictReader(f)
                if r["experiment"] == "revise" and r["arm"] in ARMS]
    assert len(rows) == 72 and len({(r["task"], r["arm"]) for r in rows}) == 72
    return rows


def from_receipts():
    """Take one mean validation trajectory per book, length and policy."""
    root = ROOT / "runs" / RECIPE.name
    for r in ledger():
        fit = r["fit"]
        folder = "refit" if "-F" in fit else "extra"
        samples = []
        for group, name, seed in [(folder, fit, "first"), ("repeat", fit+"-R", "second")]:
            rec = read(root / group / f"{name}.json")
            assert rec["status"] == "completed" and rec["row"]["test"]
            assert rec["row"]["id"] == name and rec["row"]["task"] == r["task"]
            assert rec["row"]["train_bytes"] == {"high": 65536, "low": 393216}[r["reuse"]]
            assert rec["test"] == float(r[seed])  # identity check only
            assert tuple(rec["probes"]["grid"]) == STEPS
            curve = rec["probes"]["validation"]
            assert len(curve) == len(STEPS) and all(math.isfinite(x) for x in curve)
            assert [curve[STEPS.index(x)] for x in rec["grid"]] == rec["validation"]
            samples.append(curve)
        yield (r["book"], r["reuse"], r["arm"], fit, *map(mean, zip(*samples, strict=True)))


def revisions():
    """Aggregate over 12 books, after averaging the two starts within each."""
    with CURVES.open() as f:
        reader = csv.reader(f)
        assert next(reader) == ["book", "reuse", "arm", "fit", *map(str, STEPS)]
        data = list(reader)
    groups = {}
    for record, row in zip(ledger(), data, strict=True):
        book, reuse, arm, fit, *values = row
        assert row[:4] == [record[k] for k in ("book", "reuse", "arm", "fit")]
        assert len(values) == len(STEPS)
        group = groups.setdefault((reuse, arm), {})
        assert book not in group
        group[book] = list(map(float, values))
    for samples in groups.values():
        assert len(samples) == 12 and samples.keys() == groups["high", "keep"].keys()
    for reuse in ("high", "low"):
        curves = []
        for arm, label in zip(ARMS, ("Draft", "Qwen", "Advised"), strict=True):
            series = list(zip(*groups[reuse, arm].values(), strict=True))
            curves.append((arm, label, [mean(v) for v in series],
                           [stdev(v)/math.sqrt(len(v)) for v in series]))
        yield curves


def schedules():
    plan = read(MATCH / "plan.json")["rows"]
    gate = read(MATCH / "gate.json")["rankings"]
    issued = read(MATCH / "issued.json")
    curves = read(MATCH / "trajectories.json")
    flat, cosine = (gate[key]["G021"][0] for key in ("llm", "llm_advice"))
    assert (flat, cosine) == ("G021b", "G021c")
    assert (plan[flat]["schedule"], plan[cosine]["schedule"]) == ("flat", "cosine")
    for key in set(plan[flat]) - {"schedule", "run_id"}:
        assert plan[flat][key] == plan[cosine][key]
    for key in ("train", "validation"):
        for run in (flat, cosine):
            assert plan[run]["steps"] == 4800 and len(curves[key][run]) == 21
            assert issued["inputs"][run][key] == curves[key][run][:5]
        yield [("qwen", "Steady", curves[key][flat], None),
               ("projected", "Cosine", curves[key][cosine], None)]


def frame(ax, small=False):
    ax.set_axisbelow(True)
    ax.tick_params(which="major", length=2.0 if small else 2.6, width=.62,
                   pad=1.7 if small else 2.4, labelsize=6.35 if small else 8.1)
    ax.grid(True, ls=(0, (2.0, 1.9)), color="#cecece", lw=.58)
    for spine in ax.spines.values():
        spine.set(color="#515151" if small else "#333333", linewidth=.65 if small else .76)


def panel(fig, side, curves, steps, ylabel, title, main_y, ticks, zoom_y, zoom_ticks):
    # All series start at the first post-update evaluation. The untrained point
    # is available in the source and excluded from both panels identically.
    x, y, width, height = .072 + .503*side, .278, .407, .700
    ax = fig.add_axes([x, y, width, height])
    frame(ax)
    ax.set_xlim(0, steps[-1]*1.027)
    ax.set_xticks(steps[::5])
    ax.set_ylim(*main_y)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("Training step", fontsize=9.0, labelpad=2.4)
    ax.set_ylabel(ylabel, fontsize=9.0, labelpad=2.1)
    fig.text(x+width/2, .019, title, ha="center", va="bottom", fontsize=9.25)

    left, right = steps[-5], steps[-1]
    margin = (right-left)*.055
    inset = ax.inset_axes([.572, .58, .393, .37], zorder=5)
    frame(inset, True)
    inset.set_xlim(left-margin, right+margin)
    inset.set_ylim(*zoom_y)
    inset.set_xticks([left, steps[-3], right])
    inset.set_yticks(zoom_ticks)
    inset.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for label in [*inset.get_xticklabels(), *inset.get_yticklabels()]:
        label.set_bbox(dict(facecolor="white", edgecolor="none", pad=.25))

    for key, label, avg, se in curves:
        color, style = STYLES[key]
        for target, start in ((ax, 1), (inset, len(steps)-5)):
            xs, ys = steps[start:], avg[start:]
            if se is not None:
                lo, hi = ([m+sign*s for m, s in zip(ys, se[start:], strict=True)]
                          for sign in (-1, 1))
                target.fill_between(xs, lo, hi, color=color, alpha=.145, linewidth=0, zorder=2)
            target.plot(xs, ys, color=color, ls=style, label=label, zorder=3,
                        lw=1.42 if target is ax else 1.09, solid_capstyle="round")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(.096, .982), framealpha=1,
                       fancybox=False, edgecolor="#c1c1c1", borderpad=.35, fontsize=7.35,
                       handlelength=2.05, handletextpad=.5, labelspacing=.25)
    legend.get_frame().set_linewidth(.64)
    ax.add_patch(Rectangle((left, zoom_y[0]), right-left, zoom_y[1]-zoom_y[0],
                           fc="none", ec="#666666", lw=.7, zorder=4))
    for xx in (left, right):
        # Leave the inset tick labels clear of the callout leaders.
        ax.add_artist(ConnectionPatch((xx, zoom_y[1]), (xx, zoom_y[0]), ax.transData,
                                      inset.transData, axesA=ax, axesB=inset, shrinkB=11.0,
                                      ls=(0, (2.4, 1.9)), color="#888888", lw=.65, zorder=2.5))


def save(fig, name):
    out = PAPER / "generated" / f"trace-{name}"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(out.with_suffix(".png"), dpi=480)


def draw():
    fig = Figure(figsize=(5.5, 2.11))
    for side, curves in enumerate(schedules()):
        panel(fig, side, curves, tuple(range(0, 4801, 240)),
              ("Training loss", "Validation loss")[side],
              ("(a) Training text", "(b) Held-out text")[side],
              (1.46, 2.89), [1.6, 1.9, 2.2, 2.5, 2.8],
              (1.51, 1.65), [1.54, 1.58, 1.62])
    save(fig, "reversal")

    fig = Figure(figsize=(5.5, 2.11))
    short, long = revisions()
    panel(fig, 0, short, STEPS, "Validation loss", "(a) Short extracts",
          (1.40, 4.50), [1.5, 2, 2.5, 3, 3.5, 4], (1.65, 2.77), [1.8, 2.2, 2.6])
    panel(fig, 1, long, STEPS, "Validation loss", "(b) Longer extracts",
          (1.32, 2.68), [1.4, 1.7, 2, 2.3, 2.6], (1.36, 1.63), [1.4, 1.5, 1.6])
    save(fig, "revision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-private", action="store_true")
    if parser.parse_args().check_private:
        with CURVES.open() as f:
            rows = csv.reader(f)
            next(rows)
            for row, calculated in zip(rows, from_receipts(), strict=True):
                assert row == list(map(str, calculated)), row[:4]
        print("Matched all 72 book means to 144 final fits.")
    with mpl.rc_context({"font.family": "STIXGeneral", "font.size": 8.2, "pdf.fonttype": 42,
                         "axes.facecolor": "white", "figure.facecolor": "white"}):
        draw()
