"""Render the two prespecified methods' error by forecast step and learning rate."""
import argparse
from pathlib import Path
from tdmodel.horizon_metrics import check, read


def render(metrics):
    pop = metrics["population"]
    scores = metrics["descriptive_scores"]["all"]
    primary = metrics["prespecified_comparisons"]["primary_frozen_vs_recipe_mean"]
    steps, rates = pop["scored_steps"], primary["recipe_rates"]
    deltas = primary["by_schedule"]["all"]["trajectory_mae"]["per_recipe_gain"]
    series = {m: scores[m]["all"]["per_query_mae"] for m in ("recipe_mean", "frozen_20")}
    check(len(rates) == len(deltas) == 12 and len(steps) == 16, "Wrong study grid")
    check(all(len(s) == len(steps) and min(s) >= 0 and max(s) <= .1 for s in series.values())
          and max(map(abs, deltas)) <= .025, "Adjust chart scales for new data")
    ink, muted, teal, red = "#142f40", "#4e6572", "#05786a", "#b54d32"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 440" role="img" aria-labelledby="title desc">',
           '<title id="title">Frozen 20% forecast compared with historical recipe means</title>',
           '<desc id="desc">The frozen forecast reduces early loss error. The two curves converge later. '
           'Six learning rates favor each method.</desc>',
           '<rect width="960" height="440" rx="14" fill="#f7faf9"/>',
           '<g font-family="system-ui,sans-serif" font-variant-numeric="tabular-nums">']

    def label(x, y, text, size=13, color=ink, weight=450, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    def line(x1, y1, x2, y2, color="#dae4e4", w=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>')

    label(28, 38, "Where the forecast helped", 22, ink, 700)
    label(28, 61, "Mean absolute error in validation loss, nats per byte", 13, muted)
    label(540, 38, "How much each rate gained", 20, ink, 700)
    label(540, 61, "Recipe error minus frozen error, averaged over 8 runs", 13, muted)
    line(513, 25, 513, 414)
    for i in range(6):
        y = 354 - 48*i
        line(75, y, 477, y)
        label(64, y+5, f"{.02*i:.2f}", 13, muted, anchor="end")
    for step in (200, 320, 440, 560, 680, 800):
        x = 75+402*(step-200)/600
        label(x, 377, step, 13, muted, anchor="middle")
    label(276, 407, "Training step", 14, muted, anchor="middle")
    for m, color, x, name in (("recipe_mean", muted, 74, "Recipe mean"), ("frozen_20", teal, 248, "Frozen 20%")):
        line(x, 85, x+24, 85, color, 3)
        label(x+32, 89, name, 14, color, 650)
        points = [(75+402*i/15,354-v*2400) for i,v in enumerate(series[m])]
        path = ' '.join(f"{x:.2f},{y:.2f}" for x,y in points)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{path}"/>')
        for x, y in points:
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.2" fill="{color}"/>')
    label(540, 90, "Peak LR", 12, muted, 600)
    label(725, 90, "0", 12, muted, 600, anchor="middle")
    label(932, 90, "MAE gain", 12, muted, 600, "end")
    line(725, 100, 725, 384, muted)
    for i,(lr,gain) in enumerate(zip(rates,deltas,strict=True)):
        y = 110+24*i
        color = teal if gain >= 0 else red
        label(540,y+5,f"{lr:.6f}",13,ink)
        line(725, y, f"{725+gain*5400:.2f}", y, color, 10)
        label(932,y+5,f"{gain:+.5f}",13,color,650,"end")
    label(540, 411, "← Recipe mean better", 13, red, 600)
    label(932, 411, "Frozen forecast better →", 13, teal, 600, "end")
    return '\n'.join([*svg, '</g></svg>', ''])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    print(render(read(args.metrics)), end="")
