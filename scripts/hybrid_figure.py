"""Draw the two transfer experiments from aggregate reports, without raw runs.

    python -m scripts.hybrid_figure REPORT

Reads REPORT/{metrics,double}.json and exclusively creates REPORT/transfer.svg.
The horizon columns are separate cohorts, not paired observations. No fit,
method selection, inferred missing measurement, or uncertainty estimate occurs.
"""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import math
from pathlib import Path


ARCHITECTURES = ("gru", "lstm", "tcn")
METHODS = (
    ("hybrid_primary", "Fixed hybrid"),
    ("frozen_20", "Frozen 20%"),
    ("pca", "PCA"),
    ("recipe_1600", "1,600-step mean"),
    ("reference_decay", "Reference decay"),
    ("hybrid_state", "State hybrid"),
    ("doubled_lr_clock", "LR clock"),
    ("joint_offset", "Joint alignment"),
)
METRICS = (("trajectory_mae", "Full future trajectory", "Mean absolute error across all 16 future queries"),
           ("endpoint_mae", "Endpoint validation loss", "Mean absolute error at the final query"))
COLORS = ("#2864d7", "#c66320")
WIDTH, HEIGHT = 1520, 1316


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compact(value):
    """Readable labels that never round a positive tiny measurement to zero."""
    if value == 0:
        return "0"
    if .01 <= value < 100:
        return f"{value:.3f}"
    if .001 <= value < .01:
        return f"{value:.4f}"
    return f"{value:.3g}"


def axis_limit(values):
    maximum = max(values, default=0.)
    if maximum == 0:
        return 1.
    exponent = math.floor(math.log10(maximum))
    scale = 10. ** exponent
    for factor in (1., 2., 2.5, 5., 10.):
        if factor * scale >= maximum:
            return factor * scale
    raise ValueError("Cannot scale measurements")


def extract(reports):
    """Validate the aggregate cells needed by the comparison figure."""
    values = {}
    for index, (report, horizon) in enumerate(zip(reports, (1600, 3200))):
        population = report.get("population", {})
        require(population.get("horizon") == horizon, f"Expected {horizon}-step report")
        require(population.get("cutoff") == horizon // 5, "Expected 20% observation cutoff")
        require(population.get("query_steps") == list(range(horizon // 4, horizon + 1, horizon // 20)),
                "Unexpected future-query grid")
        require(set(population.get("architectures", [])) == set(ARCHITECTURES), "Architecture coverage differs")
        per_arch = population.get("runs_per_architecture")
        require(type(per_arch) is int and per_arch > 0, "Missing architecture run count")
        for architecture in ARCHITECTURES:
            cells = report.get("methods_by_scope", {}).get(architecture, {})
            for method, _ in METHODS:
                if method not in cells:
                    require(method == "doubled_lr_clock" or (method=="joint_offset" and index==0), f"Missing {architecture}/{method} at {horizon}")
                    continue
                if index == 1:
                    require(method in population.get("live_methods", []), f"{method} is not a live doubled forecast")
                cell = cells[method].get("all", {})
                require(cell.get("runs") == per_arch, f"Wrong run count for {architecture}/{method}")
                for metric, _, _ in METRICS:
                    value = cell.get(metric)
                    require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
                            f"Invalid {architecture}/{method}/{metric}")
                    values[index, architecture, method, metric] = float(value)
        optional = ["doubled_lr_clock" in report["methods_by_scope"][a] for a in ARCHITECTURES]
        require(all(optional) or not any(optional), "Doubled-clock architecture coverage differs")
    require(reports[1].get("status") == "passed", "Doubled report audit has not passed")
    return values


def render(short, doubled, provenance=None):
    reports = (short, doubled)
    values = extract(reports)
    methods = [item for item in METHODS if any(key[2] == item[0] for key in values)]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
             '<title id="title">Long-range forecast accuracy at 1,600 and 3,200 steps</title>',
             '<desc id="desc">Grouped bars compare validation-loss mean absolute errors for fixed methods across GRU, LSTM and TCN. Blue is 1,600 steps and orange is 3,200 steps. Lower is better. Horizons use different target cohorts. Missing measurements are shown as dashes.</desc>',
             '<style>text{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;fill:#172435} .muted{fill:#607085} .value{font-variant-numeric:tabular-nums} .grid{stroke:#e4eaf2;stroke-width:1}</style>',
             f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#f7f9fc"/>']

    def text(x, y, content, size=14, weight=400, color=None, anchor=None, cls=None):
        attrs = f'x="{x}" y="{y}" font-size="{size}" font-weight="{weight}"'
        if color:
            attrs += f' style="fill:{color}"'
        if anchor:
            attrs += f' text-anchor="{anchor}"'
        if cls:
            attrs += f' class="{cls}"'
        parts.append(f'<text {attrs}>{escape(str(content))}</text>')

    text(44, 52, "Long-range forecast accuracy", 32, 700)
    text(44, 83, "Fixed forecasts from a 20% prefix · validation loss error in nats/byte · lower is better", 17, color="#607085")
    for index, horizon in enumerate((1600, 3200)):
        population = reports[index]["population"]
        x = 44 + index * 734
        parts.append(f'<rect x="{x}" y="109" width="714" height="76" rx="12" fill="white" stroke="#e1e7ef"/>')
        parts.append(f'<rect x="{x+20}" y="129" width="7" height="35" rx="3" fill="{COLORS[index]}"/>')
        text(x+42, 141, f"{horizon:,} training steps", 19, 700, COLORS[index])
        rates = population.get("target_rate_groups" if index == 0 else "rate_groups")
        require(type(rates) is int and rates > 0, "Missing rate-group count")
        seeds = population.get("matched_seeds_per_rate" if index == 0 else "seeds_per_rate")
        require(type(seeds) is int and seeds > 0, "Missing seed count")
        text(x+42, 165, f"{population['runs_per_architecture']} runs / architecture · {rates} learning rates · {seeds} seed{'s' if seeds != 1 else ''} / rate · both schedules", 14, color="#607085")

    for metric_index, (metric, title, description) in enumerate(METRICS):
        top = 214 + metric_index * 489
        text(44, top+24, title, 23, 700)
        text(1476, top+23, description, 14, anchor="end", color="#607085")
        maximum = axis_limit([v for key, v in values.items() if key[3] == metric])
        for column, architecture in enumerate(ARCHITECTURES):
            x, y = 44+484*column, top+43
            parts.append(f'<rect x="{x}" y="{y}" width="464" height="426" rx="12" fill="white" stroke="#e1e7ef"/>')
            text(x+18, y+31, architecture.upper(), 19, 700)
            text(x+446, y+31, "source architecture" if architecture == "gru" else "unseen architecture", 12, anchor="end", color="#607085")
            bar_x, bar_width = x+156, 216
            row_top = y+75
            for tick in range(5):
                tick_x = bar_x+bar_width*tick/4
                parts.append(f'<line x1="{tick_x}" y1="{y+67}" x2="{tick_x}" y2="{row_top+42*len(methods)-4}" class="grid"/>')
                text(tick_x, y+59, compact(maximum*tick/4), 10, anchor="middle", color="#7a8798", cls="value")
            for row, (method, label) in enumerate(methods):
                row_y = row_top+42*row
                if method == "hybrid_primary":
                    parts.append(f'<rect x="{x+9}" y="{row_y-2}" width="446" height="37" rx="5" fill="#edf3ff"/>')
                text(x+18, row_y+22, label, 13, 650 if method == "hybrid_primary" else 400)
                for index, color in enumerate(COLORS):
                    value = values.get((index, architecture, method, metric))
                    bar_y = row_y+6+14*index
                    if value is not None:
                        width = bar_width*(value/maximum)
                        parts.append(f'<rect data-method="{method}" data-architecture="{architecture}" data-metric="{metric}" data-horizon="{1600*(index+1)}" data-value="{value!r}" x="{bar_x}" y="{bar_y}" width="{width:.8f}" height="7" rx="2" fill="{color}"><title>{escape(label)} · {architecture.upper()} · {1600*(index+1):,} steps: {value:.12g} nats/byte</title></rect>')
                    text(x+446, bar_y+7, compact(value) if value is not None else "—", 11, 600, color, "end", "value")

    text(44, 1209, "Read across architectures and compare the colored bars for each method.", 15, 650)
    text(44, 1235, "Both schedules are pooled. Each panel shares a scale across architectures. A dash marks a method outside the sealed panel.", 14, color="#607085")
    text(44, 1259, "The two horizons use different target rates and seeds. Duration effects cannot be isolated from these cohort means.", 14, color="#607085")
    text(44, 1283, "Joint alignment estimates an effective rate and time shift from the prefix. Its 1,600-step offline replay is reported separately.", 13, color="#607085")
    parts.append('<metadata>'+escape(json.dumps({"sources": provenance or {}, "methods": [m for m, _ in methods],
                                                "metric_unit": "nats/byte", "raw_runs_read": False}, sort_keys=True))+'</metadata>')
    parts.append('</svg>')
    return "\n".join(parts)+"\n"


def write_figure(report):
    report = Path(report)
    output = report / "transfer.svg"
    require(not output.exists(), "transfer.svg already exists; preserve it before regenerating")
    contents = [(report/name).read_bytes() for name in ("metrics.json", "double.json")]
    short, doubled = [json.loads(blob) for blob in contents]
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in zip(("metrics.json", "double.json"), contents)}
    parent_hash = doubled.get("provenance", {}).get("parent_metrics_sha256")
    require(parent_hash is None or parent_hash == hashes["metrics.json"], "Doubled report belongs to different parent metrics")
    hashes["renderer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    svg = render(short, doubled, hashes)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(svg)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    try:
        output = write_figure(args.report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot draw transfer figure: {exc}\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
