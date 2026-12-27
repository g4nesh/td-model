"""Generate the paper's first-study tables, examples and exploratory controls.

Run from the repository root with .venv/bin/python -m paper.pilot [--write].
Only --write updates the derived files. No training or network access.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from tdmodel import reversal

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "reports" / "reversal-2026-12-27"
HASHES = {
    "gate": "96890c264a020e0951ebf1522e615ac2b65dbc77035f32dae9a5edb000ec6fc6",
    "issued": "f762bc2974379e5b8909619ccbc5719a4cdb25a16b6a341adfcfca2a40f06491",
    "plan": "01d144e0fad1d3826b3c23ca55c03ec2258d23916476bfdc8fdf20c656cae2bc",
    "scores": "6a5afdc2b20414a5d020b407088ead29f8c5ce2f1795e2a106f8b49b7794cc9c",
    "trajectories": "4486f6cbd3597aafb403ce5e4a31f01011991f6b43394ea683b217125c89f366",
    "audit": "65884d853e0ccb554dda94d034c397fc1f9e82fab754dc007941ce5172360d53",
}


def read(name):
    raw = (REPORT / (name + ".json")).read_bytes()
    if sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError("Unexpected revision of " + name)
    return json.loads(raw)


def crossed_fits(inputs, sealed):
    """Match ridge features A, B and their union U, crossing the two outcomes."""
    history = reversal._history()
    assert len(history) == 192
    train = np.array([row["train"] for row in history])
    validation = np.array([row["validation"] for row in history])
    fixed = reversal.fit()["fitted"]
    a, b = (fixed[key]["features"] for key in ("train", "gap"))
    columns = dict(A=a, B=b, U=list(dict.fromkeys(a + b)))
    targets = dict(train=train, gap=validation - train, direct=validation)
    features = {key: reversal._features(x) for key, x in inputs.items()}
    fitted, component = {}, {}
    for name, fields in columns.items():
        for target, y in targets.items():
            spec = reversal._regression(history, fields, y, logistic=False)
            fitted[name + "_" + target] = spec
            component[name, target] = {
                key: float(reversal._apply(spec, f)[0]) for key, f in features.items()
            }
    preds = {}
    for x, y in product(columns, repeat=2):
        pred = {key: component[x, "train"][key] + component[y, "gap"][key] for key in inputs}
        assert all(np.isfinite(v) and v > 0 for v in pred.values())
        if x == y:
            assert all(abs(v - component[x, "direct"][key]) < 1e-10 for key, v in pred.items())
        if (x, y) == ("A", "B"):
            assert all(abs(v - sealed[i]["reversal_split"]["validation"]) < 1e-10
                       for i, v in pred.items())
        preds[x + y] = pred
    return fitted, preds


def evaluate(plan, curves, orders, pred=None):
    val = {i: row["validation"][-1] for i, row in curves.items()}
    dense = {i: row["dense"] for i, row in curves.items()}
    panels = plan["panels"]
    assert set(orders) == set(panels)
    out = {}
    if pred is not None:
        out["mae"] = mean(abs(pred[i] - y) for i, y in val.items())
    for k in (1, 2):
        retained, regret, dense_regret = 0, [], []
        for group, ids in panels.items():
            assert sorted(orders[group]) == sorted(ids)
            chosen = min(orders[group][:k], key=val.get)
            regret.append(val[chosen] - min(map(val.get, ids)))
            dense_regret.append(dense[chosen] - min(map(dense.get, ids)))
            retained += int(regret[-1] == 0)
        out["k" + str(k)] = dict(kept=retained, regret=mean(regret), dense_regret=mean(dense_regret))
    return out


def swap(plan, curves, orders):
    """Apply another matched group's order of rates, never its terminal losses."""
    by_group, strata, books = {}, defaultdict(list), {}
    for panel, ids in plan["panels"].items():
        rows = [plan["rows"][i] for i in ids]
        matching = {(r["architecture"], r["steps"], r["train_bytes"], r["schedule"],
                     r["parameters"], r["wd"]) for r in rows}
        assert len(matching) == 1 and len({(r["dataset"], r["seed"]) for r in rows}) == 1
        strata[matching.pop()].append(panel)
        by_group[panel] = {row["lr"]: row["run_id"] for row in rows}
        books[panel] = rows[0]["dataset"]
        assert len(by_group[panel]) == 4
    assert len(strata) == 8
    transferred = defaultdict(dict)
    for panels in strata.values():
        assert len(panels) == 4
        for destination in panels:
            same = [p for p in panels if p != destination and books[p] == books[destination]]
            other = [p for p in panels if books[p] != books[destination]]
            assert len(same) == 1 and len(other) == 2
            for key, source in zip(("other_seed", "other_book_0", "other_book_1"), same + other):
                transferred[key][destination] = [
                    by_group[destination][plan["rows"][i]["lr"]] for i in orders[source]
                ]
    scored = {source: evaluate(plan, curves, rank) for source, rank in transferred.items()}
    for source, ranks in transferred.items():
        for k in (1, 2):
            scored[source]["k" + str(k)]["changed"] = sum(
                set(orders[p][:k]) != set(ranks[p][:k]) for p in orders
            )
    scored["other_book"] = {
        k: {metric: mean(scored[source][k][metric] for source in ("other_book_0", "other_book_1"))
            for metric in scored["other_seed"][k]}
        for k in ("k1", "k2")
    }
    return scored


def analyze():
    assert read("audit")["status"] == "passed"
    plan, gate, issued, scores = map(read, ["plan", "gate", "issued", "scores"])
    assert gate["issued"] == HASHES["issued"] and gate["plan"] == HASHES["plan"]
    assert issued["panels"] == plan["panels"] and issued["predictions"] == gate["predictions"]
    inputs = issued["inputs"]
    assert len(inputs) == 128 and len(plan["panels"]) == 32
    assert all(len(x["train"]) == len(x["validation"]) == 5 for x in inputs.values())
    fits, predictions = crossed_fits(inputs, gate["predictions"])
    orders = {
        method: {group: sorted(ids, key=lambda i: (pred[i], i)) for group, ids in plan["panels"].items()}
        for method, pred in predictions.items()
    }
    assert orders["AB"] == gate["rankings"]["reversal_split"]
    curves = read("trajectories")
    assert set(curves) == set(inputs)
    assert all(inputs[i][key] == curves[i][key][:5] for i in inputs for key in ("train", "validation"))
    crossed = {key: evaluate(plan, curves, rank, predictions[key]) for key, rank in orders.items()}
    swap_results = {}
    for method, rank in gate["rankings"].items():
        actual = evaluate(plan, curves, rank)
        for k, row in actual.items():
            baseline = scores[k][method]
            assert row["kept"] == baseline["retained"]
            for measure in ("regret", "dense_regret"):
                assert abs(row[measure] - baseline[measure]) < 1e-10
        swap_results[method] = dict(actual=actual, **swap(plan, curves, rank))
    return dict(
        status="Retrospective diagnostics on the 128-run pilot. No new GPU runs. No independent validation.",
        source_sha256=HASHES,
        historical_sha256=reversal.SOURCES,
        definitions={
            "crossed": "The first letter selects the training loss features and the second the gap features. "
                       "A is the original training head, B is the gap head and U is their union. "
                       "Equal-letter predictions equal a single direct validation ridge on that feature set. "
                       "Only AB was sealed in the pilot. Lower regret and MAE are better, in nats per byte.",
            "swap": "Transfer the four-rate ranking from the other seed on this book, or each of the two "
                    "seeds on the other book and report their mean. Match architecture, horizon, exposure "
                    "and rate grid. Evaluate only with the destination group's outcomes.",
        },
        crossed=crossed, fits=fits, predictions=predictions, rankings=orders, swap=swap_results,
    )


LABELS = {
    "early": "Lowest early validation loss",
    "exposure": "Exposure rule",
    "gap_ratio": "Gap ratio",
    "llm": "Qwen3-14B",
    "fusion75_gap_ratio": r"75\% gap ratio + 25\% Qwen",
    "reversal": r"Primary blend",
    "reversal_metadata": "Recipe ridge",
    "reversal_ridge": "Full ridge",
    "reversal_no_reuse": "Ridge without exposure",
    "reversal_split": "Training loss + gap",
    "reversal_neighbors": "Kernel regression",
    "reversal_interpolate": "Interpolation",
    "reversal_validation": "Ridge without training loss",
    "gap_ridge_no_speed": "Gap ridge without speed",
    "penalty5": r"Primary + $0.05$ risk",
    "penalty15": r"Primary + $0.15$ risk",
    "fusion25_reversal": r"25\% primary + 75\% Qwen",
    "fusion50_reversal": r"50\% primary + 50\% Qwen",
    "fusion75_reversal": r"75\% primary + 25\% Qwen",
}


def table(rows):
    return "".join(" & ".join(row) + r" \\" + "\n" for row in rows)


def tables(results):
    scores = read("scores")
    policy_rows, paired_rows, split_rows, swap_rows, rare_rows = [], [], [], [], []
    assert set(LABELS) == set(results["swap"])
    for method, name in LABELS.items():
        entry = [name]
        for count in ("k1", "k2"):
            v = scores[count][method]
            entry.extend((str(v["retained"]), f'{v["regret"]:.5f}', f'{v["dense_regret"]:.5f}'))
        policy_rows.append(entry)
        if method in scores["paired"]["k1"] and method != "uniform":
            contrast = scores["paired"]["k1"][method]
            low, high = contrast["ci95"]
            paired_rows.append([name, "$" + f'{contrast["delta"]:+.5f}$', f'$[{low:+.5f}, {high:+.5f}]$',
                                f'{contrast["wins"]} / {contrast["ties"]} / {contrast["losses"]}'])
        if method in scores["events"]["methods"]:
            event = scores["events"]["methods"][method]
            rare_rows.append([name, f'{event["tp"]}', f'{event["fp"]}', f'{event["ap"]:.3f}',
                              f'{event["brier"]:.4f}', f'{event["endpoint_mae"]:.4f}'])
        if method in ("reversal", "reversal_no_reuse", "reversal_split", "gap_ratio"):
            entry = [name]
            for count in ("k1", "k2"):
                for origin in ("actual", "other_seed", "other_book"):
                    entry.append(f'{results["swap"][method][origin][count]["regret"]:.5f}')
            swap_rows.append(entry)
    for heads, v in results["crossed"].items():
        split_rows.append([*heads, f'{v["mae"]:.5f}', f'{v["k1"]["regret"]:.5f}',
                           str(v["k1"]["kept"]), f'{v["k2"]["regret"]:.5f}', str(v["k2"]["kept"])])
    return {
        "policies.tex": table(policy_rows),
        "primary.tex": table(paired_rows),
        "crossed.tex": table(split_rows),
        "swaps.tex": table(swap_rows),
        "alerts.tex": table(rare_rows),
    }


def curves():
    """Two deliberately selected examples from the original matched menus."""
    trajectories, plan = read("trajectories"), read("plan")
    drawings = []
    for group, lower, upper, tick, title in (
        ("R050", 1.75, 2.40, 0.2, r"(a) Mixer, \textit{Middlemarch}"),
        ("R091", 1.90, 2.12, 0.05, r"(b) EMA model, \textit{Moby Dick}"),
    ):
        ids = plan["panels"][group]
        favorite = min(ids, key=lambda i: trajectories[i]["validation"][4])
        eventual = min(ids, key=lambda i: trajectories[i]["validation"][-1])
        assert favorite != eventual
        draw = [
            r"\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\footnotesize}]",
            r"\node at (2.8,3.28) {" + title + "};",
        ]

        def height(v):
            return 3 * (v - lower) / (upper - lower)

        for v in np.arange(np.ceil((lower + .000001) / tick) * tick, upper + .000001, tick):
            y = height(v)
            draw.append(fr"\draw[black!14] (0,{y:.4f})--(5.6,{y:.4f});")
            draw.append(fr"\node[left] at (0,{y:.4f}) {{{v:.2f}}};")
        for pct in range(20, 101, 20):
            x = 5.6 * (pct - 20) / 80
            draw.append(fr"\draw[black!40] ({x:.4f},0)--({x:.4f},-.06);")
            draw.append(fr"\node[below] at ({x:.4f},-.03) {{{pct}\%}};")
        draw.append(r"\draw[black!40] (0,3)--(0,0)--(5.6,0);")
        for rid, color, dash in ((favorite, "copper", "dashed"), (eventual, "ocean", "solid")):
            v = trajectories[rid]["validation"][4:]
            assert len(v) == 17 and all(lower < n < upper for n in v)
            xy = [f"({5.6*i/16:.4f},{height(n):.4f})" for i, n in enumerate(v)]
            draw.append(fr"\draw[{color},{dash},line width=1pt] " + "--".join(xy) + ";")
            draw.extend(fr"\fill[{color}] {point} circle (1.35pt);" for point in (xy[0], xy[-1]))
        draw.append(r"\end{tikzpicture}")
        drawings.append("\n".join(draw))
    return "\n\\hfill\n".join(drawings) + "\n"


def canonical(data):
    """Suppress uninteresting BLAS-dependent digits in the saved diagnostic."""
    if isinstance(data, float):
        return round(data, 10)
    if isinstance(data, dict):
        return {key: canonical(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [canonical(item) for item in data]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate derived pilot material.")
    args = parser.parse_args()
    result = analyze()
    saved = json.dumps(canonical(result), indent=2, sort_keys=True, allow_nan=False) + "\n"
    files = dict(tables(result), **{"controls.json": saved, "curves.tex": curves()})
    root = HERE / "generated"
    if args.write:
        root.mkdir(exist_ok=True)
    for name, text in files.items():
        path = root / name
        if args.write:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError("Derived material changed: " + name)
    print("Verified 19 policies, 9 pairs of feature sets, 32 menus and 128 matched input prefixes.")


if __name__ == "__main__":
    main()
