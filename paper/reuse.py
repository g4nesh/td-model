"""Reproduce the seed-transfer rows and paired text plot from the tracked replays."""
import argparse
import json
from pathlib import Path
from statistics import mean
from hashlib import sha256

PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent/"reports/portfolio-2026-12-27"
LABELS = [
    ("exhaustive", "Exhaustive search"),
    ("fixed_4", "Largest, no search"),
    ("pair_14", "Direct extremes"),
    ("recipe", "Recipe retrieval"),
    ("high_recipe", "Largest + recipe retrieval"),
    ("early", "Early validation"),
    ("gap_ratio", "Gap ratio"),
    ("rp_local", "Curve retrieval"),
    ("high_reversal_split", "Largest + original split"),
    ("high_rp_local", "Largest + curve retrieval"),
]
BOOKS = (("darwin","Darwin"),("david","Dickens"),("monte","Dumas"),
         ("python","CPython"),("quijote","Cervantes"),("wealth","Smith"))


def fragments():
    base = (DATA/"reuse.json").read_bytes()
    results = json.loads(base)
    controls = json.loads((DATA/"anchors.json").read_bytes())
    assert controls["source"] == sha256(base).hexdigest()
    assert results["ABCDEF"]["n"] == 80 and results["ABCDEF"]["settings"] == 72
    combined = {**results["ABCDEF"]["methods"], **controls["ABCDEF"]["methods"]}
    rows = []
    for key, name in LABELS:
        info = combined[key]
        source = controls if key in controls["ABCDEF"]["methods"] else results
        items = [v["policies"][key] for v in source["records"].values()]
        assert info["difference"] == mean(z["difference"] for z in items)
        assert info["same"] == sum(z["same"] for z in items)
        assert info["large"] == sum(z["difference"] > .01 for z in items)
        rows.append(rf"{name} & {100*info['fraction']:.0f}\% & {info['same']} & {info['large']} & "
                    rf"\({info['difference']:+.5f}\) & {info['regret']:.5f} \\")
    plot = [r"\begin{tikzpicture}[x=1.44cm,y=.385cm,font=\footnotesize]",
            r"\draw[gray] (0,0.5)--(0,6.5);"]
    for tick in (-2,-1,0,1,2,3):
        plot.append(rf"\draw[gray!30] ({tick},.5)--({tick},6.5);"
                    rf"\node[below] at ({tick},.5) {{{tick}}};")
    for i,(b,name) in enumerate(BOOKS):
        group = controls["ABCDEF"]["by_text"][b]
        y = 6-i
        x1, x2 = [1000*group["methods"][m]["difference"] for m in ("high_recipe","high_rp_local")]
        assert -3 < x1 < 3 and -3 < x2 < 3
        plot.append(rf"\node[anchor=east] at (-2.87,{y}) {{{name} ({group['n']})}};"
                    rf"\draw[thick,gray!65] ({x1:.6f},{y})--({x2:.6f},{y});"
                    rf"\fill[copper] ({x1:.6f},{y}) circle (2.2pt);"
                    rf"\fill[ocean] ({x2:.6f},{y}) ++(-2pt,-2pt) rectangle ++(4pt,4pt);")
    plot.append(r"\end{tikzpicture}")
    return {"reuse-rows.tex": "\n".join(rows)+"\n", "reuse-chart.tex": "\n".join(plot)+"\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, data in fragments().items():
        path = PAPER/"generated"/name
        if args.write:
            path.write_text(data)
        elif path.read_text() != data:
            raise SystemExit(f"Seed replay differs in {name}")
