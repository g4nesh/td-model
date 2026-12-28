"""Recompute why reversal flags are a poor substitute for a matched comparison."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent / "reports/portfolio-2026-12-27"


def cells(plan, forecasts, truth):
    output = []
    alert = {i for i, f in forecasts.items() if f["reversal"]["risk"] >= .5}
    final = {i: x["validation"][-1] for i, x in truth.items()}
    early = {i: x["validation"][4] for i, x in truth.items()}
    event = {i for i, x in truth.items() if final[i] > early[i] + .01 and x["train"][-1] < x["train"][4]}
    for ids in plan["panels"].values():
        first = min(ids, key=early.get)
        last = min(ids, key=final.get)
        miss = final[first] > final[last] + .01
        output.append([len(ids), len(set(ids) & event), len(set(ids) & alert & event),
                       len((set(ids) & alert) - event), miss, miss and first in event, last in alert,
                       set(ids) <= alert])
    return [sum(col) for col in zip(*output)]


def table():
    rows, totals = [], []
    followup = json.loads((DATA/"followup.json").read_text())
    for s in "ABCDEF":
        src = followup["series"][s] if s != "F" else followup["cross"]
        def load(name):
            content = (DATA/s/(name+".json")).read_bytes()
            assert src["sources"][name] == sha256(content).hexdigest()
            return json.loads(content)

        row = cells(load("plan"), load("issued")["forecasts"], load("trajectories"))
        scores = json.loads((DATA/s/"paths.json").read_text())["reversal"]
        assert row[1:4] == [scores[k] for k in ("events","tp","fp")]
        rows.append(s+" & "+" & ".join(map(str, row))+r" \\")
        totals.append(row)
    rows.extend([r"\midrule", "All & "+" & ".join(str(sum(c)) for c in zip(*totals))+r" \\"])
    return "\n".join(rows)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    output = PAPER/"generated/transfer-alerts.tex"
    if parser.parse_args().write:
        output.write_text(table())
    elif output.read_text() != table():
        raise SystemExit("Reversal counts differ from the six series")
