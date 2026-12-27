"""Lock A+B telemetry fits, issue prefix-only forecasts, then score C, D, E separately.

    python -m scripts.portfolio_telemetry freeze
    python -m scripts.portfolio_telemetry issue C D E
    python -m scripts.portfolio_telemetry score C D E
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean

import numpy as np

from tdmodel.horizon_metrics import check, number, read, sha
from tdmodel.trajectory_collect import write_json

STUDY = "portfolio-2026-12-27"
RAW = Path("runs") / STUDY
REPORT = Path("reports") / STUDY
OUT = REPORT / "telemetry"
TRAIN = {
    "A": ("ad49c450ce6e80f5995fcbae65bc00269ee9f4135b60327ae0b7deb96749684f",
          "0f0719ac2464582c92972f0fea535b485cd5ecd45e2dca3a327ba3006ef9d526"),
    "B": ("feff3376b1b06e50b040877a48485cee49d7b8cb827e8e24cfda21b082dd7cce",
          "7b35c36ffea84f724278eabd527e0f7fd0111c1b8903d9fc0e3012b9f5cc2490"),
}
COUNTS = dict(A=128, B=128, C=128, D=64, E=128)
SOURCES = ("scripts/portfolio_telemetry.py", "scripts/portfolio_telemetry.md",
           "tdmodel/horizon_metrics.py", "tdmodel/trajectory_collect.py", "tdmodel/branching.py")
FIELDS = ("gradient_norm", "weight_norm", "train_loss")
BASE = ("meta", "probe", "relative")
BLOCKS = dict(metadata=("meta",), probe=("meta", "probe"), relative=BASE,
              gradient=BASE+("grad",), weight=BASE+("weight",), batch=BASE+("batch",),
              norms=BASE+("grad", "weight"), all=BASE+("grad", "weight", "batch"))
ARMS = {f"{key}_{alpha}": (blocks, alpha) for alpha in (8, 64) for key, blocks in BLOCKS.items()}


def _vector(x, n):
    return isinstance(x, list) and len(x) == n and all(number(v) and v >= 0 for v in x)


def extract(record, row, plan):
    """Whitelist only recipe scalars, five probes and four instantaneous telemetry samples."""
    check(record["stage"] == "prefix" and record["gate"] is None and record["plan"] == plan
          and record["row"] == row and record["updates"]*5 == row["steps"]
          and record["targets"] == record["updates"]*512, "Wrong prefix binding")
    x = {k: row[k] for k in ("steps", "train_bytes", "parameters", "lr")}
    check(all(number(v) and v > 0 for v in x.values()) and row["schedule"] == "cosine",
          "Unsupported recipe")
    for key in ("train", "validation"):
        check(_vector(record[key], 5), "Expected exactly five probes")
        x[key] = list(record[key])
    telemetry = record["telemetry"]
    check(len(telemetry) == 4 and all(t["step"]*20 == j*row["steps"]
          and set(t) == {"step", "learning_rate", *FIELDS} for j, t in enumerate(telemetry, 1)),
          "Expected four prefix telemetry readings at 5,10,15,20%")
    for key in FIELDS:
        x[key] = [t[key] for t in telemetry]
        check(_vector(x[key], 4), "Invalid telemetry")
    return x


def prefixes(folder):
    gate, plan = read(folder/"gate.json"), read(folder/"plan.json")
    rows, panels = plan["rows"], plan["panels"]
    check(sha(folder/"plan.json") == gate["plan"] and sha(folder/"issued.json") == gate["issued"]
          and sha(folder/"fit.json") == plan["fit"], "Plan drift")
    inputs = read(folder/"issued.json")["inputs"]
    ids = [i for menu in panels.values() for i in menu]
    check(len(ids) == len(rows) == COUNTS[folder.name] and all(len(menu) == 4 for menu in panels.values())
          and set(ids) == rows.keys() == inputs.keys() == gate["prefix"].keys(), "Panel coverage")
    extracted = {}
    for i in sorted(rows):
        check(i.isalnum() and i.startswith(folder.name) and rows[i]["run_id"] == i, "Wrong series")
        src = folder/"prefix"/(i+".json")
        check(sha(src) == gate["prefix"][i], "Changed prefix")
        x = extracted[i] = extract(read(src), rows[i], gate["plan"])
        check(inputs[i] == dict(schedule="cosine", **{k: v for k, v in x.items() if k not in FIELDS}),
              "Probe input changed")
    for menu in panels.values():
        check(len({rows[i]["lr"] for i in menu}) == 4 and all(len({rows[i][k] for i in menu}) == 1 for k in
              ("steps", "parameters", "train_bytes", "dataset", "architecture", "seed")), "Unmatched panel")
    return dict(gate=sha(folder/"gate.json"), plan=gate["plan"], raw=gate["prefix"], panels=panels, inputs=extracted)


def endpoints(folder, data):
    audit = read(folder/"audit.json")
    check(audit["status"] == "passed" and audit["runs"] == len(data["inputs"])
          and audit["gate"] == data["gate"] == sha(folder/"gate.json"), "Missing or mismatched audit")
    digest = sha(folder/"trajectories.json")
    if folder.name in TRAIN:
        check((data["gate"], digest) == TRAIN[folder.name], "Training sources changed")
    truth = read(folder/"trajectories.json")
    check(truth.keys() == data["inputs"].keys(), "Incomplete endpoints")
    for i, x in data["inputs"].items():
        check(_vector(truth[i]["validation"], 21) and truth[i]["validation"][:5] == x["validation"]
              and truth[i]["train"][:5] == x["train"], "Changed probe")
    return {i: truth[i]["validation"][-1] for i in truth}, digest


def _stats(z):
    return [float(z.mean()), float(z.std()), float(z[2:].mean()-z[:2].mean())]


def _blocks(x):
    r, n, h, p = (math.log(x["lr"]/.0026), math.log(x["parameters"]/400000),
                  math.log(x["steps"]/3200), math.log(x["steps"]*512/x["train_bytes"]/10))
    v, t = np.asarray(x["validation"]), np.asarray(x["train"])
    g = v-t
    scale = max(.1, v[4])
    probe = [v[4], (v[1]-v[2])/scale, (v[2]-v[4])/scale, (v[3]-v[4])/scale,
             g[4]/scale, (g[4]-g[2])/scale, (t[1]-t[4])/scale]
    return dict(meta=[r, r*r, n, h, p, r*n, r*h, r*p], probe=probe,
                grad=_stats(np.log(np.maximum(1e-8, x["gradient_norm"]))),
                weight=_stats(np.log(np.maximum(1e-8, x["weight_norm"])/math.sqrt(x["parameters"]))),
                batch=_stats(np.array(x["train_loss"])-t[1:]))


def features(data):
    rows = {i: _blocks(x) for i, x in data["inputs"].items()}
    for ids in data["panels"].values():
        center = np.mean([rows[i]["probe"] for i in ids], axis=0)
        for i in ids:
            rows[i]["relative"] = rows[i]["probe"]-center
    return rows


def matrix(rows, ids, blocks):
    return np.array([np.concatenate([rows[i][b] for b in blocks]) for i in ids])


def fit(rows, targets):
    check(rows.keys() == targets.keys(), "Mismatched fit sample")
    ids = sorted(rows)
    y = np.array([targets[i] for i in ids])
    models = {}
    for arm, (blocks, alpha) in ARMS.items():
        x = matrix(rows, ids, blocks)
        mu, sd = x.mean(0), np.maximum(x.std(0), 1e-8)
        z = (x-mu)/sd
        beta = np.linalg.solve(z.T @ z + alpha*np.eye(z.shape[1]), z.T @ (y-y.mean()))
        models[arm] = dict(mean=mu.tolist(), scale=sd.tolist(), beta=beta.tolist(), intercept=float(y.mean()),
                           blocks=list(blocks), alpha=alpha)
    return models


def predict(models, data):
    rows = features(data)
    ids = sorted(rows)
    forecasts = {}
    for arm, (blocks, _) in ARMS.items():
        model = models[arm]
        z = (matrix(rows, ids, blocks)-model["mean"])/model["scale"]
        y = np.maximum(0., model["intercept"] + np.clip(z, -4., 4.) @ model["beta"])
        check(np.isfinite(y).all(), "Invalid forecast")
        forecasts[arm] = dict(zip(ids, y.tolist(), strict=True))
    return forecasts


def freeze():
    sources = {key: sha(key) for key in SOURCES}
    train, rows, targets = {}, {}, {}
    for s in TRAIN:
        data = prefixes(RAW/s)
        y, digest = endpoints(REPORT/s, data)
        rows.update(features(data))
        targets.update(y)
        train[s] = dict(data, trajectories=digest)
    check(len(rows) == 256, "Expected 256 development runs")
    return dict(sources=sources, protocol=Path(SOURCES[1]).read_text(), train=train, models=fit(rows, targets),
                primary=["all_8", "relative_8"], held_out=["C", "D", "E"])


def _paired(a, b):
    diff = np.array(a)-np.array(b)
    return dict(difference=float(diff.mean()), lower=int(sum(diff < 0)), higher=int(sum(diff > 0)),
                tied=int(sum(diff == 0)))


def evaluate(issued, truth):
    inputs, menus = issued["data"]["inputs"], issued["data"]["panels"]
    check(inputs.keys() == truth.keys(), "Incomplete evaluation")
    by_menu, metrics = {}, {}
    for arm, forecasts in issued["forecasts"].items():
        records = by_menu[arm] = {}
        for menu, ids in sorted(menus.items()):
            order = sorted(ids, key=lambda i: (forecasts[i], inputs[i]["lr"]))
            best = min(truth[i] for i in ids)
            errors = [forecasts[i]-truth[i] for i in ids]
            records[menu] = dict(mae=mean(map(abs, errors)), centered_mae=mean(abs(z-mean(errors)) for z in errors),
                                 order=order, regret_1=truth[order[0]]-best,
                                 regret_2=min(truth[i] for i in order[:2])-best)
        keys = ("mae", "centered_mae", "regret_1", "regret_2")
        metrics[arm] = {k: mean(d[k] for d in records.values()) for k in keys}
        for k in (1, 2):
            metrics[arm][f"retained_{k}"] = sum(d[f"regret_{k}"] == 0 for d in records.values())
    paired = {}
    for name, records in by_menu.items():
        base = by_menu["relative_"+name.split("_")[-1]]
        paired[name] = {key: _paired([d[key] for d in records.values()], [base[m][key] for m in records])
                        for key in keys}
    return dict(metrics=metrics, paired_vs_relative=paired, menus=len(menus), runs=len(inputs),
                by_menu=by_menu, screen_fraction={"1": .4, "2": .6}, direct_metadata_fraction={"1": .25, "2": .5})


def save(path, value):
    if path.exists():
        check(read(path) == value, f"Preserve previous results at {path}")
    else:
        write_json(path, value)
    print(path, sha(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "issue", "score"))
    parser.add_argument("series", nargs="*")
    parser.add_argument("--raw-root", type=Path, default=RAW, help="Held-out prefix source")
    args = parser.parse_intermixed_args(argv)
    frozen = OUT/"frozen.json"
    if args.stage == "freeze":
        check(not args.series, "Development series are fixed")
        OUT.mkdir(parents=True, exist_ok=True)
        save(frozen, freeze())
        return
    check(args.series and set(args.series) <= {"C", "D", "E"} and len(args.series) == len(set(args.series)),
          "Specify held-out letters C, D and/or E")
    model = read(frozen)
    check(freeze() == model, "Frozen fit or protocol drift")
    for s in args.series:
        data = prefixes(args.raw_root/s)
        forecast = predict(model["models"], data)
        issued = dict(frozen=sha(frozen), data=data, forecasts=forecast)
        path = OUT/(s+"-issued.json")
        if args.stage == "issue":
            save(path, issued)
        else:
            check(read(path) == issued, "Prefix or forecast replay drift")
            truth, digest = endpoints(REPORT/s, data)
            report = evaluate(issued, truth)
            save(OUT/(s+"-scores.json"), dict(report, issued=sha(path), trajectories=digest))
            print("all_8 vs relative_8", report["paired_vs_relative"]["all_8"])


if __name__ == "__main__":
    main()
