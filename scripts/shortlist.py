"""Recommend a byte-LM rate pair before training or shortlist runs at 20%."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from tdmodel import portfolio_trajectory as curves, rate_portfolio as rates

DEFAULT = "rp_local"
ANCHORED = ("high_rp_local", "high_recipe")
POLICIES = (*rates.METHODS, "early", curves.PRIMARY, "traj_progress", *ANCHORED)
RECIPE_KEYS = ("steps", "parameters", "train_bytes", "lr", "schedule")
DEMO = Path(__file__).resolve().parents[1] / "reports/reversal-2026-12-27/issued.json"
DEMO_SHA = "f762bc2974379e5b8909619ccbc5719a4cdb25a16b6a341adfcfca2a40f06491"


def example(*, recipe_only=False):
    """Return the R000 historical inputs alone. This is an in-sample demo."""
    data = DEMO.read_bytes()
    if hashlib.sha256(data).hexdigest() != DEMO_SHA:
        raise ValueError("Historical demo hash mismatch")
    issued = json.loads(data)
    panel = {i: issued["inputs"][i] for i in issued["panels"]["R000"]}
    if recipe_only:
        return {i: {k: x[k] for k in RECIPE_KEYS} for i, x in panel.items()}
    return panel


def fit():
    """Return a reusable JSON bundle fitted on the pinned historical reports."""
    return dict(rates=rates.fit(), curves=curves.fit())


def _budget(steps, finish, static, price, *, before_training=False):
    if price is not None and (type(price) not in (float, int) or not math.isfinite(price) or price < 0):
        raise ValueError("Expected a finite nonnegative USD price per million byte targets")
    full = 512*steps
    prefix = 0 if before_training else 4*full//5
    remaining = finish*full if before_training else finish*(full-full//5)
    targets = dict(prefix=prefix, remaining=remaining, total=prefix+remaining, exhaustive=4*full)
    if static:
        targets["direct_before_training"] = finish*full
    usd = None if price is None else {k: n/1e6*price for k, n in targets.items()}
    if usd and not all(map(math.isfinite, usd.values())):
        raise ValueError("Projected price overflows")
    return dict(targets=targets, fraction=targets["total"]/targets["exhaustive"],
                usd_per_million_targets=price, projected_usd=usd)


def _recipe_order(model, panel):
    """Mirror rp_local_recipe's static distance using only the five known fields."""
    for x in panel.values():
        if not isinstance(x, dict) or set(x) != set(RECIPE_KEYS):
            raise ValueError("high_recipe requires exactly steps, parameters, train_bytes, lr and schedule")
        if (any(type(x[k]) is not int or not 0 < x[k] < 2**63 for k in ("steps", "parameters", "train_bytes"))
                or x["steps"] % 20 or x["schedule"] not in ("cosine", "flat")
                or type(x["lr"]) not in (int, float) or not math.isfinite(x["lr"]) or x["lr"] <= 0):
            raise ValueError("Invalid training recipe")
    if (len({x["lr"] for x in panel.values()}) != 4
            or any(len({x[k] for x in panel.values()}) != 1 for k in RECIPE_KEYS if k != "lr")):
        raise ValueError("Expected four distinct rates and a shared recipe")
    if (model.get("schema_version") != 1 or model.get("targets_per_step") != 512
            or model.get("training", {}).get("source_sha256") != rates.SOURCES
            or len(model.get("bank", [])) != 48):
        raise ValueError("Unsupported portfolio")
    ids = sorted(panel, key=lambda i: panel[i]["lr"])
    x = panel[ids[0]]
    static = [np.log(512*x["steps"]/x["train_bytes"]/10)/.55,
              np.log(x["parameters"]/400000)/.18, np.log(x["steps"]/3200)/.55]
    bank = model["bank"]
    distances = rates._distances(bank, {"static": static}, "static")
    scores = rates._kernel(distances) @ np.array([item["loss"] for item in bank])
    return [ids[j] for j in rates._order(scores)]


def predict(model, panel, *, policy=DEFAULT, finish=2, usd_per_million_targets=None):
    """Recommend a subset. Never resumes or stops jobs."""
    if policy not in POLICIES or type(finish) is not int or finish not in (1, 2):
        raise ValueError("Choose a supported policy and one or two finishers")
    if not isinstance(panel, dict) or len(panel) != 4 or not all(
        isinstance(i, str) and i.strip() and i.isprintable() for i in panel
    ):
        raise ValueError("Expected a JSON object keyed by four nonempty candidate names")
    if policy in ANCHORED and finish != 2:
        raise ValueError(f"{policy} requires --finish 2")
    direct = policy == "high_recipe"
    rankings = ({"rp_local_recipe": _recipe_order(model["rates"], panel)} if direct
                else rates.predict(model["rates"], panel))
    ids = sorted(panel, key=lambda i: panel[i]["lr"])
    common = panel[ids[0]]
    budget = _budget(common["steps"], finish, policy in rates.STATIC, usd_per_million_targets,
                     before_training=direct)
    forecast = None
    forecasts = {}
    if not direct:
        forecast = "traj_progress" if policy == "traj_progress" else curves.PRIMARY
        for i in ids:
            x = panel[i]
            path = curves.predict(model["curves"], x)[forecast]
            bounds = curves.bands(model["curves"], x) if forecast == curves.PRIMARY else {}
            forecasts[i] = dict(lr=x["lr"], observed=x["validation"][-1], future=path,
                                final=path[-1], **bounds)
        rankings["early"] = sorted(ids, key=lambda i: forecasts[i]["observed"])
        rankings[forecast] = sorted(ids, key=lambda i: forecasts[i]["final"])
    if policy in ANCHORED:
        base = rankings["rp_local_recipe" if direct else "rp_local"]
        rankings[policy] = [ids[-1], *(i for i in base if i != ids[-1])]
    warnings = [
        "Exploratory ranking. Verify finalists at the planned horizon before choosing a winner.",
        "Cost projects training targets assuming exact resume. It excludes evaluation, I/O, "
        "inference, idle time and historical fitting.",
    ]
    if forecast == curves.PRIMARY:
        warnings.insert(1, "Bands use pointwise 90th-percentile absolute errors on four historical books. "
                           "Coverage on a new run or across the full path is unknown.")
    elif forecast == "traj_progress":
        warnings.append("No historical bands were fitted for traj_progress.")
    if policy in ANCHORED:
        warnings.append("This pair rule was designed after examining the transfer results. "
                        "The first entry is the highest rate by construction.")
    overlap = (any(i[:-1] in model["rates"]["training"]["groups"] for i in ids) if direct
               else set(ids).intersection(model["curves"]["training"]["run_ids"]))
    if overlap:
        warnings.append("Candidate names overlap the fitting archive. The supplied demo is in-sample.")
    if not (346880 <= common["parameters"] <= 914304 and 2560 <= common["steps"] <= 9600):
        warnings.append("Model size or duration is outside the historical range.")
    if common["schedule"] != "cosine" or [panel[i]["lr"] for i in ids] != [.00167, .0026, .0041, .0064]:
        warnings.append("The historical four-rate grid differs. Positional selectors transfer by rate order.")
    if forecast and policy != forecast:
        warnings.append("The selection policy can disagree with the individual endpoint forecasts.")
    ranking = rankings[policy]
    return dict(policy=policy, recommended=ranking[:finish], ranking=ranking, forecast=forecast,
                units="validation nats per byte", cutoff_percent=0 if direct else 20,
                future_percent=[] if direct else list(curves.FUTURE_PERCENT),
                forecasts=forecasts, budget=budget, caveats=warnings)


def _summary(result):
    rows = result["forecasts"]
    budget = result["budget"]
    targets = budget["targets"]
    if rows:
        lines = [f"At 20% training, {result['policy']} recommends continuing " + ", ".join(result["recommended"]),
                 f"Forecast by {result['forecast']} in {result['units']} (lower is better)", ""]
    else:
        lines = ["Before training, high_recipe recommends starting " + ", ".join(result["recommended"])]
    for n, (i, f) in enumerate(rows.items(), 1):
        band = f"  [{f['lower'][-1]:.4f}, {f['upper'][-1]:.4f}]" if "lower" in f else ""
        lines.append(f"{n}. {i}  lr={f['lr']:g}  observed {f['observed']:.4f}  "
                     f"final {f['final']:.4f}{band}")
    if rows:
        lines.extend(["", "Progress" + "".join(f"{'Run '+str(i):>11}" for i in range(1, 5))])
    for j, pct in enumerate(result["future_percent"]):
        lines.append(f"{pct:7}%" + "".join(f"{v['future'][j]:11.4f}" for v in rows.values()))
    lines.extend(["", f"Byte targets  {targets['prefix']:,} observed + {targets['remaining']:,} remaining "
                  f"= {targets['total']:,} ({budget['fraction']:.0%} of {targets['exhaustive']:,})"])
    if "direct_before_training" in targets:
        lines.append(f"Choosing this static rule before training would use {targets['direct_before_training']:,} targets.")
    if budget["projected_usd"] is not None:
        cost = budget["projected_usd"]
        lines.append(f"Projected USD  {cost['remaining']:.5f} remaining, {cost['total']:.5f} total, "
                     f"{cost['exhaustive']:.5f} exhaustive")
    return "\n".join([*lines, "", *result["caveats"]])


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key")
        result[k] = v
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("panel", nargs="?", help="JSON object mapping candidate IDs to inputs, or - for stdin")
    source.add_argument("--demo", action="store_true", help="forecast an in-sample historical panel")
    source.add_argument("--example", action="store_true", help="print reusable historical input JSON only")
    source.add_argument("--list-policies", action="store_true", help="show available selectors")
    parser.add_argument("--policy", choices=POLICIES, default=DEFAULT, help=f"default {DEFAULT}")
    parser.add_argument("--finish", type=int, choices=(1, 2), default=2)
    parser.add_argument("--usd-per-million-targets", type=float, help="optional user-supplied training price")
    parser.add_argument("--json", action="store_true", help="emit all values including the full error bands")
    args = parser.parse_args(argv)
    try:
        if args.list_policies:
            print(json.dumps(dict(policies=POLICIES, static=rates.STATIC, default=DEFAULT,
                                  before_training=["high_recipe"], two_only=ANCHORED), indent=2))
            return
        direct = args.policy == "high_recipe"
        if args.example:
            print(json.dumps(example(recipe_only=direct), indent=2))
            return
        if args.demo:
            panel = example(recipe_only=direct)
        else:
            raw = sys.stdin.read() if args.panel == "-" else Path(args.panel).read_text(encoding="utf-8")
            panel = json.loads(raw, object_pairs_hook=_unique)
        model = dict(rates=rates.fit()) if direct else fit()
        result = predict(model, panel, policy=args.policy, finish=args.finish,
                         usd_per_million_targets=args.usd_per_million_targets)
        print(json.dumps(result, indent=2, allow_nan=False) if args.json else _summary(result))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
