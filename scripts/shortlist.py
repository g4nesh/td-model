"""Recommend which of four matched byte-LM runs to continue at 20% training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from tdmodel import portfolio_trajectory as curves, rate_portfolio as rates

DEFAULT = "rp_local"
POLICIES = (*rates.METHODS, "early", curves.PRIMARY)
DEMO = Path(__file__).resolve().parents[1] / "reports/reversal-2026-12-27/issued.json"
DEMO_SHA = "f762bc2974379e5b8909619ccbc5719a4cdb25a16b6a341adfcfca2a40f06491"


def example():
    """Return the R000 historical inputs alone. This is an in-sample demo."""
    data = DEMO.read_bytes()
    if hashlib.sha256(data).hexdigest() != DEMO_SHA:
        raise ValueError("Historical demo hash mismatch")
    issued = json.loads(data)
    return {i: issued["inputs"][i] for i in issued["panels"]["R000"]}


def fit():
    """Return a reusable JSON bundle fitted on the pinned historical reports."""
    return dict(rates=rates.fit(), curves=curves.fit())


def _budget(steps, finish, static, price):
    if price is not None and (type(price) not in (float, int) or not math.isfinite(price) or price < 0):
        raise ValueError("Expected a finite nonnegative USD price per million byte targets")
    full = 512*steps
    prefix = 4*full//5
    remaining = finish*(full-full//5)
    targets = dict(prefix=prefix, remaining=remaining, total=prefix+remaining, exhaustive=4*full)
    if static:
        targets["direct_before_training"] = finish*full
    usd = None if price is None else {k: n/1e6*price for k, n in targets.items()}
    if usd and not all(map(math.isfinite, usd.values())):
        raise ValueError("Projected price overflows")
    return dict(targets=targets, fraction=targets["total"]/targets["exhaustive"],
                usd_per_million_targets=price, projected_usd=usd)


def predict(model, panel, *, policy=DEFAULT, finish=2, usd_per_million_targets=None):
    """Forecast all four paths and recommend a subset. Never resumes or stops jobs."""
    if policy not in POLICIES or type(finish) is not int or finish not in (1, 2):
        raise ValueError("Choose a supported policy and one or two finishers")
    if not isinstance(panel, dict) or len(panel) != 4 or not all(
        isinstance(i, str) and i.strip() and i.isprintable() for i in panel
    ):
        raise ValueError("Expected a JSON object keyed by four nonempty candidate names")
    rankings = rates.predict(model["rates"], panel)
    ids = sorted(panel, key=lambda i: panel[i]["lr"])
    common = panel[ids[0]]
    budget = _budget(common["steps"], finish, policy in rates.STATIC, usd_per_million_targets)
    forecasts = {}
    for i in ids:
        x = panel[i]
        path = curves.predict(model["curves"], x)[curves.PRIMARY]
        bounds = curves.bands(model["curves"], x)
        forecasts[i] = dict(lr=x["lr"], observed=x["validation"][-1], future=path,
                            final=path[-1], **bounds)
    rankings["early"] = sorted(ids, key=lambda i: forecasts[i]["observed"])
    rankings[curves.PRIMARY] = sorted(ids, key=lambda i: forecasts[i]["final"])
    warnings = [
        "Exploratory ranking. Verify finalists at the planned horizon before choosing a winner.",
        "Bands use pointwise 90th-percentile absolute errors on four historical books. "
        "Coverage on a new run or across the full path is unknown.",
        "Cost projects training targets assuming exact resume. It excludes evaluation, I/O, "
        "inference, idle time and historical fitting.",
    ]
    if set(ids).intersection(model["curves"]["training"]["run_ids"]):
        warnings.append("Candidate names overlap the fitting archive. The supplied demo is in-sample.")
    if not (346880 <= common["parameters"] <= 914304 and 2560 <= common["steps"] <= 9600):
        warnings.append("Model size or duration is outside the historical range.")
    if common["schedule"] != "cosine" or [panel[i]["lr"] for i in ids] != [.00167, .0026, .0041, .0064]:
        warnings.append("The historical four-rate grid differs. Positional selectors transfer by rate order.")
    if policy != curves.PRIMARY:
        warnings.append("The selection policy can disagree with the individual endpoint forecasts.")
    ranking = rankings[policy]
    return dict(policy=policy, recommended=ranking[:finish], ranking=ranking, forecast=curves.PRIMARY,
                units="validation nats per byte", cutoff_percent=20, future_percent=list(curves.FUTURE_PERCENT),
                forecasts=forecasts, budget=budget, caveats=warnings)


def _summary(result):
    rows = result["forecasts"]
    budget = result["budget"]
    targets = budget["targets"]
    lines = [f"At 20% training, {result['policy']} recommends continuing " + ", ".join(result["recommended"]),
             f"Forecast by {result['forecast']} in {result['units']} (lower is better)", ""]
    for n, (i, f) in enumerate(rows.items(), 1):
        lines.append(f"{n}. {i}  lr={f['lr']:g}  observed {f['observed']:.4f}  "
                     f"final {f['final']:.4f}  [{f['lower'][-1]:.4f}, {f['upper'][-1]:.4f}]")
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
            print(json.dumps(dict(policies=POLICIES, static=rates.STATIC, default=DEFAULT), indent=2))
            return
        if args.example:
            print(json.dumps(example(), indent=2))
            return
        if args.demo:
            panel = example()
        else:
            raw = sys.stdin.read() if args.panel == "-" else Path(args.panel).read_text(encoding="utf-8")
            panel = json.loads(raw, object_pairs_hook=_unique)
        result = predict(fit(), panel, policy=args.policy, finish=args.finish,
                         usd_per_million_targets=args.usd_per_million_targets)
        print(json.dumps(result, indent=2, allow_nan=False) if args.json else _summary(result))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
