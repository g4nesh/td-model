"""Decide the next purchase for a matching 1,600-update Transformer search.

Example: python -m scripts.overnight_predict --architecture gelu --menu optimizer
--train-bytes 105000 --task flex --seed 106. Pass --observations as a path to
a JSON list in purchase order. Each row has index, pct, train and validation.
Use cumulative loss lists including step zero and every 5% through pct.
"""
import argparse
import json
import math
from pathlib import Path

from scripts import overnight_queue as q
from scripts.overnight_dev import BUNDLES, RATES

MODEL = Path("reports/overnight-2026-12-30/predictor.json")


class Purchase(Exception):
    """The next observation has not been supplied yet."""


def recommend(model, architecture, menu, train_bytes, task, seed, observations):
    q.check(architecture in q.ARCH and menu in q.MENUS and train_bytes in q.books.TRAIN_BYTES and
            task in ("fixed", "flex") and type(seed) is int and 0 <= seed < 2**32-4
            and isinstance(observations, list), "Outside the supported study design")
    name = model["winners"][menu][task]
    q.check(name in (q.cv.NAMES if task == "fixed" else q.stop.NAMES), "Unknown policy")
    width, depth = q.ARCH[architecture]
    c = dict(architecture=architecture, width=width, depth=depth, menu=menu, steps=1600, context_length=64,
             dataset="new-work", key="new-work", train_bytes=train_bytes, seed=seed)
    # The recipe set matches the study. Use a fixed, documented order here.
    c["configs"] = []
    for j, group in enumerate(RATES):
        opt, wd = BUNDLES[j if menu == "optimizer" else 1]
        c["configs"] += [dict(batch=32, optimizer=opt, wd=wd, lr=lr) for lr in group]
    used = 0
    paid, curves = [0]*12, {}
    result = dict(policy=name, menu=menu, task=task, architecture=architecture, seed=seed,
                  train_bytes=train_bytes, steps=c["steps"], width=c["width"], depth=c["depth"],
                  context_length=64, recipes=c["configs"], binding=model["binding"])

    def buy(i, pct):
        nonlocal used
        q.check(pct in q.stop.GRID and pct > paid[i], "Invalid promotion")
        if used == len(observations):
            raise Purchase(dict(action="advance", index=i, pct=pct, previous_pct=paid[i],
                                next_targets=32768*(pct-paid[i])))
        item = observations[used]
        q.check(type(item) is dict and set(item) == {"index", "pct", "train", "validation"}
                and type(item["index"]) is int and item["index"] == i and type(item["pct"]) is int
                and item["pct"] == pct, "Unexpected purchase")
        pair = {k: item[k] for k in ("train", "validation")}
        for k, curve in pair.items():
            q.check(isinstance(curve, list) and len(curve) == 1+pct//5
                    and all(type(v) in (int, float) and 0 < v < math.inf for v in curve)
                    and (i not in curves or curves[i][k] == curve[:1+paid[i]//5]),
                    "Invalid, changed or future observation")
        used += 1
        paid[i], curves[i] = pct, pair
        return pair

    try:
        lock = {k: {"model": model[k]} for k in ("fixed", "flex")}
        choice, pct = q.decide(name, c, buy, lock)
        q.check(used == len(observations), "Unused observations")
        result.update(action="retrain", index=choice, pct=pct, config=c["configs"][choice],
                      fresh_seed=seed+1, deployment_targets=32768*pct)
    except Purchase as request:
        result.update(request.args[0])
    return dict(result, search_targets_spent=32768*sum(paid), steps_to_reach=16*result["pct"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", required=True, choices=q.MENUS)
    parser.add_argument("--architecture", required=True, choices=q.ARCH)
    parser.add_argument("--train-bytes", type=int, required=True, choices=q.books.TRAIN_BYTES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task", choices=("fixed", "flex"), required=True)
    parser.add_argument("--observations", type=Path)
    args = vars(parser.parse_args())
    path = args.pop("observations")
    observations = q.read(path) if path else []
    print(json.dumps(recommend(q.read(MODEL), **args, observations=observations), indent=2))


if __name__ == "__main__":
    main()
