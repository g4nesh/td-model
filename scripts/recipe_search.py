"""Issue paired Qwen proposals without revealing outcomes beyond the first fifth.

Start alongside recipe_train once the first four probes are available. This process
does not read test results or select winners by final validation loss.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from scripts import recipe_forecast as fc, recipe_generate as gen
from scripts.recipe_plan import BOOKS, GRID, plan, save, sha
from scripts.recipe_propose import Proposer

FROZEN = "6666931dd964671533ea64aca6783f15e8dad342edf3ea13272871124dfc9089"
FREE = ("qwen", "trace", "split", "static", "shuffled")
REPEATED = ("qwen", "trace", "observed", "rank", "static", "shuffled")
KEYS = ("lr", "optimizer", "schedule", "wd")


def settings(row):
    return {k: row[k] for k in KEYS}


def read_prefix(root, row):
    path = root/"bank"/(row["id"]+".json")
    data = json.loads(path.read_bytes())
    if (data["status"] != "completed" or data["row"] != row or row["test"]
            or data["test"] is not None or data["grid"][:5] != [i*row["steps"]//20 for i in range(5)]):
        raise ValueError(f"Invalid probe {path}")
    visible = {k: data[k][:5] for k in ("train", "validation")}
    if any(len(x) != 5 for x in visible.values()):
        raise ValueError("Incomplete prefix")
    return dict({k: v for k, v in row.items() if k != "test"}, **visible)


def advise(rows, values, mode, seed):
    public = [dict(id=r["option"], **settings(r),
                   **{k: r[k] for k in ("train", "validation") if k in r}) for r in rows]
    if values is None:
        return public
    if mode == "shuffled":
        # Sattolo's algorithm. No advice remains on its own recipe.
        values = list(values)
        rng = random.Random(seed)
        for i in range(len(values)-1, 0, -1):
            j = rng.randrange(i)
            values[i], values[j] = values[j], values[i]
    for rank, i in enumerate(sorted(range(len(rows)), key=values.__getitem__), 1):
        if mode == "rank":
            public[i]["rank"] = rank
        else:
            public[i]["forecast"] = float(values[i])
    return public


def observe(model, probes, arm):
    if arm == "qwen":
        return None
    if arm == "static":
        return [fc.predict_plan(model, r) for r in probes]
    if arm == "split":
        return [fc.split(r) for r in probes]
    return [fc.predict(model, r) for r in probes]


def freeform(proposer, model, probes, context, seed):
    arms = {}
    for arm in FREE:
        start = time.perf_counter()
        observed = observe(model, probes, arm)
        hist = advise(probes, observed, arm, seed+10)
        prediction = 0. if arm == "qwen" else time.perf_counter()-start
        call = gen.generate(proposer, hist, context, seed)
        arms[arm] = dict(choice=call["choice"], uses_probes=True,
                         calls=[call], prediction_s=prediction)
    for arm in ("best_trace", "early", "default"):
        start = time.perf_counter()
        if arm == "best_trace":
            choice = settings(min(probes, key=lambda r: fc.predict(model, r)))
        elif arm == "early":
            choice = settings(min(probes, key=lambda r: r["validation"][-1]))
        else:
            choice = gen.FALLBACK.copy()
        arms[arm] = dict(choice=choice, uses_probes=arm != "default", calls=[],
                         prediction_s=time.perf_counter()-start)
    return arms


def menu(proposer, model, probes, candidates, reveal, context, seed):
    arms = {}
    for arm in (*REPEATED, "numerical"):
        history = list(probes)
        remaining = {r["option"]: r for r in candidates}
        choices, calls, advice = [], [], []
        prediction = 0.
        for turn in range(3):
            start = time.perf_counter()
            rows = list(remaining.values())
            observed = observe(model, history, arm)
            if arm in ("qwen", "observed"):
                future = None
            elif arm == "static":
                future = [fc.predict_plan(model, r) for r in rows]
            else:
                future = [fc.predict_transfer(model, history, r) for r in rows]
            hist = advise(history, observed, arm, seed+10+turn)
            options = advise(rows, future, arm, seed+20+turn)
            if arm != "qwen":
                prediction += time.perf_counter()-start
            if arm == "numerical":
                choice = min(options, key=lambda x: x["forecast"])["id"]
                advice.append({x["id"]: x["forecast"] for x in options})
            else:
                result = proposer.choose(options, hist, context, seed+turn)
                choice = result["choice"]
                calls.append(result)
            choices.append(choice)
            row = remaining.pop(choice)
            if turn < 2:
                history.append(reveal(row))
        arms[arm] = dict(choice=choices, uses_probes=True, calls=calls,
                         prediction_s=prediction, projections=advice)
    arms["grid"] = dict(choice=list(GRID), uses_probes=False, calls=[], prediction_s=0.)
    return arms


def static_context(row, title):
    return (f"Train a {row['parameters']}-parameter {row['architecture']} byte Transformer "
            f"from scratch on {title} ({row['train_bytes']} training bytes). "
            f"{row['steps']} updates of {row['batch']*64} bytes. All trials use the same "
            "initialization and batches. Rates warm up for 5%, then stay flat or decay "
            "to 10% of peak on a cosine schedule.")


def run(root, folder, modes, batch_size):
    frozen = (root/"frozen.json").read_bytes()
    if sha(frozen) != FROZEN:
        raise ValueError("Wrong frozen model")
    model = json.loads(frozen)
    tasks = [plan(book, k) for book in BOOKS for k in (0, 1)]
    names = {b["corpus"]: b["title"] for b in json.loads((root/"books.json").read_bytes())}
    receipt = {p.name: sha(p.read_bytes()) for p in Path(__file__).parent.glob("recipe_*.py")
               if p.stem.split("_")[1] in ("generate", "plan", "forecast", "search", "propose")}
    receipt["frozen"] = FROZEN
    print("Loading verified Qwen", flush=True)
    proposer = Proposer(folder, batch_size=batch_size)
    save(root/"startup"/f"{time.time_ns()}.json", proposer.startup)
    print("Ready", flush=True)
    for mode in modes:
        for rows in tasks:
            first = rows[0]
            task = first["task"]
            path = root/"decisions"/f"{task}-{mode}.json"
            if path.exists():
                if json.loads(path.read_bytes())["receipt"] != receipt:
                    raise ValueError("Search code changed since previous decision")
                continue
            required = rows[:4] if mode == "gen" else rows
            while not all((root/"bank"/(r["id"]+".json")).is_file() for r in required):
                time.sleep(3)
            probes = [read_prefix(root, r) for r in rows[:4]]
            context = static_context(first, names[first["corpus"]])
            seed = first["seed"]*100 + (10 if first["train_bytes"] == 65536 else 50)
            if mode == "gen":
                arms = freeform(proposer, model, probes, context, seed)
            else:
                candidates = [{k: v for k, v in r.items() if k != "test"} for r in rows[4:]]
                originals = {r["id"]: r for r in rows[4:]}
                arms = menu(proposer, model, probes, candidates,
                            lambda r: read_prefix(root, originals[r["id"]]), context, seed)
            tokens = {tuple(c["input_tokens"] for c in a["calls"]) for a in arms.values() if a["calls"]}
            if len(tokens) != 1:
                raise ValueError("Paired token charges differ")
            save(path, dict(task=task, experiment=mode, arms=arms, receipt=receipt,
                            issued_ns=time.time_ns()))
            print(task, mode, "sealed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--modes", nargs="+", choices=["gen", "menu"], default=["gen", "menu"])
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.model, args.modes, args.batch_size)
