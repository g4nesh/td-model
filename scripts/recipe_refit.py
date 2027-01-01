"""Seal all decisions before consulting the paid finalists' validation results.

python -m scripts.recipe_refit runs/recipe-2027-01-01

The refit plan contains no endpoint values. Train it separately with recipe_train.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import recipe_generate as generation, recipe_plan as plan
from scripts.recipe_train import GRID as STEPS
from tdmodel.horizon_metrics import check, loads, number


GEN_ARMS = frozenset(("qwen", "trace", "split", "static", "shuffled", "best_trace",
                      "early", "default"))
MENU_ARMS = frozenset(("qwen", "trace", "observed", "rank", "static", "shuffled",
                       "numerical", "grid"))
ARMS = {"gen": GEN_ARMS, "menu": MENU_ARMS}
CONTROLS = {"best_trace", "early", "default", "numerical", "grid"}
SETTINGS = ("optimizer", "lr", "schedule", "wd")


def _settings(row):
    return {k: row[k] for k in SETTINGS}


def _bank(raw):
    rows = loads(raw)
    expected = [r for book in plan.BOOKS for i in range(len(plan.TRAIN)) for r in plan.plan(book, i)]
    check(isinstance(rows, list) and len(rows) == len(expected), "Incomplete recipe bank")
    wanted = {row["id"]: row for row in expected}
    by_task = {}
    for row in rows:
        check(isinstance(row, dict) and wanted.pop(row.get("id"), None) == row
              and row["test"] is False, "Unexpected or duplicate bank row")
        by_task.setdefault(row["task"], {})[row["option"]] = row
    return by_task


def _charge(exp, name, arm):
    calls = arm["calls"]
    n = 0 if name in CONTROLS else (3 if exp == "menu" else 1)
    check(isinstance(calls, list) and len(calls) == n, f"Wrong LLM call count for {name}")
    check(arm["uses_probes"] is (name not in ("default", "grid")), f"Probe charge for {name}")
    check(number(arm["prediction_s"]) and arm["prediction_s"] >= 0, "Invalid predictor time")
    for call in calls:
        check(all(type(call[key]) is int and call[key] > 0
                  for key in ("input_tokens", "output_tokens")), "Invalid token counts")
        check(all(number(call[key]) and call[key] >= 0 for key in ("gpu_s", "elapsed_s")),
              "Invalid inference time")
        check(type(call.get("fallback", False)) is bool, "Invalid fallback flag")
        if exp == "gen":
            cap = generation.MAX_NEW_TOKENS
            check(call.get("max_new_tokens", cap) == cap and call["output_tokens"] <= cap,
                  "Generation cap mismatch")
            check(not call.get("fallback") or arm["choice"] == generation.FALLBACK,
                  "Unexpected fallback settings")
        else:
            check(call["output_tokens"] == 4 and not call.get("fallback"), "Expected four menu votes")
    return dict(input_tokens=sum(c["input_tokens"] for c in calls),
                output_tokens=sum(c["output_tokens"] for c in calls),
                elapsed_s=sum(c["elapsed_s"] for c in calls),
                gpu_s=sum(c["gpu_s"] for c in calls), prediction_s=arm["prediction_s"],
                fallback=any(c.get("fallback", False) for c in calls))


def _validate(obj, task, exp, rows):
    check(obj["task"] == task and obj["experiment"] == exp and obj["arms"].keys() == ARMS[exp],
          f"Missing or unexpected arm, task or experiment in {task}-{exp}")
    arms = obj["arms"]
    for name, arm in arms.items():
        _charge(exp, name, arm)
        choice = arm["choice"]
        if exp == "gen":
            generation.parse(json.dumps(choice, allow_nan=False))
            if name in ("best_trace", "early"):
                check(choice in [_settings(rows[p]) for p in plan.PROBES], "Not a probe recipe")
            if name == "default":
                check(choice == generation.FALLBACK, "Wrong default recipe")
        else:
            check(isinstance(choice, list) and len(choice) == 3
                  and all(isinstance(k, str) and k in rows and k.startswith("M") for k in choice)
                  and len(set(choice)) == 3, "Three distinct menu choices required")
            if name == "grid":
                check(tuple(choice) == plan.GRID, "Wrong fixed grid")
        if name not in CONTROLS:
            check([c["input_tokens"] for c in arm["calls"]] ==
                  [c["input_tokens"] for c in arms["qwen"]["calls"]],
                  f"Unmatched input budget for {task}-{exp}-{name}")
            for i, (call, base) in enumerate(zip(arm["calls"], arms["qwen"]["calls"], strict=True)):
                check(call.get("seed") == base.get("seed")
                      and call.get("identity") == base.get("identity"), "Unmatched seed or model")
                expected = choice if exp == "gen" else choice[i]
                check("choice" not in call or call["choice"] == expected, "Choice differs from call")


def seal(root):
    """Validate the entire batch in memory and pin the exact bytes used for selection."""
    bank = (root/"bank.json").read_bytes()
    tasks = _bank(bank)
    documents, hashes = {}, {}
    for task in tasks:
        documents[task] = {}
        for exp in ARMS:
            name = f"{task}-{exp}.json"
            raw = (root/"decisions"/name).read_bytes()
            obj = loads(raw)
            _validate(obj, task, exp, tasks[task])
            documents[task][exp] = obj["arms"]
            hashes[name] = plan.sha(raw)
    check({p.name for p in (root/"decisions").glob("*.json")} == hashes.keys(),
          "Unrecognized decision files")
    record = dict(bank_sha256=plan.sha(bank), decisions_sha256=hashes)
    plan.save(root/"seal.json", record)
    return tasks, documents, record


def _endpoint(root, row):
    """Read only a selected menu receipt after all tasks and arms have been sealed."""
    raw = (root/"bank"/(row["id"]+".json")).read_bytes()
    receipt = loads(raw)
    check(receipt["row"] == row and receipt["status"] == "completed"
          and receipt["test"] is None and receipt["test_targets"] == 0,
          f"Invalid or unblinded bank receipt for {row['id']}")
    check(receipt["grid"] == [row["steps"]*i//20 for i in STEPS]
          and len(receipt["validation"]) == len(STEPS), "Wrong validation horizon")
    value = receipt["validation"][-1]
    check(number(value) and value > 0 and value == receipt["probes"]["validation"][-1],
          "Invalid final validation loss")
    return value, plan.sha(raw)


def build(root):
    root = Path(root)
    tasks, documents, record = seal(root)
    picks, refits = {}, []
    for task, rows in sorted(tasks.items()):
        picks[task] = {}
        reference = rows[plan.PROBES[0]]
        probes = [rows[p]["id"] for p in plan.PROBES]
        fits, endpoints = {}, {}
        for exp, arms in documents[task].items():
            results = picks[task][exp] = {}
            for name, arm in sorted(arms.items()):
                pick = _charge(exp, name, arm)
                pick.update(probes=probes if arm["uses_probes"] else [], finished=[])
                choice = arm["choice"]
                if exp == "menu":
                    pick["finished"] = [rows[k]["id"] for k in choice]
                    for key in choice:
                        if key not in endpoints:
                            endpoints[key] = _endpoint(root, rows[key])
                    losses = {k: endpoints[k][0] for k in choice}
                    winner = min(choice, key=losses.get)  # First proposal wins exact ties.
                    pick.update(option=winner, validation=losses,
                                receipt_sha256={k: endpoints[k][1] for k in choice})
                    choice = _settings(rows[winner])
                key = tuple(choice[k] for k in SETTINGS)
                if key not in fits:
                    option = f"F{len(fits):02d}"
                    fits[key] = f"{task}-{option}"
                    refits.append(dict(reference, **choice, option=option, id=fits[key],
                                       seed=reference["seed"]+100000, test=True))
                results[name] = dict(pick, fit=fits[key], settings=choice)
    # Detect concurrent edits before publishing any picks or a runnable plan.
    check(seal(root)[2] == record, "Decisions changed during selection")
    plan.save(root/"picks.json", picks)
    plan.save(root/"refit.json", refits)
    return picks, refits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    decisions, jobs = build(parser.parse_args().root)
    print(f"Sealed {len(decisions)} tasks. Planned {len(jobs)} distinct fresh refits.")
