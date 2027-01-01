"""Companion analysis of free-form recipes before any outcomes enter selection.

python -m scripts.recipe_unwrap runs/recipe-2027-01-01

The primary decisions, their strict parser and the original charges stay intact.
No search receipts, validation outcomes, menu decisions or test data are used.
"""
from __future__ import annotations

import argparse
from decimal import InvalidOperation
import json
from pathlib import Path
import re

from scripts import recipe_generate as generation, recipe_plan as plan, recipe_refit as refit
from tdmodel.horizon_metrics import check, loads, sha


FENCE = re.compile(r"```(?:json)?\r?\n([^`]*?)\r?\n```")


def recover(call):
    """Allow one exact outer fence on an otherwise strictly valid response."""
    text = call["response"]
    check(isinstance(text, str), "Missing raw Qwen response")
    try:
        original = generation.parse(text)
        original_error = None
    except (InvalidOperation, ValueError) as exc:
        original, original_error = generation.FALLBACK.copy(), str(exc)
    failed = original_error is not None
    check(call["fallback"] is failed and call["choice"] == original, "Strict decision mismatch")
    choice, error, recovered = original, original_error, False
    match = FENCE.fullmatch(text)
    if failed and match:
        try:
            choice = generation.parse(match[1])
            recovered, error = True, None
        except (InvalidOperation, ValueError) as exc:
            error = str(exc)
    return choice, dict(response_sha256=plan.sha(text.encode()), original_choice=original,
                        original_fallback=failed, original_error=original_error,
                        recovered=recovered, changed=original != choice,
                        fallback=failed and not recovered, error=error)


def build(root):
    root = Path(root)
    choices, tasks, hashes = {}, {}, {}
    for book in plan.BOOKS:
        for i in range(len(plan.TRAIN)):
            rows = plan.plan(book, i)
            task = rows[0]["task"]
            filename = f"{task}-gen.json"
            raw = (root/"decisions"/filename).read_bytes()
            hashes[filename] = plan.sha(raw)
            doc = loads(raw)
            refit._validate(doc, task, "gen", {r["option"]: r for r in rows})
            choices[task], tasks[task] = {}, {}
            for name, arm in doc["arms"].items():
                if arm["calls"]:
                    choice, entry = recover(arm["calls"][0])
                else:
                    choice = arm["choice"]
                    entry = dict(response_sha256=None, original_choice=choice, original_fallback=False,
                                 original_error=None, recovered=False, changed=False, fallback=False,
                                 error=None)
                choices[task][name], tasks[task][name] = choice, entry
    check({p.name: sha(p) for p in (root/"decisions").glob("*-gen.json")} == hashes,
          "Unexpected or changed free-form decisions")
    outputs = [v for group in tasks.values() for v in group.values() if v["response_sha256"]]
    counts = {k: sum(v[k] for v in outputs) for k in ("original_fallback", "recovered", "fallback",
                                                       "changed")}
    counts["generated"] = len(outputs)
    plan.save(root/"unwrapped.json", choices)
    audit = dict(tasks=tasks, counts=counts, decisions_sha256=hashes,
                 unwrapped_sha256=sha(root/"unwrapped.json"), source_sha256=sha(__file__),
                 parser_sha256=sha(generation.__file__), fence_pattern=FENCE.pattern)
    plan.save(root/"unwrap_audit.json", audit)
    return choices, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    _, report = build(parser.parse_args().root)
    print(json.dumps(report["counts"], sort_keys=True))
