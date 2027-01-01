"""Seal the companion choices, then report paired fresh test loss and replay cost.

python -m scripts.recipe_companion plan ROOT
Train only ROOT/extra.json with recipe_train into ROOT/extra.
python -m scripts.recipe_companion report ROOT OUT

The planning path receives job specifications and decisions only. It cannot
select a setting by its measured loss. The original strict study is unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from scripts import recipe_generate as gen, recipe_plan as design, recipe_refit as refit
from scripts import recipe_results as results, recipe_unwrap as unwrap
from tdmodel.horizon_metrics import check, loads, number, read, sha

REVISION = {"qwen", "trace", "projected", "shuffled", "static", "numerical", "keep"}
ARMS = {"unwrapped": refit.GEN_ARMS, "revise": REVISION}
PRIMARY = {"unwrapped": "trace", "revise": "projected"}
CHARGES = ("input_tokens", "output_tokens", "elapsed_s", "gpu_s")


def key(task, settings):
    check(gen.parse(json.dumps(settings, allow_nan=False)) == settings, "Invalid settings")
    return (task, *(settings[k] for k in refit.SETTINGS))


def original(task, options, decisions, choices, audits):
    """Restore the measured cost of each generation, including invalid replies."""
    refit._validate(decisions, task, "gen", options)
    check(choices.keys() == audits.keys() == refit.GEN_ARMS, f"Missing generation: {task}")
    picks = {}
    for arm, row in decisions["arms"].items():
        charge = refit._charge("gen", arm, row)
        if row["calls"]:
            setting, entry = unwrap.recover(row["calls"][0])
            check(entry == audits[arm], f"Changed unwrap audit: {task}/{arm}")
        else:
            setting = row["choice"]
            check(audits[arm]["fallback"] is False, "Invalid control fallback")
        check(setting == choices[arm], f"Changed generation: {task}/{arm}")
        charge["fallback"] = audits[arm]["fallback"]
        probes = [options[k]["id"] for k in design.PROBES] if row["uses_probes"] else []
        picks[arm] = dict(**charge, settings=setting, probes=probes, finished=[])
    return picks


def revised(task, doc, draft, base):
    check(doc["task"] == task and doc["arms"].keys() == REVISION, f"Incomplete revision: {task}")
    check(draft["task"] == task and results.settings(draft) == base["settings"],
          f"Revision draft differs from original Qwen: {task}")
    check(len(doc["arms"]["qwen"]["calls"]) == 1, f"Missing Qwen call: {task}")
    reference = doc["arms"]["qwen"]["calls"][0]
    picks = {}
    for name, arm in doc["arms"].items():
        calls = arm["calls"]
        n = 0 if name in ("keep", "numerical") else 1
        check(isinstance(calls, list) and len(calls) == n and number(arm["prediction_s"])
              and arm["prediction_s"] >= 0, f"Bad revision charge: {task}/{name}")
        charge = {k: base[k] for k in CHARGES}
        probes = list(base["probes"])
        if name == "keep":
            check(arm["choice"] == base["settings"], "Keep must preserve the original draft")
        elif draft["id"] not in probes:
            probes.append(draft["id"])
        fallback = False
        if calls:
            call = calls[0]
            check(type(call["input_tokens"]) is int and type(call["output_tokens"]) is int
                  and call["input_tokens"] == reference["input_tokens"] > 0
                  and 0 < call["output_tokens"] <= call["max_new_tokens"] == gen.MAX_NEW_TOKENS
                  and all(number(call[k]) and call[k] >= 0 for k in ("elapsed_s", "gpu_s"))
                  and all(call.get(k) == reference.get(k) for k in ("identity", "seed"))
                  and call.get("choice", arm["choice"]) == arm["choice"]
                  and type(call["fallback"]) is bool and
                  (not call["fallback"] or arm["choice"] == base["settings"]),
                  f"Unmatched call: {task}/{name}")
            for k in CHARGES:
                charge[k] += call[k]
            fallback = call["fallback"]
        picks[name] = dict(**charge, probes=probes, finished=[], settings=arm["choice"],
                           prediction_s=base["prediction_s"]+arm["prediction_s"],
                           fallback=fallback, draft=draft["id"])
    return picks


def prepare(root):
    """Read inputs to the plan, never bank, draft, or test training receipts."""
    hashes = {}

    def load(name):
        raw = (root/name).read_bytes()
        hashes[name] = design.sha(raw)
        return loads(raw)

    raw_bank = (root/"bank.json").read_bytes()
    tasks = refit._bank(raw_bank)
    hashes["bank.json"] = design.sha(raw_bank)
    fits, all_drafts = {}, {}
    for row in load("refit.json"):
        task, option = row["task"], row["option"]
        base = tasks[task][design.PROBES[0]]
        settings = results.settings(row)
        item = key(task, settings)
        check(re.fullmatch(r"F\d{2}", option) and row == dict(base, **settings, id=f"{task}-{option}",
              option=option, seed=base["seed"]+100000, test=True) and row["test"] is True
              and item not in fits, f"Wrong or duplicate primary refit: {row['id']}")
        fits[item] = row["id"]
    check(len(set(fits.values())) == len(fits) and {k[0] for k in fits} == set(tasks),
          "Incomplete or duplicate primary refit ids")
    if (root/"drafts.json").exists():
        for row in load("drafts.json"):
            task, rid = row["task"], row["id"]
            base = tasks[task][design.PROBES[0]]
            check(re.fullmatch(task+r"-D\d+", rid) and rid not in all_drafts
                  and row["test"] is False and all(row[k] == base[k] for k in
                  ("seed", "architecture", "train_bytes", "steps", "batch", "width", "layers", "corpus")),
                  f"Bad draft plan: {rid}")
            all_drafts[rid] = row
    choices, audit = load("unwrapped.json"), load("unwrap_audit.json")
    check(choices.keys() == audit["tasks"].keys() == tasks.keys()
          and hashes["unwrapped.json"] == audit["unwrapped_sha256"], "Changed unwrap inputs")
    check({x.stem for x in (root/"revisions").glob("*.json")} == tasks.keys(), "Wrong revision set")
    picks, extra, used_drafts = {}, [], set()
    for task, options in sorted(tasks.items()):
        path = f"decisions/{task}-gen.json"
        initial = original(task, options, load(path), choices[task], audit["tasks"][task])
        check(hashes[path] == audit["decisions_sha256"][Path(path).name], "Changed generation receipt")
        revision = load(f"revisions/{task}.json")
        available = {r["id"]: r for r in options.values()} | all_drafts
        check(revision["draft"] in available, f"Unknown draft: {task}")
        if revision["draft"] in all_drafts:
            check(all(results.settings(r) != initial["qwen"]["settings"] for r in options.values()),
                  f"Duplicate draft prefix: {task}")
            used_drafts.add(revision["draft"])
        follow = revised(task, revision, available[revision["draft"]], initial["qwen"])
        picks[task] = dict(unwrapped=initial, revise=follow)
        base = options[design.PROBES[0]]
        count = 0
        for group in picks[task].values():
            for arm, pick in sorted(group.items()):
                item = key(task, pick["settings"])
                if item not in fits:
                    option = f"X{count:02d}"
                    count += 1
                    fits[item] = f"{task}-{option}"
                    extra.append(dict(base, **pick["settings"], option=option, id=fits[item],
                                      test=True, seed=base["seed"]+100000))
                pick["fit"] = fits[item]
    check(used_drafts == all_drafts.keys(), "Unassigned draft jobs")
    check(all(sha(root/path) == digest for path, digest in hashes.items()), "Inputs changed during planning")
    return picks, extra, dict(inputs_sha256=hashes, primary=PRIMARY)


def plan(root):
    picks, extra, seal = prepare(root)
    design.save(root/"extra_seal.json", seal)
    design.save(root/"extra_picks.json", picks)
    design.save(root/"extra.json", extra)
    return picks, extra


def test_receipts(root, kind, rows):
    data = {}
    for row in rows:
        rid = row["id"]
        obj = read(root/kind/f"{rid}.json")
        check(obj["row"] == row and obj["status"] == "completed" and obj["row"]["test"] is True
              and obj["targets"] == row["steps"]*row["batch"]*64 and obj["test_targets"] == design.FOLD-64
              and all(number(obj[k]) and obj[k] > 0 for k in ("test", "train_seconds", "test_seconds")),
              f"Invalid test receipt: {rid}")
        data[rid] = obj
    return data


def measure(task, arm, pick, bank, fit):
    # Count four shared probes in the same way as the direct-design study.
    probes = pick["probes"]
    charge = results.measure("gen", arm, dict(pick, probes=probes[:4]), task, bank, fit)
    if len(probes) == 5:
        draft = bank[probes[4]]
        charge["targets"] += draft["targets"] // 5
        charge["full_fits"] = charge["targets"]/fit["targets"]
        charge["probes_s"] += draft["prefix_seconds"]
        charge["seconds"] += draft["prefix_seconds"]
        charge["usd"] = charge["seconds"]*results.USD_PER_SECOND
    return charge


def paired(picks, bank, fits):
    rows = []
    for book in design.BOOKS:
        for i, size in enumerate(design.TRAIN):
            task = design.plan(book, i)[0]["task"]
            data = bank[f"{task}-P0"]["data_sha256"]
            keep = picks[task]["unwrapped"]["qwen"]
            own = fits[keep["fit"]]
            splits = own["data_sha256"]
            check(splits == dict(data, test=splits["test"]) and len(set(splits.values())) == 3,
                  f"Overlapping test splits: {task}")
            for exp, group in picks[task].items():
                base = group["qwen"]["fit"]
                reference = fits[base]["test"]
                for arm, p in sorted(group.items()):
                    fit = fits[p["fit"]]
                    r = fit["row"]
                    check(fit["data_sha256"] == splits and all(bank[k]["data_sha256"] == data
                          for k in p["probes"]), f"Inconsistent data: {task}/{arm}")
                    delta = fit["test"]-reference
                    rows.append(dict(task=task, book=book, architecture=r["architecture"], parameters=r["parameters"],
                        train_bytes=size, reuse="high_reuse" if i == 0 else "low_reuse",
                        seed=r["seed"], experiment=exp, arm=arm, fit=p["fit"], qwen_fit=base,
                        changed=int(p["fit"] != base), fallback=int(p["fallback"]), **p["settings"],
                        probes=" ".join(p["probes"]), test_loss=fit["test"], qwen_test_loss=reference,
                        delta_vs_qwen=delta, outcome=results.outcome(delta),
                        keep_fit=keep["fit"], changed_vs_keep=int(p["fit"] != keep["fit"]),
                        delta_vs_keep=fit["test"]-own["test"], **measure(task, arm, p, bank, fit)))
    return rows


def panels(rows):
    panels = {}
    for name in ("pooled", "gelu", "swiglu", "high_reuse", "low_reuse"):
        panel = panels[name] = {}
        for exp, arms in ARMS.items():
            panel[exp] = {}
            for arm in sorted(arms):
                subset = [r for r in rows if r["experiment"] == exp and r["arm"] == arm
                          and name in ("pooled", r["architecture"], r["reuse"])]
                if not subset:
                    continue
                stats = results.summary(subset, results.by_book(subset))
                if exp == "revise":
                    vs_keep = [dict(r, delta_vs_qwen=r["delta_vs_keep"], changed=r["changed_vs_keep"])
                               for r in subset]
                    alt = results.summary(vs_keep, results.by_book(vs_keep))
                    stats.update(changed_vs_keep=alt["changed"], delta_vs_keep=alt["delta_vs_qwen"],
                                 ci95_vs_keep=alt["ci95"])
                panel[exp][arm] = stats
    return panels


def report(root, out):
    picks, extra, seal = prepare(root)
    check(read(root/"extra_seal.json") == seal and read(root/"extra_picks.json") == picks
          and read(root/"extra.json") == extra, "Companion seal mismatch")
    bank = results.receipts(root, "bank", read)
    drafts = results.receipts(root, "drafts", read) if (root/"drafts.json").exists() else {}
    refits = test_receipts(root, "refit", read(root/"refit.json"))
    additional = test_receipts(root, "extra", extra)
    rows = paired(picks, bank | drafts, refits | additional)
    summary = dict(primary=PRIMARY, reference="qwen", unit="nats per byte",
                   bootstrap=dict(draws=results.DRAWS, seed=results.SEED, unit="book", method="paired percentile"),
                   interpretation="Negative deltas favor the arm. Average both contexts within each book. "
                                  "Revision fallback counts apply to the second call only.",
                   cost_basis="Charge one initial Qwen call to all revision policies. Reuse a draft prefix "
                              "when it matches a paid probe. Keep skips draft evaluation and revision. "
                              "Charge each policy for its own fresh fit even when physically shared.",
                   usd_per_second=results.USD_PER_SECOND, script_sha256=sha(__file__),
                   seal_sha256=sha(root/"extra_seal.json"), unwrap_counts=read(root/"unwrap_audit.json")["counts"],
                   audit={k: results.audit(root, k, v) for k, v in
                          (("bank", bank), ("drafts", drafts), ("refit", refits), ("extra", additional))},
                   panels=panels(rows))
    path = out/"extra_paired.csv"
    table = results.table(rows)
    check(not path.exists() or path.read_bytes() == table, f"Refusing to replace {path}")
    design.save(out/"extra_summary.json", summary)
    if not path.exists():
        with path.open("xb") as f:
            f.write(table)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("plan").add_argument("root", type=Path)
    run = commands.add_parser("report")
    run.add_argument("root", type=Path)
    run.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        picks, extra = plan(args.root)
        print(f"Sealed {len(picks)} tasks. Planned {len(extra)} additional fresh fits.")
    else:
        report(args.root, args.out)


if __name__ == "__main__":
    main()
