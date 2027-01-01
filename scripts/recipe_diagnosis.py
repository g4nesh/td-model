"""Post-study checks. Never use the complete audit bank to pick a finalist."""
import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

from scripts import recipe_forecast as fc, recipe_plan as design, recipe_search as choices
from tdmodel.horizon_metrics import check, read, sha


def concordance(values, ends, pairs):
    # Tied predictions earn half credit. True ties are not informative.
    results = []
    for i, j in pairs:
        if ends[i] != ends[j]:
            delta = (values[i]-values[j])*(ends[i]-ends[j])
            results.append(1 if delta > 0 else .5 if delta == 0 else 0)
    return mean(results) if results else None


def evaluate(root, task_rows, model, direct):
    observed = [choices.read_prefix(root,r) for r in task_rows]
    planned = [fc.predict_plan(model,r) for r in task_rows]
    early = [r["validation"][-1] for r in observed]
    trace = [fc.predict(model,r) for r in observed]
    projected = [fc.predict_transfer(model,observed[:4],r) for r in task_rows[4:]]
    # Only after predictions have been made do we open the held-out endpoints.
    ends = [read(root/"bank"/(r["id"]+".json"))["validation"][-1] for r in task_rows]
    ordering = list(combinations(range(len(task_rows)),2))
    probe_pairs = list(combinations(range(4),2))
    untried = list(combinations(range(16),2))
    task = task_rows[0]["task"]
    probe_settings = [choices.settings(r) for r in observed[:4]]
    gen = direct[task]
    revision = read(root/"revisions"/(task+".json"))
    menu = read(root/"decisions"/(task+"-menu.json"))["arms"]
    scores = dict(
        probe_early=concordance(early,ends,probe_pairs),
        probe_trace=concordance(trace,ends,probe_pairs),
        probe_settings=concordance(planned,ends,probe_pairs),
        all_early=concordance(early,ends,ordering),
        all_trace=concordance(trace,ends,ordering),
        all_settings=concordance(planned,ends,ordering),
        untried_settings=concordance(planned[4:],ends[4:],untried),
        untried_projected=concordance(projected,ends[4:],untried),
        qwen_reused_probe=gen["qwen"] in probe_settings,
        advised_reused_probe=gen["trace"] in probe_settings,
        qwen_new_rate=revision["arms"]["qwen"]["new_rate"],
        projected_new_rate=revision["arms"]["projected"]["new_rate"],
        menu_different_sequence=menu["qwen"]["choice"] != menu["trace"]["choice"],
        menu_different_set=set(menu["qwen"]["choice"]) != set(menu["trace"]["choice"]))
    return scores


def report(root, out):
    check((root/"repeat.json").exists() and all((root/"repeat"/(r["id"]+".json")).is_file()
          for r in read(root/"repeat.json")), "Wait for fresh fits")
    check(sha(root/"frozen.json") == choices.FROZEN, "Wrong fit")
    model, direct = read(root/"frozen.json"), read(root/"unwrapped.json")
    results = {}
    for i in (0,1):
        for book in design.BOOKS:
            rows = design.plan(book,i)
            results[rows[0]["task"]] = evaluate(root,rows,model,direct)
    rates = {k:mean(float(row[k]) for row in results.values() if row[k] is not None)
             for k in next(iter(results.values()))}
    design.save(out/"diagnosis.json",dict(mean=rates, tasks=results,
        interpretation="Post hoc diagnostic on validation endpoints. Values are mean within-task "
        "pairwise ordering accuracy or proportion of tasks. Pairs are dependent and not replicates."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    report(args.root,args.out)
