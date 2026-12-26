"""Pool 800-step targets and summarize all locked methods, including weaker controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tdmodel.horizon_metrics import compare, evaluate, score, SEED, DRAWS


def long_panel(root, metrics):
    plan = sorted((r for r in json.loads((root/"plan.json").read_text()) if r["steps"] == 800),
                  key=lambda r:r["run_id"])
    ids = [r["run_id"] for r in plan]
    if len(plan) != 60 or len(set(ids)) != 60:
        raise ValueError("Expected 60 held long runs")
    rows = [json.loads(s) for s in (root/"forecasts/predictions.jsonl").read_text().splitlines()]
    by_key = {(r["run_id"],r["method"]):r["prediction"] for r in rows}
    truth = np.array([json.loads((root/"outcomes"/f"{rid}.json").read_text())["future"] for rid in ids])
    arrays = {m:np.array([by_key[rid,m] for rid in ids]) for m in metrics["population"]["methods"]}
    scores = {m:score(a,truth) for m,a in arrays.items()}
    for m, value in scores.items():
        expected = np.mean([s["trajectory_mae"] for c,s in metrics["methods"][m]["by_cohort"].items()
                            if c.startswith("800-")])
        if abs(expected-value["trajectory_mae"]) > 1e-12:
            raise ValueError("Inconsistent 800-step aggregation")
    contrasts = [("law_schedule_power","anchor"), ("law_schedule_power","time_interp"),
                 ("law_schedule_power","law_lr_integral"), ("anchor","time_interp"),
                 ("anchor_first","anchor"), ("anchor_decay","anchor"), ("anchor_state","anchor"),
                 ("anchor_600","anchor"), ("law_schedule_power_600","law_schedule_power"),
                 ("blend_600","anchor"), ("blend","anchor"), ("calibrated_first","anchor_600")]
    tests = {}
    for unit in ("recipe","lr"):
        groups = np.array([r[unit] for r in plan])
        labels = sorted(set(r[unit] for r in plan))
        samples = np.random.default_rng(SEED).integers(0,len(labels),(DRAWS,len(labels)))
        tests[unit] = {"groups":labels, "results":{
            f"{a}_vs_{b}":compare(abs(arrays[b]-truth),abs(arrays[a]-truth),groups,labels,samples)
            for a,b in contrasts}}
    twins = sorted({r["seed"] for r in plan})
    index = {(r["seed"],r["schedule"]):i for i,r in enumerate(plan)}
    choices = np.array([[index[seed,s] for s in ("flat","cosine","linear")] for seed in twins])
    actual = truth[choices,-1]
    gap = actual[:,2] - actual[:,1]
    for m,p in arrays.items():
        y = p[choices,-1]
        selected = y == np.min(y,axis=1,keepdims=True)
        regret = ((actual - actual.min(axis=1,keepdims=True))*selected).sum(axis=1)/selected.sum(axis=1)
        scores[m]["schedule_diagnostic"] = {
            "matched_starts":len(twins), "three_way_choice_mean_regret_with_uniform_ties":float(regret.mean()),
            "mean_absolute_linear_minus_cosine_truth":float(abs(gap).mean()),
            "mae_linear_minus_cosine_gap":float(abs(y[:,2]-y[:,1]-gap).mean()),
            "tied_linear_cosine_forecasts":int(np.isclose(y[:,2],y[:,1],rtol=0,atol=1e-10).sum())}
    return {"runs":len(plan), "scores":scores, "comparisons":tests,
            "scope":"800-step prospective subset only. Descriptive intervals, ten recipe or five rate clusters. Schedule diagnostics are exploratory."}


def summarize(root, output):
    metrics = evaluate(root)
    result = long_panel(root, metrics)
    output.mkdir(exist_ok=True,parents=True)
    with (output/"long-panel.json").open("x") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
    with (output/"all-methods.csv").open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        columns = ["runs","trajectory_mae","first_point_mae","from_25pct_mae","last_half_mae","endpoint_mae",
                   "signed_bias","endpoint_signed_bias"]
        writer.writerow(["cohort","method",*columns]+[f"{name}_within_{pct}pct" for pct in (1,2,5)
                                                      for name in ("end","all")])
        for method, d in metrics["methods"].items():
            for name, s in {"800-all":result["scores"][method], "all":d["overall"],**d["by_cohort"]}.items():
                writer.writerow([name,method,*(s[k] for k in columns),
                    *(s["relative_perplexity_hits"][k][c] for k in ("0.01","0.02","0.05")
                      for c in ("endpoint_count","all_count"))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.root,args.output)
