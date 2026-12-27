"""Reproduce the detailed tables from the verified report directory."""
from pathlib import Path
import sys

from scripts.reversal_explorer import POLICIES
from tdmodel.horizon_metrics import read, check


def render(report):
    load = lambda name:read(report/(name+".json"))
    audit, scores, cost, timing, extra = map(load, ("audit","scores","cost","timing","diagnostics"))
    check(audit["status"]=="passed" and audit["gate"]==cost["gate"],"Verify receipts first")
    text=["# Matched selection, failure modes and costs", "",
          "[Interpretation](README.md) · [Interactive replay](explorer.html) · [Original protocol](../../scripts/reversal.md)",
          "", "The primary blend was fixed before training. All 19 policies were sealed before the remaining 80% of training. "
          "Tables follow the frozen policy order. Uniform averages every possible selection. "
          "Within a column, smaller losses and regret are better. Counts of winning rates go in the opposite direction."]
    def start(title, body, columns):
        text.extend(["", "## "+title, "",body,"", "| "+" | ".join(columns.split("/"))+" |",
                     "|---|"+"---:|"*columns.count("/")])
    def add(*row):
        text.append("| "+" | ".join(str(v) for v in row)+" |")
    def fmt(value):
        return f"{value:.5f}" if value is not None else "—"
    names=dict(POLICIES,uniform="Uniform")
    for k in (1,2):
        key=f"k{k}"
        start("Finish "+("one" if k==1 else "two")+" of four",
              "Mean validation loss and excess over the best of four, in nats per byte. Wins count menus retaining "
              "the minimum among 32. For two finalists, deploy the one with lower final probe loss. Dense regret "
              "rechecks the same deployed rate on the full validation split. Best-step regret uses the minimum logged "
              "loss across all prefixes and retained continuations against the minimum across all four complete curves. "
              "Its use of the same validation data for selection and scoring favors optimistic estimates. "
              "Excess perplexity averages exp(regret) − 1 within each menu before aggregation.",
              "Policy/Final loss/Regret/Wins/Dense regret/Best-step regret/Excess perplexity")
        for m,label in names.items():
            y=scores[key][m]
            add(label,fmt(y["mean_loss"]),fmt(y["regret"]),f"{y['retained']:g}",fmt(y["dense_regret"]),
                fmt(y["checkpoint_regret"]),f"{100*cost[key][m]['excess_perplexity']:.2f}%")
        start("Paired difference with "+str(k)+(" finisher" if k==1 else " finishers"),
              "Primary blend minus control. Negative favors the blend. Wins, ties and losses compare the selected "
              "final NLL in all 32 menus. The 95% ranges resample 16 settings after averaging seeds, 10,000 draws. "
              "The two books recur across settings, so these are descriptive stability checks.",
              "Control/Mean difference/95% range/Wins/Ties/Losses/Dense difference/Best-step difference")
        for m,y in scores["paired"][key].items():
            add(names[m],fmt(y["delta"])," to ".join(map(fmt,y["ci95"])),y["wins"],y["ties"],y["losses"],
                fmt(y["dense_delta"]),fmt(y["checkpoint_delta"]))
    start("Which settings were hard?",
          "One finisher. Each row averages 16 menus in the indicated half of the design. "
          "Absolute excess loss is relative to that menu’s best final validation loss.",
          "Subset/Blend/Gap ratio/75% ratio + Qwen/Qwen/Early/Exposure/Metadata only")
    for field,levels in scores["k1"]["reversal"]["by"].items():
        for lev in levels:
            add(field+" "+lev,*(fmt(scores["k1"][m]["by"][field][lev]["regret"]) for m in
                                ("reversal","gap_ratio","fusion75_gap_ratio","llm","early","exposure","reversal_metadata")))
    start("When did switching help?",
          "Counts among 32 menus. A large loss is more than 0.01 nats per byte above the best rate. A fix moves "
          "a losing early leader within that margin. A new large loss does the reverse. Overfit counts are for the "
          "chosen candidate. This is a supplementary diagnosis of the frozen decisions.",
          "Rule/Switched/Improved/Worsened/Fixed/New large loss/Picked overfit")
    for m,label in POLICIES.items():
        v=extra["switches"][m]
        add(label,*(v[x] for x in ("changed","improved","harmed","fixed_large_loss","introduced_large_loss","picked_overfit")))
    start("Loss by exposure and rate",
          "Each row averages 16 matched runs. A negative training change means the training loss fell from the 20% cutoff. "
          "Events meet both endpoint inequalities. Alerts are primary risks at or above 0.5.",
          "Passes/Peak rate/Validation at 20%/Final validation/Training change/Events/Alerts")
    for v in extra["by_rate"]:
        add(v["passes"],v["lr"],fmt(v["early"]),fmt(v["final"]),fmt(v["train_change"]),v["events"],v["alerts"])
    for key,label,description in [
            ("events","Run-level overfitting", "Final training loss below its 20% value and final validation loss above "
             "its 20% value by more than 0.01. Classification uses risk ≥ 0.5. Brier is the mean squared probability "
             "error. MAE is absolute error in the final validation forecast."),
            ("leaders","Loss of the early lead","The early leader finishes more than 0.01 nats per byte above the "
             "winner. Classify by the same threshold on the predicted disadvantage. The disadvantage is a loss "
             "difference, so it has no probability score.")]:
        data=scores[key]
        start(label,f"{data['positives']} of {data['n']} positive ({100*data['prevalence']:.1f}%). "+description+
              " AP is average precision, with tied scores grouped. TP and FP count true and false alerts, FN counts misses.",
              "Model/TP/FP/FN/Accuracy/AP"+("/Brier/MAE" if key=="events" else ""))
        for m,y in data["methods"].items():
            add(names[m],y["tp"],y["fp"],y["fn"],fmt(y["accuracy"]),fmt(y["ap"]),
                *([fmt(y["brier"]),fmt(y["endpoint_mae"])] if key=="events" else []))
    start("Supplementary timing test",
          timing["definition"]+" "+timing["interpretation"]+
          " Times are percentage points of the total training budget. Lower Brier scores are better.",
          "Model/Mean Brier/Terminal Brier/Mean risk/Timed cases/Conditional MAE/Within 5 points")
    for m,y in timing["methods"].items():
        add(m,fmt(y["mean_brier"]),fmt(y["terminal_brier"]),fmt(y["mean_probability"]),y["timed"],
            fmt(y["conditional_mae_pp"]),fmt(y["conditional_within_5pp"]))
    start("Projected operating cost",
          "Per 32 menus. Direct rules skip the unselected starts. These are lower-budget alternatives to the equal-prefix "
          "comparison. The illustrative score inherits the earlier study’s weights. "+" ".join(cost["definitions"]),
          "Policy/Finish/Training targets/LLM tokens/GPU seconds/USD/Score")
    for k in (1,2):
        methods=cost[f"k{k}"]
        for m,label in dict(names,direct_exposure="Direct exposure",direct_metadata="Direct metadata",
                            direct_uniform="Direct uniform",exhaustive="Exhaustive").items():
            if k==2 and m=="exhaustive":
                continue
            v=methods[m]
            add(label,4 if m=="exhaustive" else k,f"{v['training_targets']:,}",
                f"{v['input_tokens']+v['output_tokens']:,}",f"{v['gpu_s']:.1f}",f"{v['usd']:.3f}",fmt(v["score"]))
    return "\n".join(text)+"\n"


if __name__=="__main__":
    folder=Path(sys.argv[1])
    path=folder/"tables.md"
    result=render(folder)
    if path.exists():
        check(path.read_text()==result,"Preserve prior table")
    else:
        path.write_text(result)
