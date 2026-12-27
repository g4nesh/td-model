"""Audited policy accounting. Derive exposure-only direct costs separately from equal-prefix arms."""
from itertools import combinations
from math import expm1, fsum, isclose
from pathlib import Path
from statistics import mean
import sys

from scripts import reversal_gate
from tdmodel.gap_cost import PAIR_HOURLY
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


def evaluate(plan, gate, curves, waves, k):
    check(k in (1,2), "One or two finishers required")
    panels, rows = plan["panels"], plan["rows"]
    full = sum(row["steps"] for row in rows.values())
    pre, post = (2*waves[s]["seconds"] for s in ("prefix","finish"))
    output = {}
    direct = {"direct_exposure":"exposure","direct_metadata":"reversal_metadata","direct_uniform":"uniform"}
    for method in [*gate["rankings"],"uniform","exhaustive",*direct]:
        name = direct.get(method,method)
        raw = method == "llm" or method.startswith("fusion")
        n = 4 if method == "exhaustive" else k
        pre_count = n if method in direct else 4
        values, winners = [], []
        for p, ids in panels.items():
            y = {i:curves[i]["validation"][-1] for i in ids}
            base = min(y.values())
            scale = mean(v-base for v in y.values())
            if name == "uniform":
                choices = list(combinations(ids, n))
            elif method == "exhaustive":
                choices = [ids]
            else:
                choices = [gate["rankings"][name][p][:n]]
            regrets = [min(y[i] for i in option)-base for option in choices]
            share = sum(rows[i]["steps"] for i in ids)/full
            seconds = (pre*pre_count+post*n)/4*share
            if raw:
                seconds += gate["usage"][p]["gpu_s"]
            fraction = seconds/((pre+post)*share)
            normalized = mean(regrets)/scale if scale else 0.
            values.append(dict(regret=mean(regrets), normalized=normalized,
                               excess_perplexity=mean(expm1(r) for r in regrets),
                               gpu_fraction=fraction, score=.6*normalized+.3*fraction+.1*raw))
            winners.append(mean(r==0 for r in regrets))
        seconds = (pre*pre_count+post*n)/4
        tokens = {key:sum(r[key] for r in gate["usage"].values()) if raw else 0
                  for key in ("input_tokens","output_tokens")}
        if raw:
            seconds += fsum(r["gpu_s"] for r in gate["usage"].values())
        output[method] = dict(**{key:mean(v[key] for v in values) for key in values[0]},
                              retained=sum(winners), **tokens, gpu_s=seconds, usd=seconds*PAIR_HOURLY/7200,
                              training_targets=full*(pre_count+4*n)*512//20,
                              evaluation_targets=len(panels)*(5*pre_count+16*n)*2*8192)
    return output


def report(root, dest):
    load = lambda k: read(root/(k+".json"))
    gate, plan = load("gate"), load("plan")
    audit = read(dest/"audit.json")
    check(audit["status"] == "passed" and audit["gate"] == file_sha(root/"gate.json"), "Audit first")
    replay = reversal_gate.seal(root, file_sha(root/"plan.json"))
    check(all(gate[k] == v for k,v in replay.items() if k != "created"), "Sealed ranking replay drift")
    scores, curves = read(dest/"scores.json"), read(dest/"trajectories.json")
    waves = {s:load(s+"-wave") for s in ("prefix","finish")}
    results = {}
    for k in (1,2):
        name = "k"+str(k)
        results[name] = metrics = evaluate(plan,gate,curves,waves,k)
        for policy, data in scores[name].items():
            check(isclose(data["regret"], metrics[policy]["regret"],abs_tol=1e-12)
                  and metrics[policy]["training_targets"] == audit["compute"]["replay"][name]["targets"],
                  "Inconsistent replay")
    errors = {m:mean(abs(v[m]-curves[i]["validation"][-1]) for i,v in load("issued")["gaps"].items())
              for m in ("gap_ratio", "gap_ridge_no_speed")}
    history = {study:sum(r["steps"]*512 for r in read(dest.parent/study/"plan.json")["rows"].values())
               for study in ("gap-match-2026-12-27","gap-reuse-2026-12-27")}
    gap_history = read(reversal_gate.gf.HISTORY/"plan.json")["rows"]
    return dict(**results, gap_endpoint_mae=errors, prior_training_targets=history, hourly_pair_usd=PAIR_HOURLY,
                gap_prior_targets=sum(row["steps"]*512 for row in gap_history.values()),
                plan=audit["plan"], gate=audit["gate"], matched_replay=True,
                definitions=[
                    "Mean regret and exp(regret)-1 across menus. Uniform is the exact expectation.",
                    "Matched training time assigns measured wave GPU seconds proportional to steps, then charges "
                    "all prefixes and the selected fraction of continuation time. Direct rules skip unused starts.",
                    "Add measured warm Qwen query seconds once to Qwen and all fusions. Tokens sum across panels.",
                    "Score is mean 0.6 times regret / expected uniform-one regret (zero when tied), plus 0.3 times "
                    "GPU fraction of exhaustive per menu, plus 0.1 times raw Qwen token fraction. Lower is better.",
                    "USD assumes pair price divided by 7200 per GPU second. This excludes setup, history, CPU, "
                    "idle, loading, warmup and dense audit. Projections assume equal utilization under pruning."])


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:])
    value = report(root,dest)
    path = dest/"cost.json"
    if path.exists():
        check(read(path) == value, "Preserve previous cost report")
    else:
        write_json(path,value)
