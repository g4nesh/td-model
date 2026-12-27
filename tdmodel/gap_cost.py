"""Equal-work policy replay for the four-way gap pilot.

Whole-wave seconds are recovered from the monitor, not summed process clocks.
Shared LLM queries are charged once to either deployment, never twice to fusion.
"""
from itertools import combinations
from math import expm1, fsum, isclose, isfinite
from statistics import mean

from tdmodel.horizon_metrics import check

PAIR_HOURLY = 4.39
CHANNELS = dict(llm="raw", primary="raw", llm_design="design", llm_advice="advice",
                llm_endpoint="estimate", direct_design="design")


def channel(method):
    if method.startswith("fusion"):
        return "raw"
    if method.startswith("average_"):
        return "estimate"
    return CHANNELS.get(method)


def panel_cost(ids, order, k, prefix, suffix, calls, *, direct=False):
    """Training and query charges for a single group. Direct methods start only their finalists."""
    check(len(ids) == 4 and len(set(ids)) == 4 and sorted(order) == sorted(ids) and k in (1, 2, 4),
          "Invalid selection")
    steps = prefix[ids[0]]["updates"]
    check(type(steps) is int and steps > 0, "Invalid budget")
    for i in ids:
        for r, updates in ((prefix[i], steps), (suffix[i], 4*steps)):
            check(r["updates"] == updates and r["targets"] == updates*512 and
                  isfinite(r["gpu_s"]) and r["gpu_s"] > 0, "Unmatched training work")
    pt = fsum(prefix[i]["gpu_s"] for i in ids)
    st = fsum(suffix[i]["gpu_s"] for i in ids)
    used = order[:k] if direct else ids
    actual = fsum(prefix[i]["gpu_s"] for i in used) + fsum(suffix[i]["gpu_s"] for i in order[:k])
    matched = pt*len(used)/4 + st*k/4
    updates = steps*(len(used)+4*k)
    # Evaluation at 0%, then every 5% on both fixed windows of 8192 targets.
    return dict(updates=updates, training_targets=updates*512, eval_targets=(5*len(used)+16*k)*2*8192,
                matched_gpu_s=matched+calls["gpu_s"], allocated_gpu_s=actual+calls["gpu_s"],
                inference_s=calls["gpu_s"], input_tokens=calls["input_tokens"], output_tokens=calls["output_tokens"],
                gpu_fraction=(matched+calls["gpu_s"])/(pt+st))


def analyze(panels, rows, gate, prefix, suffix, truth, k):
    check(k in (1, 2), "Invalid budget")
    methods = gate["rankings"]
    extra = ["uniform", "direct_uniform", "direct_design", "exhaustive", "direct_fast_cosine"]
    check("llm" in methods and "primary" in methods and not set(extra).intersection(methods), "Policy set")
    result = {}
    for m in [*methods, *extra]:
        records = []
        arm = channel(m)
        for p, ids in panels.items():
            n = 4 if m == "exhaustive" else k
            direct = m.startswith("direct_")
            oracle = min(truth[i] for i in ids)
            denom = mean(truth[i]-oracle for i in ids)
            raw = gate["usage"][p]["raw"]
            usage = gate["usage"][p][arm] if arm else dict(gpu_s=0., input_tokens=0, output_tokens=0)
            if arm:
                check(usage["gpu_s"] > 0 and usage["input_tokens"] > 0 and usage["output_tokens"] > 0,
                      "Incomplete Qwen cost")
            if m in ("uniform", "direct_uniform"):
                orders = [list(s)+sorted(set(ids)-set(s)) for s in combinations(ids, n)]
            elif m == "exhaustive":
                orders = [ids]
            elif m == "direct_fast_cosine":
                # Diagnostic motivated by the concentration of the sealed proposals.
                orders = [sorted(ids, key=lambda i: (rows[i]["schedule"] != "cosine", -rows[i]["lr"], i))]
            else:
                orders = [methods["llm_design" if m == "direct_design" else m][p]]
            draws = []
            for order in orders:
                r = panel_cost(ids, order, n, prefix, suffix, usage, direct=direct)
                loss = min(truth[i] for i in order[:n])
                regret = loss-oracle
                norm = regret/denom if denom else 0.
                tokens = (r["input_tokens"]+r["output_tokens"])/(raw["input_tokens"]+raw["output_tokens"])
                draws.append(dict(**r, loss=loss, regret=regret, excess_ppl=expm1(regret), retained=int(regret == 0),
                                  normalized=norm, score=.6*norm+.3*r["gpu_fraction"]+.1*tokens))
            records.append({key: mean(d[key] for d in draws) for key in draws[0]})
        averages = ("loss", "regret", "excess_ppl", "normalized", "score", "gpu_fraction", "retained")
        totals = {key: sum(r[key] for r in records) for key in records[0] if key not in averages}
        totals.update({key: mean(r[key] for r in records) for key in averages})
        for field in ("matched", "allocated"):
            totals[field+"_usd"] = totals[field+"_gpu_s"]*PAIR_HOURLY/7200
        result[m] = dict(totals, arm=arm)
    for key in ("training_targets", "eval_targets", "updates", "inference_s", "input_tokens", "output_tokens",
                "matched_gpu_s", "matched_usd"):
        check(result["primary"][key] == result["llm"][key], "Unmatched primary cost")
    check(isclose(result["exhaustive"]["matched_gpu_s"], result["exhaustive"]["allocated_gpu_s"]),
          "Exhaustive accounting mismatch")
    return dict(k=k, paired_hourly_usd=PAIR_HOURLY, methods=result,
                definitions=dict(
                    totals="All compute, USD and token fields sum over panels. Other fields are panel means.",
                    retained="Fraction whose shortlist contains a minimum fixed-validation loss.",
                    excess_ppl="Mean exp(regret)-1. Regret is excess nats per byte over each menu minimum.",
                    normalized="Per-panel regret divided by uniform-one expected regret. Zero on a tied menu.",
                    score="Mean 0.6 normalized regret + 0.3 matched GPU fraction of exhaustive + 0.1 token fraction of raw.",
                    matched="Within-panel mean prefix/suffix allocation times count plus synchronized warm query seconds.",
                    allocated="Individual selected wave allocations plus warm query seconds. Includes launch and idle shares.",
                    usd="Scenario GPU seconds times dual-device hourly price divided by 7200. Excludes CPU, setup and audit.",
                    uniform="Exact expectation without replacement. Direct arms skip unused prefixes.",
                    direct_fast_cosine="Exploratory no-model rule after inspecting predictions. Cosine, higher rate first.",
                    targets="Byte targets, separate from LLM tokens. No claim of actual savings during exhaustive audit."))
