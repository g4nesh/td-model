"""Audit sealed deployment receipts and write the within-book reuse report.

Run python -m scripts.exposure_report ROOT ROOT/report after both fresh-seed
workers finish. All inputs stay read-only, including the sealed decisions.
"""
from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path

from scripts import agent_pipeline, agent_results, exposure_bank as bank
from scripts import exposure_search, exposure_stats as stats
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


LEVELS = (*map(str, stats.LEVELS), "pooled")
REFERENCES = (*stats.CONTROLS, stats.PRIMARY)
GUARD = "split_low_reuse"


def _decisions(root, search, plan, budget):
    for gpu in (0, 1):
        receipt = search.validate(root, gpu)
        for dataset in bank.shard(gpu):
            records = search.load_bank(root, receipt, dataset)
            choices = plan["selected"][dataset]
            check(set(choices) == set(search.POLICIES), "Missing or extra policy")
            # Several policies may select the same rate. Charge each the same
            # recorded deployment but count this fit only once in physical work.
            tests = {i: agent_results.deployment(root, dataset, i, budget["choices"])
                     for i in sorted(set(choices.values()))}
            for policy in search.POLICIES:
                path = root / "agent" / str(gpu) / f"{dataset}-{policy}.json"
                check(file_sha(path) == plan["traces"][path.name], "Trace changed after audit")
                chosen = choices[policy]
                row = agent_results.measure(policy, read(path), stats.CAP, records, tests[chosen])
                check(row["index"] == chosen and row["dataset"] == dataset and
                      row["search_seed"] == bank.row(dataset, chosen)["seed"],
                      "Decision differs from sealed choice")
                yield dict(row, **bank.metadata(dataset))


def analyze(root):
    check(not any(root.rglob("*.failed.json")), "Failed attempt requires review")
    with exposure_search.binding() as search:
        plan = search.seal(root, audit=True)
        budget = agent_pipeline.audit_deploy(root)
        check(not budget["over_reserve"] and budget["max_s"] <= stats.RESERVE,
              "Deployment exceeded reserve")
        check(search.PRIMARY == stats.PRIMARY and search.CAPS == (stats.CAP,) and
              search.RESERVE == stats.RESERVE and search.FULL == stats.FULL and
              search.USD_PER_SECOND == stats.PRICE and GUARD in search.POLICIES,
              "Analysis and search settings differ")
        rows = list(_decisions(root, search, plan, budget))
        check(len(rows) == 36 * 32, "Incomplete decision coverage")
        result = stats.summarize(rows, expected_policies=search.POLICIES)
        physical = agent_results.physical(root, plan["queries"])
        expected = sum(len(set(c.values())) for c in plan["selected"].values())
        check(physical["search_count"] == 36 * len(bank.RATES) and
              physical["search_targets"] == physical["search_count"] * stats.FULL and
              physical["deployment_count"] == expected == budget["deployments"] and
              physical["deployment_targets"] == expected * stats.FULL and
              physical["unique"]["count"] == len(plan["queries"]) and
              physical["through_deployment_seconds"] > 0 and
              isclose(physical["through_deployment_usd"],
                      physical["through_deployment_seconds"] * 2 * stats.PRICE),
              "Physical ledger mismatch")
        result.update(physical=physical, deployment=budget, decisions=len(rows),
                      choices_sha256=budget["choices"], freeze=plan["freeze"],
                      search_lock=plan["inference_lock"], model=search.qwen.MODEL,
                      revision=search.qwen.REV, sources=plan["sources"],
                      analysis_sha256={Path(p).name: file_sha(p) for p in (__file__, stats.__file__)},
                      runtime=[read(root / f"profile{i}" / "profile.json")["runtime"] for i in (0, 1)])
    return result, rows


def metrics(result):
    """One row per policy and reuse panel, including all six paired contrasts."""
    for level in LEVELS:
        panel = result["panels"][level]
        for policy, entry in panel.items():
            avg = entry["average"]
            row = dict(panel=level, policy=policy, contexts=entry["contexts"],
                       full_budget_count=entry["full_budget_count"],
                       cap_s=stats.CAP, reserve_s=stats.RESERVE,
                       max_search_targets=12 * stats.FULL,
                       mean_unused_search_targets=12 * stats.FULL - avg["targets"],
                       mean_unused_search_s=stats.CAP - avg["search_s"],
                       mean_unused_reserve_s=stats.RESERVE - avg["deploy_s"],
                       **{f"mean_{k}": v for k, v in avg.items()},
                       **{f"total_{k}": v for k, v in entry["totals"].items()})
            for ref in REFERENCES:
                paired = entry["paired"][ref]
                for key in ("delta", "wins", "ties", "losses", "worst", "worst_book"):
                    row[f"{key}_vs_{ref}"] = paired[key]
                row[f"bootstrap_low_vs_{ref}"], row[f"bootstrap_high_vs_{ref}"] = paired["bootstrap95"]
                row[f"loo_min_vs_{ref}"], row[f"loo_max_vs_{ref}"] = paired["loo_range"]
                for key in ("usd", "total_s", "all_train_targets", "input_tokens", "output_tokens", "calls"):
                    row[f"delta_{key}_vs_{ref}"] = avg[key] - panel[ref]["average"][key]
            yield row


def _readme(result):
    p, panels = result["physical"], result["panels"]
    q = p["unique"]
    lines = [
        "# Data reuse and learning-rate search",
        "",
        f"{result['model']} proposed rates for the agent policies. The fixed grid used no model calls. "
        "Each book supplied three nested training prefixes and two matched search and deployment seed pairs. "
        "Each policy chose a rate using validation loss. Test loss comes from a fresh fit at that rate.",
        "",
        "## Paired test loss",
        "",
        "The frozen split forecast uses the first 20% of training. The safeguard keeps its top pick "
        "and protects the smallest proposed rate at 32 or more planned targets per training byte. "
        "Only the 60,000-byte condition triggers that rule here.",
        "",
        "Differences are first policy minus reference in nats per byte. Negative favors the first. "
        "We average seeds within books and give each book equal weight. The pooled panel weights "
        "all three sizes equally. W/T/L counts books. The 95% paired bootstrap ranges are descriptive "
        "and unstable with six books. The safeguard comparison at 60k was designated in advance. "
        "The other variants are exploratory. Prefixes also differ in content, so this experiment "
        "cannot isolate the causal effect of reuse.",
        "",
        "| Training bytes | Policy | Reference | Difference | 95% range | W/T/L |",
        "|---|---|---|---:|---:|---:|",
    ]
    for level in LEVELS:
        for policy, ref in ((stats.PRIMARY, "all"), (stats.PRIMARY, "qwen"),
                            (stats.PRIMARY, "grid"), (GUARD, stats.PRIMARY)):
            pair = panels[level][policy]["paired"][ref]
            lo, hi = pair["bootstrap95"]
            lines.append(f"| {level} | {policy} | {ref} | {pair['delta']:+.6f} | "
                         f"[{lo:+.6f}, {hi:+.6f}] | {pair['wins']}/{pair['ties']}/{pair['losses']} |")
    for ref in ("all", "qwen", "grid"):
        pair = result["interaction"][ref]
        lo, hi = pair["bootstrap95"]
        lines.append(f"| 60k minus 540k | {stats.PRIMARY} | {ref} | {pair['delta']:+.6f} | "
                     f"[{lo:+.6f}, {hi:+.6f}] | {pair['wins']}/{pair['ties']}/{pair['losses']} |")
    lines += [
        "",
        "## Per-policy replay",
        "",
        "Each search could use up to 600 single-A100 seconds and 39,321,600 training targets, "
        "plus 75 seconds for a 3,276,800-target fit and test. Only completed rounds within "
        "both limits count. The price is $4.39 per 7,200 GPU-seconds. Each policy pays for its own "
        "training, evaluation, checkpoint overhead, selection and model calls even when shared. "
        "Replay excludes setup and prior predictor development. Costs across policies are not additive.",
        "",
        "The first four numeric columns are mean test losses. Remaining columns give pooled means "
        "per context including deployment, with Qwen input and output tokens separate. "
        "Full counts searches that used the entire training target allowance out of 36. "
        "The `all` policy finishes every Qwen proposal. The `qwen` policy asks Qwen to rank prefixes.",
        "",
        "| Policy | 60k | 180k | 540k | Pooled | Seconds | USD | Calls | In | Out | Full |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, entry in panels["pooled"].items():
        a = entry["average"]
        losses = " | ".join(f"{panels[k][policy]['average']['test']:.6f}" for k in LEVELS)
        lines.append(f"| {policy} | {losses} | {a['total_s']:.2f} | {a['usd']:.5f} | "
                     f"{a['calls']:.2f} | {a['input_tokens']:.2f} | {a['output_tokens']:.2f} | "
                     f"{entry['full_budget_count']} |")
    lines += [
        "",
        "## Physical execution",
        "",
        f"The audit completed {p['search_count']} search runs ({p['search_targets']:,} targets) "
        f"and {p['deployment_count']} distinct fresh fits ({p['deployment_targets']:,} targets). "
        f"Qwen processed {q['count']:,} distinct calls with {q['inputs']:,} input and "
        f"{q['outputs']:,} output tokens. The interval from first search to last deployment "
        f"was {p['through_deployment_seconds']/3600:.3f} hours, an estimated "
        f"${p['through_deployment_usd']:.2f} for both GPUs at $4.39/hour. "
        "Setup before the first search and time after deployment fall outside this estimate.",
        "",
        f"Across both devices the logged startup stages took {p['qwen_verification_s']:.1f} seconds "
        f"for weight checks, {p['qwen_load_s']:.1f} for model loading and {p['qwen_warmup_s']:.1f} "
        "for warmup. These can overlap across devices and add no separate charge to the interval above.",
        "",
        "[Metrics](metrics.csv) gives per-level budgets, costs, tokens and differences against six references. "
        "[Decisions](decisions.csv) records individual choices. [Summary](summary.json) includes "
        "book-level results, heavy-minus-light interactions, sensitivity checks and provenance.",
        "",
    ]
    return "\n".join(lines)


def report(root, output):
    check(not output.is_symlink() and (not output.exists() or
          (output.is_dir() and not any(output.iterdir()))), "Expected a new or empty report directory")
    result, rows = analyze(root)
    summary = json.dumps(result, separators=(",", ":"), sort_keys=True, allow_nan=False)
    table, overview = list(metrics(result)), _readme(result)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "deployment-budget.json", result["deployment"])
    agent_results.save_csv(output / "decisions.csv", rows)
    agent_results.save_csv(output / "metrics.csv", table)
    for name, content in (("summary.json", summary + "\n"), ("README.md", overview)):
        with (output / name).open("x", encoding="utf-8") as stream:
            stream.write(content)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    result = report(args.root, args.output)
    print(json.dumps(dict(decisions=result["decisions"], physical=result["physical"]),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
