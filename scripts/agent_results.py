"""Reproduce the choice audit and compare paired deployment losses and costs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
from math import comb, expm1, isclose
from pathlib import Path
from statistics import mean
import numpy as np

from scripts import agent_bank as bank, agent_search as search, agent_pipeline as pipeline
from scripts.agent_text import expected_manifest
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

BASELINES = ("qwen", "high_recipe", "qwen_direct", "all", "early", "grid", "halving")
DRAW_SEED = 281201
FIELDS = ("test", "validation", "regret", "targets", "eval_targets", "all_train_targets",
          "input_tokens", "output_tokens", "calls", "worker_s", "extra_io_s", "lm_s",
          "numeric_s", "rounds", "completed", "proposed", "search_s", "deploy_s",
          "total_s", "usd", "search_usd", "first_kept", "first_regret", "found_best")


def paired(rows, reference):
    """Resample works, never overlapping arms, seeds or intermediate checkpoints."""
    check([r["dataset"] for r in rows] == [r["dataset"] for r in reference] and
          len({r["dataset"] for r in rows}) == len(rows), "Unmatched pairs")
    diff = np.array([a["test"]-b["test"] for a, b in zip(rows, reference, strict=True)])
    n = len(diff)
    rng = np.random.default_rng(DRAW_SEED)
    samples = diff[rng.integers(n, size=(20000, n))].mean(1)
    worst = int(diff.argmax())
    return dict(delta=float(np.mean(diff)), median=float(np.median(diff)),
                ppl_percent=100*expm1(float(np.mean(diff))),
                wins=int((diff < 0).sum()), ties=int((diff == 0).sum()), losses=int((diff > 0).sum()),
                worst=float(diff[worst]), worst_dataset=rows[worst]["dataset"],
                loo_range=[float(f(np.delete(diff, i).mean() for i in range(n))) for f in (min, max)],
                bootstrap95=np.quantile(samples, [.025, .975]).tolist(),
                delta_usd=mean(a["usd"]-b["usd"] for a, b in zip(rows, reference, strict=True)))


def summarize(entries):
    check(set(entries) == set(search.POLICIES) and all(
        tuple(r["dataset"] for r in v) == bank.CORPORA for v in entries.values()), "Incomplete panel")
    output = {}
    for policy, rows in entries.items():
        values = {f: mean(r[f] for r in rows) for f in FIELDS}
        totals = {f: sum(r[f] for r in rows) for f in FIELDS if f not in
                  ("validation", "test", "regret", "first_regret")}
        output[policy] = dict(average=values, totals=totals,
                              paired={base: paired(rows, entries[base]) for base in BASELINES})
    for name, rec in output.items():
        a = rec["average"]
        rec["dominated_by"] = [other for other, alt in output.items()
            if other != name and alt["average"]["usd"] <= a["usd"] and alt["average"]["test"] <= a["test"]
            and (alt["average"]["test"] < a["test"] or alt["average"]["usd"] < a["usd"])]
    return output


def decision(entries, summaries):
    cand = summaries[search.PRIMARY]["paired"]
    controls = ("qwen", "high_recipe")
    joint = sum(r["test"] < min(entries[b][i]["test"] for b in controls)
                for i, r in enumerate(entries[search.PRIMARY]))
    gates = {b: dict(lower_mean=cand[b]["delta"] < 0, six_wins=cand[b]["wins"] >= 6,
                     worst_within_limit=cand[b]["worst"] <= .01) for b in controls}
    return dict(primary=search.PRIMARY, joint_wins=joint, conditions=gates,
                passed=all(all(g.values()) for g in gates.values()))


def deployment(root, dataset, index, choices):
    row = bank.row(dataset, index, True)
    rid = row["run_id"]
    final, test = [read(root/"deploy"/part/(rid+".json")) for part in ("final", "test")]
    info = expected_manifest(dataset)["files"]["test.txt"]
    check(final["status"] == test["status"] == "completed" and final["stage"] == "full" and
          test["stage"] == "test" and test["binding"] == final["binding"] == choices and
          test["parent_binding"] == choices and test["row"] == final["row"] == row and
          row["seed"] != bank.row(dataset, index)["seed"] and
          final["checkpoint_sha256"] == test["checkpoint_sha256"] == test["parent_sha256"] and
          test["validation"] == final["validation"][-1] and test["test_sha256"] == info["sha256"] and
          test["test_targets"] == (info["bytes"]-1)//64*64 and
          test["test"] == test["test_sum"]/test["test_targets"] and
          final["targets"] == search.FULL and test["targets"] == 0, "Deployment drift")
    return dict(test=test["test"], test_targets=test["test_targets"], deploy_seed=row["seed"],
                deploy_s=final["elapsed_s"]+test["elapsed_s"], deploy_validation=test["validation"],
                deploy_eval_targets=final["eval_targets"]+test["eval_targets"])


def measure(policy, result, cap, records, deployed):
    rounds = search.cut(result, cap)
    chosen = rounds[-1]["best"]
    losses = [x["validation"][-1] for x in records]
    selection = losses[chosen]
    first = rounds[0]
    first_regret = losses[first["best"]]-min(losses[i] for i in first["proposed"])
    spent = {k: sum(r[k] for r in rounds) for k in
             ("targets", "eval_targets", "input_tokens", "output_tokens", "worker_s",
              "extra_io_s", "lm_s", "numeric_s")}
    seconds = sum(spent[k] for k in ("worker_s", "extra_io_s", "lm_s", "numeric_s"))
    total = seconds + deployed["deploy_s"]
    seen = [p for r in rounds for p in r["observed"]]
    completed = [p for p in seen if p["seen"] == 100]
    check(isclose(seconds, rounds[-1]["cumulative_s"]) and seconds <= cap and
          spent["targets"] == sum(p["seen"] for p in seen)*search.FULL//100 and
          spent["targets"] <= 12*search.FULL and
          selection == min(p["validation"] for p in completed), "Cost or choice drift")
    return dict(dataset=result["dataset"], policy=policy, cap=cap, search_seed=records[0]["row"]["seed"],
                index=chosen, lr=bank.RATES[chosen], validation=selection, regret=selection-min(losses),
                found_best=int(selection == min(losses)), first_regret=first_regret,
                first_kept=int(first_regret == 0), proposed=len(seen), started=sum(p["seen"] > 0 for p in seen),
                completed=len(completed), rounds=len(rounds), calls=sum(len(r["calls"]) for r in rounds),
                **spent, **deployed, search_s=seconds, total_s=total,
                search_usd=seconds*search.USD_PER_SECOND, usd=total*search.USD_PER_SECOND,
                all_train_targets=spent["targets"]+search.FULL)


def uniform_random_regret(losses, take=12):
    """Exact expected validation regret for simple random sampling without replacement."""
    ranked = sorted(losses)
    n = len(losses)
    check(0 < take <= n, "Invalid draw")
    return sum((v-ranked[0])*comb(n-i-1, take-1)/comb(n, take) for i, v in enumerate(ranked))


def physical(root, query_ids):
    responses, loaded, search_runs, deployed, workers = [], [], [], [], []
    for i in (0, 1):
        directory = root/"agent"/str(i)
        loaded.extend(read(f) for f in sorted(directory.glob("startup-*.json")))
        responses.extend(read(f) for f in sorted(directory.glob("*.json")) if f.stem in query_ids)
        search_runs.append(read(root/"search"/f"complete{i}.json"))
        deployed.append(read(root/"deploy"/f"complete{i}.json"))
        workers.extend(read(root/"logs"/f"{part}-{i}.json") for part in ("agent", "deploy"))
    check(len(responses) == len(query_ids) and len(loaded) >= 2, "Incomplete agent receipts")
    proposal = [d for d in responses if d["query"]["kind"] == "propose"]
    ranking = [d for d in responses if d["query"]["kind"] == "rank"]
    check(all(w["exit"] == 0 for w in workers), "Failed worker")
    prep = [read(root/f"profile{i}"/f"{kind}.json")["elapsed_s"]
            for i in (0, 1) for kind in ("verify", "profile")]
    # Elapsed provisioned pod time during the experimental window. Separate
    # the (longer) continuously billed interval from logical policy charges.
    first = min(datetime.fromisoformat(read(p)["created"]) for p in (root/"search"/"final").glob("*.attempt.json"))
    last = max(datetime.fromisoformat(w["completed"]) for w in workers)
    elapsed = (last-first).total_seconds()
    def calls(subset):
        return dict(count=len(subset), inputs=sum(d["input_tokens"] for d in subset),
                    outputs=sum(d["output_tokens"] for d in subset),
                    choice_A=sum(d["answer"][0] == "A" for d in subset),
                    median_allowed_mass=float(np.median([d["steps"][0]["allowed_mass"] for d in subset])),
                    seconds=sum(d["elapsed_s"] for d in subset))
    return dict(search_s=sum(x["execution_s"] for x in search_runs),
                search_targets=sum(x["targets"] for x in search_runs),
                search_count=sum(len(x["records"]) for x in search_runs),
                deployment_s=sum(x["execution_s"] for x in deployed),
                deployment_targets=sum(x["targets"] for x in deployed),
                deployment_count=sum(len(x["records"]) for x in deployed),
                through_deployment_seconds=elapsed, through_deployment_usd=elapsed*4.39/3600,
                first_search=first.isoformat(), last_deployment=last.isoformat(),
                proposals=calls(proposal), rankings=calls(ranking), unique=calls(responses),
                qwen_load_s=sum(x["elapsed_s"] for x in loaded),
                qwen_verification_s=sum(x["verify_s"] for x in loaded),
                qwen_warmup_s=sum(x["warmup"]["elapsed_s"] for x in loaded),
                qwen_parameters=loaded[0]["parameters"], profile_seconds=sum(prep),
                weights_download_s=read(root/"weights.json")["elapsed_s"])


def analyze(root):
    plan = search.seal(root, audit=True)
    budget = pipeline.audit_deploy(root)
    check(budget == read(root/"deployment-budget.json"), "Changed budget receipt")
    check(not budget["over_reserve"], "Deployment exceeded its reserve")
    check(not list(root.rglob("*.failed.json")), "Recorded failed job needs cost review")
    panels = {cap: {p: [] for p in search.POLICIES} for cap in search.CAPS}
    first, curves, logs = {}, {}, []
    for i in (0, 1):
        receipt = search.validate(root, i)
        for d in bank.CORPORA[4*i:4*i+4]:
            records = search.load_bank(root, receipt, d)
            losses = [x["validation"][-1] for x in records]
            curves[d] = [dict(lr=r["row"]["lr"], train=r["train"], validation=r["validation"],
                              elapsed_s=r["elapsed_s"], seed=r["row"]["seed"]) for r in records]
            first[d] = dict(best_index=losses.index(min(losses)), random12=uniform_random_regret(losses))
            choices = plan["selected"][d]
            tests = {j: deployment(root, d, j, budget["choices"]) for j in set(choices.values())}
            for policy in search.POLICIES:
                result = read(root/"agent"/str(i)/f"{d}-{policy}.json")
                if policy == "qwen":
                    first[d].update(first_offers=result["rounds"][0]["proposed"])
                for n, rnd in enumerate(result["rounds"]):
                    logs.append(dict(dataset=d, policy=policy, round=n+1,
                        proposed=" ".join(str(bank.RATES[k]) for k in rnd["proposed"]),
                        completed=" ".join(str(bank.RATES[p["index"]]) for p in rnd["observed"] if p["seen"] == 100),
                        best=bank.RATES[rnd["best"]], funded=rnd["cumulative_s"] <= search.CAPS[-1],
                        **{k: rnd[k] for k in ("cumulative_s", "cumulative_targets", "lm_s",
                                              "numeric_s", "worker_s", "extra_io_s", "input_tokens", "output_tokens")}))
                for cap, summaries in panels.items():
                    j = choices[search.policy_key(policy, cap)]
                    rec = measure(policy, result, cap, records, tests[j])
                    check(j == rec["index"], "Choice does not match budget")
                    summaries[policy].append(rec)
    summary = {str(cap): summarize(panel) for cap, panel in panels.items()}
    result = dict(physical=physical(root, plan["queries"]), panels=summary, deployment=budget,
                  decision=decision(panels[600], summary["600"]), context=first,
                  choices_sha256=file_sha(root/"choices.json"), search_lock=plan["inference_lock"],
                  freeze=plan["freeze"], main_cap=600, reserve=search.RESERVE,
                  full_schedule_targets=search.FULL, policies=list(search.POLICIES))
    return result, curves, [r for panel in panels.values() for rows in panel.values() for r in rows], logs


def save_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(root, output):
    result, curves, decisions, logs = analyze(root)
    output.mkdir(exist_ok=True, parents=True)
    save_csv(output/"decisions.csv", decisions)
    save_csv(output/"rounds.csv", logs)
    write_json(output/"summary.json", result)
    write_json(output/"curves.json", curves)
    for name in ("freeze.json", "inference-lock.json", "choices.json", "weights.json"):
        with (output/name).open("xb") as f:
            f.write((root/name).read_bytes())
    print(result["physical"], result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)
