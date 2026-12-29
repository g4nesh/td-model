"""Audit one completed retrieval bank with summarize(root) inside its binding.

Merge three disjoint, audited banks without loading the model or training data:
    python -m scripts.retrieval_report OUTPUT ROOT1 ROOT2 ROOT3

Test loss is measured on a fresh deployment. First-action and trajectory regret
are retrospective search-validation diagnostics. Only fully funded rounds enter
the replay. An over-reserve deployment stays visible and invalidates a claim
of equal-budget feasibility for any pair containing it.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from itertools import product
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts import agent_bank as bank, agent_pipeline, agent_qwen as qwen
from scripts import agent_results as results, agent_search as search
from scripts import exposure_bank as eb, exposure_stats as stats, retrieval_policies as rules, retrieval_text
from tdmodel.horizon_metrics import check, number, read
from tdmodel.trajectory_collect import file_sha, write_json


CAP, RESERVE = 600, 110
FULL, PRICE = 6400 * 512, 4.39 / 7200
CONTROLS = ("qwen", "grid", "grid_full", "rp_local", "reversal_split")
FIELDS = (*stats.FIELDS, "round_regret", "round_kept", "over_reserve",
          "overrun_s", "unfunded_rounds", "unused_search_s", "unused_targets")


def _decision(trace, records, deployment):
    """Count first-slate retention, then follow the funded incumbent trajectory."""
    row = results.measure(trace["policy"], trace, CAP, records, deployment)
    rounds = search.cut(trace, CAP)
    losses = [r["validation"][-1] for r in records]
    trajectory = []
    for rnd in rounds:
        finished = [p["index"] for p in rnd["observed"] if p["seen"] == 100]
        regret = min(losses[i] for i in finished) - min(losses[i] for i in rnd["proposed"])
        trajectory.append(dict(offers=rnd["proposed"], finished=finished, incumbent=rnd["best"],
                               regret=losses[rnd["best"]]-min(losses), promotion_regret=regret,
                               seconds=rnd["cumulative_s"], targets=rnd["cumulative_targets"]))
    return dict(row, trajectory=trajectory, round_regret=fmean(t["promotion_regret"] for t in trajectory),
                round_kept=fmean(t["promotion_regret"] == 0 for t in trajectory),
                over_reserve=int(row["deploy_s"] > RESERVE), overrun_s=max(0., row["deploy_s"]-RESERVE),
                unfunded_rounds=len(trace["rounds"])-len(rounds),
                unused_search_s=CAP-row["search_s"], unused_targets=12*FULL-row["targets"])


def _budget(row):
    check(all(number(row[k]) and row[k] >= 0 for k in FIELDS) and
          all(type(row[k]) is int for k in stats.COUNTS), "Invalid metric")
    n, p, traj = row["rounds"], row["policy"], row["trajectory"]
    grid = p in ("grid", "grid_full")
    width = 1 if p == "grid_full" else 4
    calls = n * int(rules.uses_proposal(p))
    ranks = n * 4 if p in ("qwen", "slate_qwen") else 0
    check(row["calls"] == calls + ranks and row["output_tokens"] == 7*calls + ranks and
          all((row[k] > 0) == (calls+ranks > 0) for k in ("input_tokens", "lm_s")),
          "Inconsistent Qwen charges")
    check(n > 0 and row["cap"] == CAP and 0 < row["search_s"] <= CAP and row["deploy_s"] > 0 and
          isclose(sum(row[k] for k in stats.SECONDS), row["search_s"]) and
          isclose(row["total_s"], row["search_s"] + row["deploy_s"]) and
          isclose(row["search_usd"], PRICE * row["search_s"]) and
          isclose(row["usd"], PRICE * row["total_s"]) and
          row["over_reserve"] == int(row["deploy_s"] > RESERVE) and
          row["overrun_s"] == max(0., row["deploy_s"] - RESERVE) and
          row["unused_search_s"] == CAP-row["search_s"], "Time or price mismatch")
    completed = width if grid else 2
    targets = width*FULL if grid else 12*FULL//5
    check(row["proposed"] == row["started"] == width*n and row["completed"] == completed*n and
          row["targets"] == targets*n <= 12*FULL and row["all_train_targets"] == targets*n+FULL and
          row["unused_targets"] == 12*FULL-row["targets"] and
          row["unfunded_rounds"] == int(row["targets"] < 12*FULL) and
          row["eval_targets"] == n*(completed*7+(width-completed)*5)*16384 and
          row["deploy_eval_targets"] == 7*16384+8192+row["test_targets"] and
          row["test_targets"] > 0, "Target mismatch")
    check(len(traj) == n and len({i for t in traj for i in t["offers"]}) == width*n and
          traj[0]["promotion_regret"] == row["first_regret"] and
          row["first_kept"] == int(row["first_regret"] == 0) and
          row["found_best"] == int(row["regret"] == 0) and
          row["round_kept"] == fmean(t["promotion_regret"] == 0 for t in traj) and
          row["round_regret"] == fmean(t["promotion_regret"] for t in traj) and
          traj[-1]["incumbent"] == row["index"] and traj[-1]["regret"] == row["regret"] and
          isclose(traj[-1]["seconds"], row["search_s"]), "Trajectory mismatch")
    finished = set()
    for i, t in enumerate(traj):
        finished.update(t["finished"])
        check(len(t["offers"]) == width and len(set(t["finished"])) == completed and
              set(t["finished"]) <= set(t["offers"]) <= set(range(len(bank.RATES))) and
              t["targets"] == (i+1)*targets and t["incumbent"] in finished and
              t["seconds"] > (traj[i-1]["seconds"] if i else 0) and
              t["promotion_regret"] >= 0 and 0 <= t["regret"] <= (traj[i-1]["regret"] if i else float("inf")),
              "Invalid incumbent or funded trajectory")


def _index(rows, count):
    cells, outcomes, contexts, tests = {}, {}, {}, {}
    for r in rows:
        _budget(r)
        book, p = r["book"], r["policy"]
        key = book, r["train_bytes"], r["seed_index"]
        group = cells.setdefault(key, {})
        check(p not in group, "Duplicate decision")
        group[p] = r
        identity = r["dataset"], r["search_seed"], r["deploy_seed"]
        check(contexts.setdefault(key, identity) == identity and r["search_seed"] != r["deploy_seed"]
              and r["lr"] == bank.RATES[r["index"]], "Context, seed or rate mismatch")
        test = r["test_sha256"], r["test_targets"]
        check(tests.setdefault(book, test) == test, "Test split changed within book")
        outcome = tuple(r[k] for k in ("validation", "test", "deploy_validation", "deploy_s"))
        check(outcomes.setdefault((key, r["index"]), outcome) == outcome, "Shared deployment drift")
    books = sorted(tests)
    levels = sorted({k[1] for k in cells})
    check(len(books) == len({t[0] for t in tests.values()}) == count and
          tuple(levels) == retrieval_text.TRAIN_BYTES and set(books) <= set(retrieval_text.CORPORA) and
          set(cells) == set(product(books, levels, (0, 1))) and
          len({v[0] for v in contexts.values()}) == len(cells), "Missing or repeated source, size or seed")
    used = set()
    for book in books:
        spec = retrieval_text.expected_manifest(book)["files"]["test.txt"]
        check(tests[book] == (spec["sha256"], (spec["bytes"]-1)//64*64), "Unexpected held-out split")
        pairs = [contexts[book, levels[0], s][1:] for s in (0, 1)]
        current = {seed for pair in pairs for seed in pair}
        check(len(current) == 4 and used.isdisjoint(current) and
              pairs == [contexts[book, levels[1], s][1:] for s in (0, 1)], "Unmatched replicate seeds")
        used.update(current)
    for group in cells.values():
        check(set(group) == set(rules.POLICIES), "Incomplete policy panel")
        first = group["qwen"]["trajectory"][0]["offers"]
        for p, r in group.items():
            traj = r["trajectory"]
            if rules.uses_proposal(p):
                check(traj[0]["offers"] == first, "Initial proposals differ")
            else:
                tape = rules.TAPE if p in rules.SLATES else search.NO_AGENT
                check(tuple(i for t in traj for i in t["offers"]) == tape[:r["proposed"]],
                      "Fixed proposals differ")
    return cells, books, levels


def _panel(cells, books, levels, draws):
    panel = {}
    for policy in rules.POLICIES:
        rows = [cells[b, l, s][policy] for b, l, s in product(books, levels, (0, 1))]
        by_book = {b: {k: fmean(r[k] for r in rows if r["book"] == b) for k in FIELDS} for b in books}
        panel[policy] = dict(by_book=by_book, contexts=len(rows), paired={},
                             average={k: fmean(v[k] for v in by_book.values()) for k in FIELDS},
                             totals={k: sum(r[k] for r in rows) for k in (*stats.COUNTS, *stats.COSTS)},
                             full_budget_count=sum(r["targets"] == 12*FULL for r in rows),
                             over_reserve_count=sum(r["over_reserve"] for r in rows))
    for policy, entry in panel.items():
        refs = (*CONTROLS, rules.PRIMARY)
        if policy in rules.SLATES:
            refs += ("slate_qwen", "slate_rp_local", "slate_reversal_split", "slate_early")
        for ref in refs:
            control = panel[ref]
            diff = {b: entry["by_book"][b]["test"]-control["by_book"][b]["test"] for b in books}
            deltas = {"delta_"+k: entry["average"][k]-control["average"][k] for k in
                      ("usd", "total_s", "input_tokens", "output_tokens", "calls", "targets",
                       "first_regret", "regret", "first_kept", "round_regret", "round_kept")}
            entry["paired"][ref] = dict(**stats._paired(diff, draws), **deltas,
                within_budget=not (entry["over_reserve_count"] or control["over_reserve_count"]),
                equal_target_pairs=sum(c[policy]["targets"] == c[ref]["targets"]
                                       for (_, l, _), c in cells.items() if l in levels))
    return panel


def _aggregate(rows, count):
    cells, books, levels = _index(rows, count)
    draws = np.random.default_rng(stats.DRAW_SEED).integers(count, size=(stats.DRAWS, count))
    panels = {str(l): _panel(cells, books, [l], draws) for l in levels}
    panels["pooled"] = _panel(cells, books, levels, draws)
    design = dict(books=books, train_bytes=levels, contexts=len(cells), primary=rules.PRIMARY,
                  policies=list(rules.POLICIES), history=rules.HISTORY_DIGEST, rates=list(bank.RATES),
                  model=qwen.MODEL, revision=qwen.REV, cap=CAP, reserve=RESERVE, replay_usd_per_s=PRICE,
                  max_search_targets=12*FULL, deploy_targets=FULL, independent_sources=count,
                  bootstrap_seed=stats.DRAW_SEED, bootstrap_draws=stats.DRAWS,
                  endpoint="Fresh-seed test nats/byte, policy minus control. Negative favors policy.",
                  pairing="Average seed and size within book, then bootstrap books. Descriptive intervals only.",
                  budget="Same caps. Actual use varies. Over-reserve pairs are descriptive only.",
                  diagnostics="First and mean promotion regret use full search validation in each offered set. "
                              "Grid retains every offer. Trajectory regret uses the best of all 24 rates.")
    return dict(design=design, panels=panels, decisions=len(rows), over_reserve_count=sum(
        r["over_reserve"] for r in rows), primary={ref: panels["pooled"][rules.PRIMARY]["paired"][ref]
                                                  for ref in CONTROLS})


def _verify_fit(root, phase, gpu, receipt, expected, subset):
    """Recheck the timing components and bytes underlying each replay charge."""
    rid = expected["run_id"]
    log = receipt["records"][rid]
    base = root / phase
    data, manifest = subset
    path = base / "final" / (rid+".json")
    final = read(path)
    cfg, _ = bank.train._prepare(expected, data, "cuda")
    for part in (("final", "test") if phase == "deploy" else ("final",)):
        current = base / part / (rid+".json")
        rec = read(current)
        attempt = read(base / part / (rid+".attempt.json"))
        check(file_sha(current) == log[part] and attempt["status"] == "started" and
              all(rec[k] == v for k, v in attempt.items() if k != "status") and
              rec["status"] == "completed" and rec["config"] == cfg and rec["row"] == expected and
              rec["stage"] == ("test" if part == "test" else "full") and
              rec["gpu"] == str(gpu) and rec["binding"] == receipt["binding"] and
              rec["sources"] == final["sources"] and
              all(receipt["sources"][k] == v for k, v in rec["sources"].items()) and
              rec["elapsed_s"] == log["test_s" if part == "test" else "elapsed_s"] and
              number(rec["elapsed_s"]) and rec["elapsed_s"] > 0, f"Changed {part} receipt for {rid}")
        if part == "test":
            check(rec["test_targets"] == log["test_targets"] and
                  rec["eval_targets"] == rec["test_targets"]+8192 and rec["test"] >= 0 and
                  rec["test_bytes"] == results.expected_manifest(expected["dataset"])["files"]["test.txt"]["bytes"],
                  "Invalid test counts")
    checkpoint = path.with_suffix(".pt")
    seg = final["segments"]
    grid = [expected["steps"]*p//100 for p in search.GRID]
    check(final["targets"] == log["targets"] == FULL and final["updates"] == expected["steps"] and
          final["grid"] == grid and final["eval_targets"] == 7*16384 and
          len(final["train"]) == len(final["validation"]) == 7 and
          all(number(x) and x >= 0 for x in final["train"]+final["validation"]) and "test" not in final and
          [s["start"] for s in seg] == [0, *grid[:-1]] and [s["stop"] for s in seg] == grid and
          all(number(s["elapsed_s"]) and s["elapsed_s"] > 0 for s in seg) and
          sum(s["elapsed_s"] for s in seg) <= final["train_eval_s"] == log["train_eval_s"] and
          final["setup_s"] > 0 and final["checkpoint_s"] > 0 and
          sum(final[k] for k in ("setup_s", "train_eval_s", "checkpoint_s")) <= final["elapsed_s"] and
          log["manifest"] == manifest["manifest_sha256"] and checkpoint.stat().st_size == final["checkpoint_bytes"]
          and file_sha(checkpoint) == final["checkpoint_sha256"] == log["checkpoint"],
          f"Invalid training grid, cost or checkpoint for {rid}")
    return datetime.fromisoformat(final["created"])


def _calls(root, plan):
    calls, startups = {}, []
    for gpu in (0, 1):
        directory = root / "agent" / str(gpu)
        starts = [read(p) for p in directory.glob("startup-*.json")]
        check(starts and all(s["gpu"] == gpu and s["model"] == qwen.MODEL and s["revision"] == qwen.REV
              and s["weights"] == file_sha(root/"weights.json") for s in starts), "Qwen startup mismatch")
        startups.extend(starts)
        for path in directory.glob("*.json"):
            if path.name.startswith("startup-") or path.name in plan["traces"]:
                continue
            rec = read(path)
            key = qwen.digest(rec["query"])
            check(key == path.stem and key not in calls and plan["queries"].get(key) == file_sha(path) and
                  rec["gpu"] == gpu and rec["input_tokens"] > 0 and rec["elapsed_s"] > 0 and
                  rec["output_tokens"] == 2*rec["query"]["count"]-1, "Qwen call drift")
            calls[key] = rec
    check(set(calls) == set(plan["queries"]), "Missing calls")
    def metrics(kind):
        entries = [v for v in calls.values() if kind is None or v["query"]["kind"] == kind]
        return dict(count=len(entries), inputs=sum(v["input_tokens"] for v in entries),
                    outputs=sum(v["output_tokens"] for v in entries), seconds=sum(v["elapsed_s"] for v in entries))
    return dict(unique=metrics(None), proposals=metrics("propose"), rankings=metrics("rank"),
                qwen_load_s=sum(s["elapsed_s"] for s in startups),
                qwen_verification_s=sum(s["verify_s"] for s in startups),
                qwen_warmup_s=sum(s["warmup"]["elapsed_s"] for s in startups))


def _audit(root, plan, budget):
    rows, starts, ends = [], [], []
    physical = _calls(root, plan)
    profiles = {str(i): file_sha(root/f"profile{i}"/"profile.json") for i in (0, 1)}
    for gpu in (0, 1):
        receipt = search.validate(root, gpu)
        deploy = read(root/"deploy"/f"complete{gpu}.json")
        ends.append(datetime.fromisoformat(deploy["completed"]))
        for phase, rec in (("search", receipt), ("deploy", deploy)):
            entries = list(rec["records"].values())
            check(rec["phase"] == phase and rec["freeze"] == plan["freeze"] and rec["gpu"] == gpu and
                  rec["profiles"] == profiles and rec["sources"] == receipt["sources"] and
                  rec["targets"] == len(entries)*FULL and
                  isclose(rec["execution_s"], sum(x["elapsed_s"]+x.get("test_s", 0.) for x in entries)),
                  "Physical bank ledger mismatch")
            label = "deployment" if phase == "deploy" else "search"
            for suffix, value in (("s", rec["execution_s"]), ("count", len(entries)), ("targets", rec["targets"])):
                k = f"{label}_{suffix}"
                physical[k] = physical.get(k, 0)+value
        for d in eb.shard(gpu):
            meta = eb.metadata(d)
            subset = bank.text.load_subset(bank.row(d, 0))
            records = search.load_bank(root, receipt, d)
            for rec in records:
                starts.append(_verify_fit(root, "search", gpu, receipt, rec["row"], subset))
            choices = plan["selected"][d]
            check(set(choices) == set(rules.POLICIES), "Wrong policy set")
            tests = {}
            for index in sorted(set(choices.values())):
                expected = bank.row(d, index, True)
                _verify_fit(root, "deploy", gpu, deploy, expected, subset)
                tests[index] = results.deployment(root, d, index, budget["choices"])
            test_sha = results.expected_manifest(d)["files"]["test.txt"]["sha256"]
            for p, index in choices.items():
                path = root/"agent"/str(gpu)/f"{d}-{p}.json"
                check(file_sha(path) == plan["traces"][path.name], "Trace changed after sealing")
                row = _decision(read(path), records, tests[index])
                check(row["dataset"] == d and row["policy"] == p and row["index"] == index and
                      row["search_seed"] == bank.row(d, index)["seed"] and
                      bool(row["over_reserve"]) == (bank.row(d, index, True)["run_id"] in budget["over_reserve"]),
                      "Selection or budget differs from sealed choice")
                rows.append(dict(row, **meta, test_sha256=test_sha))
    start, end = min(starts), max(ends)
    seconds = (end-start).total_seconds()
    check(seconds > 0 and physical["search_count"] == 8*len(bank.RATES) and
          physical["deployment_count"] == budget["deployments"], "Physical coverage mismatch")
    physical.update(first_search=start.isoformat(), last_deployment=end.isoformat(),
                    through_deployment_seconds=seconds, through_deployment_usd=seconds*2*PRICE)
    return rows, physical


def _publish(output, summary, rows):
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("decisions.json", rows), ("summary.json", summary)):
        path = output/name
        if path.exists():
            check(read(path) == value, f"Refusing to overwrite different {name}")
        else:
            write_json(path, value)
        if name == "decisions.json":
            summary["decisions_sha256"] = file_sha(path)
    return summary


def summarize(root):
    root = Path(root)
    frozen = read(root/"freeze.json")
    check(search.PRIMARY == rules.PRIMARY and tuple(search.POLICIES) == rules.POLICIES and
          search.CAPS == (CAP,) and search.RESERVE == RESERVE and search.FULL == FULL and
          search.USD_PER_SECOND == PRICE and qwen.digest(read(root/"history.json")) == rules.HISTORY_DIGEST,
          "Retrieval binding or history mismatch")
    check(not any(root.rglob("*.failed.json")), "Recorded failure requires review")
    plan = search.seal(root, audit=True)
    budget = agent_pipeline.audit_deploy(root)
    check(plan == read(root/"choices.json") and plan["caps"] == [CAP] and plan["reserve"] == RESERVE and
          plan["freeze"] == file_sha(root/"freeze.json") and plan["inference_lock"] == search.verify_lock(root),
          "Invalid sealed decision plan")
    rows, physical = _audit(root, plan, budget)
    summary = _aggregate(rows, 2)
    width = bank.WIDTH
    check(all(r["width"] == width and r["steps"] == 6400 for r in frozen["rows"]),
          "Width or horizon drift")
    summary["design"].update(study=frozen["study"], width=width, parameters=bank.train.parameters(width),
                             steps=6400, backend=frozen["mode"])
    inputs = ["choices.json", "freeze.json", "history.json", "inference-lock.json", "weights.json",
              *(f"{phase}/complete{i}.json" for phase in ("search", "deploy") for i in (0, 1))]
    summary.update(physical=physical, deployment=budget, choices_sha256=budget["choices"],
                   inputs={name: file_sha(root/name) for name in inputs}, sources=plan["sources"],
                   analysis_sha256=file_sha(__file__))
    return _publish(root, summary, rows)


def merge(roots, output):
    """Pool the original paired decisions across three audited, disjoint roots."""
    roots = [Path(p) for p in roots]
    check(len(roots) == len({p.resolve() for p in roots}) == 3, "Three distinct roots required")
    rows, reports, intervals = [], [], []
    for root in roots:
        report = read(root/"summary.json")
        check(report["design"]["width"] == 320 and report["design"]["steps"] == 6400 and
              report["design"]["parameters"] == bank.train.parameters(320), "Cannot pool different scales")
        check(report["analysis_sha256"] == file_sha(__file__) and
              report["decisions_sha256"] == file_sha(root/"decisions.json") and
              all(file_sha(root/name) == sha for name, sha in report["inputs"].items()) and
              report["sources"] == (reports[0]["sources"] if reports else report["sources"]),
              "Changed report or sealed inputs")
        data = read(root/"decisions.json")
        reproduced = _aggregate(data, 2)
        check(all(report["design"][k] == v for k, v in reproduced.pop("design").items()) and
              all(report[k] == v for k, v in reproduced.items()), "Report no longer reproduces")
        rows.extend(data)
        reports.append(report)
        p = report["physical"]
        intervals.append((datetime.fromisoformat(p["first_search"]), datetime.fromisoformat(p["last_deployment"])))
    check({r["design"]["study"] for r in reports} == {"pair0", "pair1", "pair2"} and
          len({r["design"]["backend"] for r in reports}) == 1, "Unexpected study or mixed backends")
    # Same two GPUs. Bill the union of observed experiment windows, excluding gaps.
    elapsed, previous = 0., None
    for start, end in sorted(intervals):
        check(start < end, "Invalid physical interval")
        if previous is None or end > previous:
            elapsed += (end-max(start, previous or start)).total_seconds()
            previous = end
    ledger = [r["physical"] for r in reports]
    physical = {k: sum(a[k] for a in ledger) for k in
                ("search_count", "search_targets", "search_s", "deployment_count", "deployment_s",
                 "deployment_targets", "qwen_load_s", "qwen_warmup_s", "qwen_verification_s")}
    for k in ("unique", "proposals", "rankings"):
        physical[k] = {name: sum(a[k][name] for a in ledger) for name in ledger[0][k]}
    physical.update(through_deployment_seconds=elapsed, through_deployment_usd=elapsed*2*PRICE)
    summary = _aggregate(rows, 6)
    summary["design"].update(study="pooled", width=320, parameters=bank.train.parameters(320),
                             steps=6400, backend=reports[0]["design"]["backend"])
    summary.update(analysis_sha256=file_sha(__file__), physical=physical,
                   merged_reports=[file_sha(p/"summary.json") for p in roots],
                   deployment=dict(deployments=physical["deployment_count"],
                       max_s=max(r["deployment"]["max_s"] for r in reports),
                       over_reserve={k: v for r in reports for k, v in r["deployment"]["over_reserve"].items()}))
    return _publish(Path(output), summary, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", nargs=3, type=Path)
    args = parser.parse_args()
    print(merge(args.roots, args.output)["primary"])
