"""Closed-loop searches on a shared, sealed bank. No test imports or inputs.

Run --gpu 0 and --gpu 1 after the bank, then --seal before deployment.
The deterministic --audit path replays each decision from recorded Qwen calls.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

from scripts import agent_bank as bank, agent_qwen as qwen, agent_select
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

PRIMARY = "high_rp_local"
DIRECT = ("qwen_direct", "high_recipe", "extremes")
FUSIONS = ("fusion75_gap_ratio", "fusion75_traj_progress", "rank50_rp_local")
POLICIES = ("qwen", *DIRECT, "all", "halving", PRIMARY, *agent_select.ENDPOINTS,
            *agent_select.RETRIEVAL, *FUSIONS, "grid")
CAPS = (300, 450, 600)
RESERVE = 75
USD_PER_SECOND = 4.39/7200
FULL = bank.STEPS*512
GRID = (0, 5, 10, 15, 20, 30, 100)
# Even indices, spread across three groups. No feedback or LLM calls.
NO_AGENT = (0, 8, 14, 22, 4, 10, 18, 20, 2, 6, 12, 16)


def validate(root, gpu):
    frozen = read(root/"freeze.json")
    binding = file_sha(root/"freeze.json")
    check(file_sha(root/"history.json") == frozen["history"] and
          frozen["rates"] == list(bank.RATES) and frozen["revision"] == qwen.REV and
          frozen["rows"] == [bank.row(d, 0) for d in bank.CORPORA], "Protocol drift")
    base = Path(__file__).resolve().parents[1]
    check(all(file_sha(base/name) == sha for name, sha in frozen["sha256"].items()), "Frozen source drift")
    receipt = read(root/"search"/f"complete{gpu}.json")
    check(receipt["binding"] == binding and receipt["status"] == "completed" and
          not receipt["interrupted"] and receipt["gpu"] == gpu and
          set(receipt["records"]) == {job["run_id"] for job in bank._assignment(gpu)},
          "Search bank incomplete or interrupted")
    return receipt


def load_bank(root, receipt, dataset):
    """Records are private to the simulator. Only visible slices enter a prompt."""
    records = []
    for i in range(len(bank.RATES)):
        row = bank.row(dataset, i)
        rid = row["run_id"]
        path = root/"search"/"final"/(rid+".json")
        rec = read(path)
        check(file_sha(path) == receipt["records"][rid]["final"] and rec["row"] == row and
              rec["status"] == "completed" and rec["binding"] == receipt["binding"]
              and "test" not in rec and rec["grid"] == [p*bank.STEPS//100 for p in GRID],
              "Invalid search record")
        records.append(rec)
    return records


def overhead(root, gpu):
    p = root/f"profile{gpu}"/"profile"
    return dict(save=read(p/"prefix"/"fixture.json")["checkpoint_s"],
                resume=read(p/"final"/"fixture.json")["setup_s"])


def prefix(rec):
    return dict(row=rec["row"].copy(), **{k: [round(x, 5) for x in rec[k][:5]]
                                          for k in ("train", "validation")})


def visible(rec, i, stop):
    if stop == 0:
        return dict(index=i, seen=0)
    pos = GRID.index(stop)
    return dict(index=i, seen=stop, train=rec["train"][pos], validation=rec["validation"][pos])


def charge(rec, stop, pauses, io):
    """Bill measured executed segments and explicit extra saves/restores, in seconds."""
    if stop == 0:
        return dict(worker_s=0., extra_io_s=0., targets=0, eval_targets=0)
    k = GRID.index(stop)+1
    seconds = rec["elapsed_s"] if stop == 100 else (
        rec["setup_s"] + sum(s["elapsed_s"] for s in rec["segments"][:k]))
    extra = sum(io["save"] for p in pauses if p <= stop) + sum(io["resume"] for p in pauses if p < stop)
    return dict(worker_s=seconds, extra_io_s=extra, targets=stop*FULL//100, eval_targets=k*16384)


def rank_model(dataset, inputs, history, call):
    draws = [call(qwen.rank_query(dataset, inputs, j, history)) for j in range(4)]
    return qwen.aggregate(draws)


def select(dataset, policy, proposed, history, recs, selector, call):
    """The decision procedure has no use of terminal losses from the current round."""
    ids = sorted(proposed)
    order, pauses, seen, scores = [], [], {}, None
    plans = [bank.row(dataset, i) for i in ids]
    if policy in ("all", "grid"):
        order = ids
    elif policy in DIRECT:
        if policy == "high_recipe":
            order = [ids[i] for i in selector.recipe(plans)]
        elif policy == "extremes":
            order = [ids[0], ids[3], ids[1], ids[2]]
        else:
            order = proposed
    elif policy == "halving":
        pauses = [10, 30]
        ten = {i: recs[i]["validation"][2] for i in ids}
        three = sorted(ids, key=ten.get)[:3]
        order = sorted(three, key=lambda i: (recs[i]["validation"][5], i))
        order.extend(i for i in ids if i not in three)
        seen = {order[2]: 30, order[3]: 10}
    else:
        pauses = [20]
        seen = dict.fromkeys(ids, 20)
        inputs = [prefix(recs[i]) for i in ids]
        ranking = None
        if policy == "qwen" or policy in FUSIONS:
            ranking, scores = rank_model(dataset, inputs, history, call)
        if policy == "qwen":
            positions = ranking
        elif policy == "early":
            positions = sorted(range(4), key=lambda j: inputs[j]["validation"][-1])
        else:
            positions = selector(inputs, ranking, scores)[policy]
        order = [ids[i] for i in positions]
    check(sorted(order) == ids, "Invalid decision")
    for i in order[:4 if policy in ("all", "grid") else 2]:
        seen[i] = 100
    return order, [seen.get(i, 0) for i in ids], pauses, scores


def run_policy(dataset, policy, recs, selector, llm, io, replay=None):
    check(policy in POLICIES, "Unknown policy")
    history, rounds = [], []
    seconds, targets = 0., 0
    finished = {}
    n_rounds = 6 if policy in DIRECT else (3 if policy in ("all", "grid") else 5)
    for turn in range(n_rounds):
        draws = []
        cpu = time.monotonic()
        lookup_s = 0.

        def call(q):
            nonlocal lookup_s
            begin = time.monotonic()
            draw = llm(q)
            lookup_s += time.monotonic()-begin
            for item in draw["steps"]:
                probs = item["probabilities"]
                check(len(probs) == len(q["menu"]) and min(probs) >= 0 and
                      abs(sum(probs)-1.) < 1e-5 and 0 <= item["allowed_mass"] <= 1.0001 and
                      type(item["position"]) is int and 0 <= item["position"] < len(probs),
                      "Invalid probability receipt")
            check(draw["query"] == q and draw["elapsed_s"] > 0 and
                  draw["answer"] == ",".join(qwen.LETTERS[s["position"]] for s in draw["steps"]) and
                  draw["input_tokens"] > 0 and draw["output_tokens"] == 2*q["count"]-1 and
                  draw["choices"] == [q["menu"][s["position"]] for s in draw["steps"]] and
                  len(draw["choices"]) == q["count"] and all(s["probabilities"].index(
                      max(s["probabilities"])) == s["position"] for s in draw["steps"]), "Invalid model receipt")
            draws.append(draw)
            return draw

        if policy == "grid":
            proposed = list(NO_AGENT[4*turn:4*turn+4])
        else:
            proposed = call(qwen.proposal(dataset, history, targets/FULL, seconds))["choices"]
        check(len(set(proposed)) == 4 and not set(proposed).intersection(
            p["index"] for rnd in history for p in rnd), "Invalid or recycled proposal")
        order, stops, pauses, scores = select(dataset, policy, proposed, history, recs, selector, call)
        numeric_s = time.monotonic()-cpu-lookup_s
        ids = sorted(proposed)
        if replay is not None:
            numeric_s = replay["rounds"][turn]["numeric_s"]
        bills = [charge(recs[i], stop, pauses, io) for i, stop in zip(ids, stops, strict=True)]
        # Each strategy pays for calls as if it ran separately, even on cache hits.
        totals = {key: sum(item[key] for item in bills) for key in bills[0]}
        for key in ("input_tokens", "output_tokens", "elapsed_s"):
            totals[key if key != "elapsed_s" else "lm_s"] = sum(d[key] for d in draws)
        totals["numeric_s"] = numeric_s
        total_s = sum(totals[k] for k in ("worker_s", "extra_io_s", "lm_s", "numeric_s"))
        seconds += total_s
        targets += totals["targets"]
        check(targets <= 12*FULL, "Too many training targets")
        observations = [visible(recs[i], i, stop) for i, stop in zip(ids, stops, strict=True)]
        history.append(observations)
        finished.update({p["index"]: p["validation"] for p in observations if p["seen"] == 100})
        rounds.append(dict(proposed=list(proposed), ranked=order, pauses=pauses, scores=scores,
                           observed=observations, calls=[qwen.digest(d["query"]) for d in draws],
                           best=min(finished, key=lambda i: (finished[i], i)), cumulative_s=seconds,
                           cumulative_targets=targets, **totals))
        if seconds > CAPS[-1]:
            # Only a counterfactual audit round. No further prompts and no
            # selection or cost reporting based on the unfunded round.
            break
    check(targets == 12*FULL or seconds > CAPS[-1], "Training allowance mismatch")
    return dict(dataset=dataset, policy=policy, rounds=rounds)


def cut(result, cap):
    check(cap in CAPS, "Unknown cap")
    funded = [r for r in result["rounds"] if r["cumulative_s"] <= cap]
    check(funded, "No complete round under budget")
    return funded


def policy_key(policy, cap):
    return policy if cap == CAPS[-1] else f"{policy}@{cap}"


def source_hashes():
    return {f: file_sha(Path(__file__).resolve().parents[1]/f) for f in
            ("scripts/agent_search.py", "scripts/agent_qwen.py")}


def lock_inputs(root):
    refs = ["freeze.json", "history.json", "weights.json"]
    for i in (0, 1):
        refs.extend(f"profile{i}/{k}.json" for k in
                    ("verify", "profile", "profile/prefix/fixture", "profile/final/fixture"))
    return dict(sources=source_hashes(), policies=list(POLICIES), reserve=RESERVE,
                caps=list(CAPS), primary=PRIMARY, model=qwen.MODEL, revision=qwen.REV,
                files={name: file_sha(root/name) for name in refs})


def verify_lock(root):
    path = root/"inference-lock.json"
    check(read(path)["inputs"] == lock_inputs(root), "Pre-inference bindings changed")
    return file_sha(path)


def search(root, gpu, folder):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu), "GPU mismatch")
    verify_lock(root)
    receipt = validate(root, gpu)
    io = overhead(root, gpu)
    selector = agent_select.build(read(root/"history.json"))
    agent = qwen.Qwen(root, folder, gpu)
    for d in bank.CORPORA[gpu*4:gpu*4+4]:
        recs = load_bank(root, receipt, d)
        for policy in POLICIES:
            path = agent.directory/f"{d}-{policy}.json"
            if not path.exists():
                result = run_policy(d, policy, recs, selector, agent, io)
                write_json(path, dict(result, sources=source_hashes(), freeze=receipt["binding"]))
            print(now(), d, policy, "complete", flush=True)


def seal(root, audit=False):
    lock = verify_lock(root)
    selected, traces, queries = {}, {}, {}
    selector = agent_select.build(read(root/"history.json"))
    for gpu in (0, 1):
        receipt = validate(root, gpu)
        io = overhead(root, gpu)
        directory = root/"agent"/str(gpu)

        def replay(q):
            key = qwen.digest(q)
            path = directory/(key+".json")
            d = read(path)
            check(d["revision"] == qwen.REV and d["model"] == qwen.MODEL and d["gpu"] == gpu
                  and d["weights"] == file_sha(root/"weights.json") and
                  d["source"] == file_sha(qwen.__file__) and d["input_tokens"] > 0 and
                  d["output_tokens"] == 2*q["count"]-1, "Unexpected model receipt")
            queries[key] = file_sha(path)
            return d

        for dataset in bank.CORPORA[gpu*4:gpu*4+4]:
            recs = load_bank(root, receipt, dataset)
            selected[dataset] = {}
            first = None
            for policy in POLICIES:
                path = directory/f"{dataset}-{policy}.json"
                prior = read(path)
                result = run_policy(dataset, policy, recs, selector, replay, io, replay=prior)
                check(prior == dict(result, sources=source_hashes(), freeze=receipt["binding"]), "Decision drift")
                traces[path.name] = file_sha(path)
                if policy != "grid":
                    offers = result["rounds"][0]["proposed"]
                    if first is None:
                        first = offers
                    check(offers == first, "Initial proposals differ")
                for cap in CAPS:
                    selected[dataset][policy_key(policy, cap)] = cut(result, cap)[-1]["best"]
    plan = dict(freeze=file_sha(root/"freeze.json"), inference_lock=lock,
                selected=selected, sources=source_hashes(),
                traces=traces, queries=queries, caps=list(CAPS), reserve=RESERVE)
    if audit:
        check(read(root/"choices.json") == plan, "Sealed plan drift")
    else:
        write_json(root/"choices.json", plan)
    print("Choices verified", file_sha(root/"choices.json"), len(queries), "unique calls",
          sum(len(set(x.values())) for x in selected.values()), "deployment runs", flush=True)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("/workspace/q32"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gpu", type=int, choices=(0, 1))
    group.add_argument("--seal", action="store_true")
    group.add_argument("--audit", action="store_true")
    group.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if args.lock:
        check(not (args.root/"agent").exists(), "Already started")
        write_json(args.root/"inference-lock.json", dict(created=now(), inputs=lock_inputs(args.root)))
    elif args.gpu is not None:
        search(args.root, args.gpu, args.folder)
    else:
        seal(args.root, audit=args.audit)
