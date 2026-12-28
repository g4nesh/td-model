"""Closed-loop data reuse experiment using the original agent protocol.

Run --lock, then --gpu 0 and --gpu 1 in separate processes. Use --resume
only with --gpu to reuse valid cached calls and completed policy traces.
After both workers finish, run --seal before deployment, then --audit to
verify the same decisions. Use binding() once within an isolated process
for agent_search and the per-decision agent_results helpers.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
from unittest.mock import patch

from scripts import agent_qwen as qwen, agent_results, agent_search as search, agent_select
from scripts import exposure_bank as bank, exposure_select as rules, exposure_text as books
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

PRIMARY = "reversal_split"
CAPS = (600,)
RESERVE = 75
POLICIES = (*search.POLICIES, *rules.EXTRA)
FUSIONS = (*search.FUSIONS, *rules.NEED_QWEN)
_select, _sources, _context = search.select, search.source_hashes, qwen.context
_proposal, _rank = qwen.proposal, qwen.rank_query


def datasets(gpu):
    return bank.shard(gpu)


class _Menu:
    @staticmethod
    def index(dataset):
        # Keep the original proposal RNG with a common index across both
        # seeds and all sizes of each book. Tried options stay excluded.
        return books.CORPORA.index(bank.metadata(dataset)["book"])


def context(dataset):
    """Use the actual training size without exposing the seed or internal ID."""
    book = bank.metadata(dataset)["book"]
    prompt = _context(dataset)
    marker = f" on {dataset}, "
    check(prompt.count(marker) == 1, "Unexpected Qwen context")
    return prompt.replace(marker, f" on {book}, ")


def proposal(dataset, history, spent_units, spent_seconds):
    # Only "prompt" is tokenized. Namespace receipt keys by dataset since both
    # devices independently execute the same initial prompt for each book/size.
    return dict(_proposal(dataset, history, spent_units, spent_seconds), dataset=dataset)


def rank_query(dataset, prefixes, rotation, history=None):
    return dict(_rank(dataset, prefixes, rotation, history), dataset=dataset)


def select(dataset, policy, proposed, history, recs, selector, call):
    # Reuse exactly the original prefix, pause, Qwen call and billing logic.
    def extension(inputs, ranking, scores):
        return {policy: rules.order(policy, selector, inputs, ranking, scores)}

    return _select(dataset, policy, proposed, history, recs,
                   extension if policy in rules.EXTRA else selector, call)


def source_hashes():
    base = Path(__file__).resolve().parents[1]
    return {**_sources(), **{f: file_sha(base/f) for f in (
        "scripts/exposure_search.py", "scripts/exposure_select.py", "scripts/exposure_bank.py",
        "scripts/exposure_text.py", "scripts/agent_select.py", "scripts/agent_results.py")}}


@contextmanager
def binding():
    """Temporarily adapt shared module globals. Never overlap different studies."""
    check(search.select is _select and len(POLICIES) == len(set(POLICIES)) == 32,
          "Nested binding or unexpected policy set")
    with bank.binding(), \
         patch.multiple(qwen, CORPORA=_Menu, SOURCES=bank.text.SOURCES, row=bank.row, context=context,
                        proposal=proposal, rank_query=rank_query), \
         patch.object(agent_results, "expected_manifest", bank.text.expected_manifest), \
         patch.multiple(search, PRIMARY=PRIMARY, POLICIES=POLICIES, FUSIONS=FUSIONS,
                        CAPS=CAPS, RESERVE=RESERVE, source_hashes=source_hashes,
                        select=select, search=run_shard, seal=seal):
        yield search


def run_shard(root, gpu, folder, resume=False):
    """Run 18 contexts on one GPU. Existing files are never overwritten."""
    check(search.select is select and os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu),
          "Missing experiment binding or GPU mismatch")
    search.verify_lock(root)
    receipt = search.validate(root, gpu)
    directory = root/"agent"/str(gpu)
    if directory.exists():
        check(resume, "Existing search directory requires --resume")
        for path in directory.glob("*.json"):
            read(path)  # Stop on partial writes before loading the model.
    io = search.overhead(root, gpu)
    selector = agent_select.build(read(root/"history.json"))
    agent = qwen.Qwen(root, folder, gpu)
    sources = source_hashes()
    for d in datasets(gpu):
        recs = search.load_bank(root, receipt, d)
        for policy in search.POLICIES:
            path = directory/f"{d}-{policy}.json"
            if not path.exists():
                result = search.run_policy(d, policy, recs, selector, agent, io)
                write_json(path, dict(result, sources=sources, freeze=receipt["binding"]))
            else:
                prior = read(path)
                check(resume and prior["sources"] == sources and prior["freeze"] == receipt["binding"]
                      and prior["dataset"] == d and prior["policy"] == policy, "Trace drift")
            print(now(), d, policy, "complete", flush=True)


def seal(root, audit=False):
    """Replay the original search with expanded shards and one common cap."""
    check(search.select is select, "Missing experiment binding")
    lock = search.verify_lock(root)
    selected, traces, queries = {}, {}, {}
    selector = agent_select.build(read(root/"history.json"))
    sources = source_hashes()
    weights, engine = file_sha(root/"weights.json"), file_sha(qwen.__file__)
    for gpu in (0, 1):
        receipt = search.validate(root, gpu)
        io = search.overhead(root, gpu)
        directory = root/"agent"/str(gpu)

        def replay(q):
            key = qwen.digest(q)
            path = directory/(key+".json")
            d = read(path)
            check(d["revision"] == qwen.REV and d["model"] == qwen.MODEL and d["gpu"] == gpu
                  and d["weights"] == weights and d["source"] == engine and d["input_tokens"] > 0
                  and d["output_tokens"] == 2*q["count"]-1, "Unexpected model receipt")
            digest = file_sha(path)
            check(queries.setdefault(key, digest) == digest, "Ambiguous Qwen receipt")
            return d

        for dataset in datasets(gpu):
            recs = search.load_bank(root, receipt, dataset)
            selected[dataset] = {}
            first = None
            for policy in search.POLICIES:
                path = directory/f"{dataset}-{policy}.json"
                prior = read(path)
                check(all(math.isfinite(r["numeric_s"]) and r["numeric_s"] >= 0
                          for r in prior["rounds"]), "Invalid decision latency")
                result = search.run_policy(dataset, policy, recs, selector, replay, io, replay=prior)
                check(prior == dict(result, sources=sources, freeze=receipt["binding"]), "Decision drift")
                traces[path.name] = file_sha(path)
                if policy != "grid":
                    offers = result["rounds"][0]["proposed"]
                    if first is None:
                        first = offers
                    check(offers == first, "Initial proposals differ")
                selected[dataset][policy] = search.cut(result, CAPS[0])[-1]["best"]
    check(set(selected) == set(bank.CORPORA) and len(traces) == len(selected)*len(search.POLICIES),
          "Incomplete decision coverage")
    plan = dict(freeze=file_sha(root/"freeze.json"), inference_lock=lock,
                selected=selected, sources=sources, traces=traces, queries=queries,
                caps=list(CAPS), reserve=RESERVE)
    if audit:
        check(read(root/"choices.json") == plan, "Sealed plan drift")
    else:
        write_json(root/"choices.json", plan)
    print("Choices verified", file_sha(root/"choices.json"), len(queries), "unique calls",
          sum(len(set(x.values())) for x in selected.values()), "deployment runs", flush=True)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("/workspace/q32"))
    parser.add_argument("--resume", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gpu", type=int, choices=(0, 1))
    group.add_argument("--seal", action="store_true")
    group.add_argument("--audit", action="store_true")
    group.add_argument("--lock", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and args.gpu is None:
        parser.error("--resume requires --gpu")
    with binding():
        if args.lock:
            check(not (args.root/"agent").exists(), "Already started")
            write_json(args.root/"inference-lock.json", dict(created=now(), inputs=search.lock_inputs(args.root)))
        elif args.gpu is not None:
            run_shard(args.root, args.gpu, args.folder, args.resume)
        else:
            seal(args.root, audit=args.audit)


if __name__ == "__main__":
    main()
