"""Fresh-book retrieval study. Use one process per study binding."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from scripts import agent_bank, agent_qwen as qwen, agent_results, agent_search as search
from scripts import exposure_bank as bank, exposure_freeze as old, exposure_search as previous
from scripts import retrieval_fast as fast, retrieval_policies as rules, retrieval_text as books
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

CAPS, RESERVE = (600,), 110
PAIRS = (("bleak", "eyre"), ("crime", "montaigne"), ("iliad", "expectations"))
# Repeat the first two works at larger scale. No model selection between panels.
STUDIES = {**{f"pair{i}": (pair, 320) for i, pair in enumerate(PAIRS)},
           "scale": (PAIRS[0], 512)}
NEW = ("scripts/retrieval_study.py", "scripts/retrieval_fast.py", "scripts/retrieval_text.py",
       "scripts/retrieval_policies.py", "catalog/retrieval-text-20261229/sources.json")
_BASE = Path(__file__).resolve().parents[1]
_BASE_ROW = bank.row
_BASE_HASHES = previous.source_hashes


def row(dataset, index, deploy=False):
    r = _BASE_ROW(dataset, index, deploy)
    meta = bank.metadata(dataset)
    # Reuse the same seed labels at both widths to keep the comparison paired.
    offset = 2*books.CORPORA.index(meta["book"]) + meta["seed_index"]
    return dict(r, seed=(901000 if deploy else 900000) + offset)


def source_hashes():
    return {**_BASE_HASHES(), **{k: file_sha(_BASE/k) for k in NEW}}


@contextmanager
def binding(study, mode="graph"):
    check(study in STUDIES and search.select is previous._select, "Bad or nested study")
    pair, width = STUDIES[study]
    contexts = {f"{book}-{size//1000}k-s{seed}": (book, size, seed)
                for seed in (0, 1) for book in pair for size in books.TRAIN_BYTES}
    text = bank._Text()
    text.SOURCES = {d: books.SOURCES[b] for d, (b, _, _) in contexts.items()}
    with (
        patch.multiple(bank, _CONTEXTS=contexts, CORPORA=tuple(contexts), books=books,
                       TRAIN_BYTES=tuple(n for _, n, _ in contexts.values()), WIDTH=width,
                       SOURCES=(*bank.SOURCES, *NEW), row=row, text=text),
        bank.binding(), fast.binding(mode),
        patch.multiple(previous, books=books, select=rules.select, agent_select=rules,
                       source_hashes=source_hashes),
        patch.multiple(qwen, CORPORA=previous._Menu, SOURCES=text.SOURCES, row=row,
                       context=previous.context, proposal=previous.proposal, rank_query=previous.rank_query),
        patch.object(agent_results, "expected_manifest", text.expected_manifest),
        patch.multiple(search, PRIMARY=rules.PRIMARY, POLICIES=rules.POLICIES,
                       CAPS=CAPS, RESERVE=RESERVE, source_hashes=source_hashes,
                       select=rules.select, run_policy=rules.run_policy, search=previous.run_shard, seal=seal)
    ):
        yield search


def plan(study, mode, source, history):
    prior = read(old.PRIOR)
    check(prior["history"] == old.HISTORY == file_sha(history) and prior["revision"] == qwen.REV
          and prior["rates"] == list(bank.RATES), "Wrong previous fit")
    check(qwen.digest(read(history)) == rules.HISTORY_DIGEST, "Decoded history mismatch")
    paths = sorted(set(prior["sha256"]) | set(bank.SOURCES) | set(source_hashes()) |
                   {str(old.PRIOR), "scripts/exposure_freeze.py", "scripts/agent_pipeline.py",
                    "configs/branch_smoke.json", "docs/retrieval-search.md",
                    "scripts/retrieval_queue.py", "scripts/retrieval_report.py",
                    "scripts/exposure_stats.py"})
    hashes = {p: file_sha(_BASE/p) for p in paths}
    check(all(hashes[k] == v for k, v in prior["sha256"].items()), "Original predictor changed")
    check(len(bank.CORPORA) == 8 and bank.WIDTH == STUDIES[study][1]
          and {bank.metadata(d)["book"] for d in bank.CORPORA} == set(STUDIES[study][0]),
          "Wrong study binding")
    return dict(study=study, source=source, mode=mode, history=old.HISTORY, revision=qwen.REV,
                model=qwen.MODEL, parent=file_sha(old.PRIOR), rates=list(bank.RATES),
                rows=[row(d, 0) for d in bank.CORPORA], sha256=hashes,
                policies=list(rules.POLICIES), primary=rules.PRIMARY,
                deployment_seeds=[row(d, 0, True)["seed"] for d in bank.CORPORA],
                caps=list(CAPS), reserve=RESERVE, target_cap=12*search.FULL)


def verify(root):
    frozen = read(root/"freeze.json")
    check(frozen == plan(frozen["study"], frozen["mode"], frozen["source"], root/"history.json"),
          "Plan mismatch")
    for dataset in bank.CORPORA:
        bank.text.load_subset(row(dataset, 0))
    return frozen


def freeze_all(base, history, mode="graph"):
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for study in STUDIES:
        with binding(study, mode):
            frozen = plan(study, mode, source, history)
            subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *frozen["sha256"]], check=True)
            subprocess.run(["git", "ls-files", "--error-unmatch", "--", *frozen["sha256"]],
                           check=True, stdout=subprocess.DEVNULL)
            root = base/study
            root.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(history, root/"history.json")
            write_json(root/"freeze.json", frozen)
            verify(root)
            print(study, file_sha(root/"freeze.json"), flush=True)


def seal(root, audit=False):
    """Replay the original search with expanded shards and one common cap."""
    check(search.select is rules.select, "Missing experiment binding")
    lock = search.verify_lock(root)
    selected, traces, queries = {}, {}, {}
    selector = rules.build(read(root/"history.json"))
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

        for dataset in bank.shard(gpu):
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
                if rules.uses_proposal(policy):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("freeze", "verify", "search", "infer", "deploy", "report"))
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    parser.add_argument("--mode", choices=fast.MODES, default="graph")
    parser.add_argument("--history", type=Path, default=Path("runs/exposure-2026-12-28/history.json"))
    parser.add_argument("--folder", type=Path, default=Path("/workspace/q32"))
    args = parser.parse_args()
    root, phase, gpu = args.root, args.phase, args.gpu
    if phase == "freeze":
        return freeze_all(root, args.history, args.mode)
    spec = read(root/"freeze.json")
    with binding(spec["study"], spec["mode"]):
        verify(root)
        if phase == "verify":
            return
        fast.check_profiles(root, spec["mode"])
        if phase in ("search", "deploy"):
            agent_bank.run(root, phase, gpu)
        elif phase == "infer":
            previous.run_shard(root, gpu, args.folder, resume=True)
        else:
            from scripts import retrieval_report
            retrieval_report.summarize(root)


if __name__ == "__main__":
    main()
