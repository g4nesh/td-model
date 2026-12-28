"""Matched 6-book x 3-prefix x 2-seed bank on two isolated GPU processes.

Use the agent_train preflight with --width 320 --probe30 on both GPUs.
For i in {0,1}, start one process per GPU for search, then after sealing
choices repeat with --phase deploy:

    CUDA_VISIBLE_DEVICES=0 python -m scripts.exposure_bank ROOT --gpu 0 --phase search

Only the book and replica determine each seed pair. The three sizes share
the seed pair, initialization and validation positions. Different training
prefix lengths give different sampled training offsets. Each device sees
every book and size, with one replica per device.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import random

from scripts import agent_bank as bank, exposure_text as books
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha


RATES, WIDTH, STEPS = bank.RATES, bank.WIDTH, bank.STEPS
SOURCES = (*bank.SOURCES, "scripts/exposure_bank.py", "scripts/exposure_text.py")
_CONTEXTS = {f"{book}-{size//1000}k-s{seed}": (book, size, seed)
             for seed in (0, 1) for book in books.CORPORA for size in books.TRAIN_BYTES}
CORPORA = tuple(_CONTEXTS)
TRAIN_BYTES = tuple(size for _, size, _ in _CONTEXTS.values())


def metadata(dataset):
    check(isinstance(dataset, str) and dataset in _CONTEXTS, "Unknown exposure context")
    book, size, seed = _CONTEXTS[dataset]
    return dict(book=book, train_bytes=size, seed_index=seed)


def shard(gpu):
    check(type(gpu) is int and gpu in (0, 1), "Expected GPU 0 or 1")
    return tuple(d for d, (_, _, replica) in _CONTEXTS.items() if replica == gpu)


def row(dataset, index, deploy=False):
    check(type(index) is int and 0 <= index < len(RATES), "Invalid rate index")
    check(type(deploy) is bool, "deploy must be boolean")
    meta = metadata(dataset)
    pair = 2 * books.CORPORA.index(meta["book"]) + meta["seed_index"]
    return dict(run_id=f"{dataset}-{index:02d}", dataset=dataset, architecture="causal_mixer",
                width=WIDTH, parameters=bank.train.parameters(WIDTH), train_bytes=meta["train_bytes"],
                steps=STEPS, seed=(899000 if deploy else 898000) + pair,
                lr=RATES[index], wd=.075, schedule="cosine")


class _Text:
    """Translate collection context IDs to their one underlying pinned edition."""

    SOURCES = {d: books.SOURCES[book] for d, (book, _, _) in _CONTEXTS.items()}

    @staticmethod
    def load_subset(recipe):
        meta = metadata(recipe["dataset"])
        check(recipe["train_bytes"] == meta["train_bytes"], "Prefix does not match context")
        return books.load_subset(dict(recipe, dataset=meta["book"]))

    @staticmethod
    def expected_manifest(dataset):
        return books.expected_manifest(metadata(dataset)["book"])

    @staticmethod
    def load_test(dataset):
        return books.load_test(metadata(dataset)["book"])


text = _Text()


def _assignment(gpu, selected=None):
    contexts = shard(gpu)
    if selected is not None:
        check(isinstance(selected, dict) and set(selected) == set(CORPORA), "Incomplete deployment choices")
        names = None
        for dataset, policies in selected.items():
            check(isinstance(policies, dict) and policies and
                  all(isinstance(k, str) and k.strip() for k in policies) and
                  (names is None or policies.keys() == names), "Inconsistent policy set")
            names = policies.keys()
            for index in policies.values():
                row(dataset, index, True)
    jobs = []
    for dataset in contexts:
        if selected is None:
            indices = list(range(len(RATES)))
            random.Random(851900 + CORPORA.index(dataset)).shuffle(indices)
        else:
            indices = sorted(set(selected[dataset].values()))
        jobs.extend(row(dataset, i, selected is not None) for i in indices)
    return jobs


@contextmanager
def binding():
    """Temporarily adapt agent_bank in a dedicated process. Do not share across threads."""
    replacements = dict(CORPORA=CORPORA, TRAIN_BYTES=TRAIN_BYTES, RATES=RATES, STEPS=STEPS,
                        WIDTH=WIDTH, SOURCES=SOURCES, text=text, row=row, _assignment=_assignment)
    previous = {k: getattr(bank, k) for k in replacements}
    try:
        for k, v in replacements.items():
            setattr(bank, k, v)
        yield bank
    finally:
        for k, v in previous.items():
            setattr(bank, k, v)


def run(root, phase, gpu):
    root = Path(root)
    freeze = read(root / "freeze.json")
    check(freeze["rates"] == list(RATES) and freeze["rows"] == [row(d, 0) for d in CORPORA],
          "Frozen exposure plan differs")
    base = Path(__file__).resolve().parents[1]
    check(all(file_sha(base / name) == digest for name, digest in freeze["sha256"].items()),
          "Frozen source drift")
    with binding():
        return bank.run(root, phase, gpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gpu", required=True, type=int, choices=(0, 1))
    parser.add_argument("--phase", required=True, choices=("search", "deploy"))
    args = parser.parse_args()
    run(args.root, args.phase, args.gpu)
