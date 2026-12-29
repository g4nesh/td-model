"""Pinned, nested byte prefixes of six English works for retrieval evaluation.

Run python -m scripts.retrieval_text [--verify-only | --source-dir DIR].
Offline inputs are original Project Gutenberg downloads named by ebook ID,
for example 1023.txt. Existing outputs are verified and never overwritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

from scripts.long_text import _payload
from scripts.portfolio_text import _array, _attribution
from scripts.transfer_data import SPLITS, _download, _json_bytes, _read_file, sha256

DEFAULT_ROOT = Path("data/retrieval-text-20261229")
TRAIN_BYTES = (60_000, 180_000)
SOURCES = {
    "bleak": dict(
        ebook=1023, title='Bleak House', author='Charles Dickens',
        credits='Donald Lainson, Toronto, Canada and revised by Thomas Berger and Joseph E. Loewenstein, M.D.',
        language='English', revision="2026-03-11",
        bytes=2044802, sha256="27e002dee487817b00ba884f3d5ffd8dbb821f82353e914cdc22bf33c413ba16",
        start=954, end=2025904, body="10f6b0a744725683c56b5a47ab5892ee7b49b337f964625ac26d2a58302808a3",
        license="1c9b4f71fece2c098be5f52d5d199a03d21fd1b993c637671a554cf4196761f2",
        splits=["1054c3d119c4237ade935a95af92f364db151ce1eed724185dd505b244cee54d",
                "6d8812f08dbf0330ecbc18465df740cfc4e24bb09a4141bea2c10d64fe492061",
                "dd8d154baabfbe58644393a099a5f76f7b90e8762b95445afac60e33fbe28b0e"]),
    "eyre": dict(
        ebook=1260, title='Jane Eyre: An Autobiography', author='Charlotte Brontë',
        credits='Illustrator: F. H. Townsend. David Price',
        language='English', revision="2025-09-27",
        bytes=1084803, sha256="13414dee2951c3ee731d76d2ffd822016b2479c892162760c5d0eb2aa5fa7631",
        start=915, end=1065889, body="71955e437bf799927437cd987d96e39017ef8f0041dae7bfcd70307d22ab305f",
        license="03be2a66ba4109d1bac1cb125bfdd191d23a29d7ee8b750c7bd817fed4f30284",
        splits=["c05ad46f369d94996bf163ecebea74ef624658c34a82f977f8e918b63c8ac04a",
                "918678e41b161ff50a6c216c7541d350eaaaa968c74779d53bcfb35cf76c5841",
                "cfdbb35ccb84f521f2108b7e91c6f0d7d57529f124a30753a10053e514fa91e7"]),
    "crime": dict(
        ebook=2554, title='Crime and Punishment', author='Fyodor Dostoyevsky',
        credits='Translator: Constance Garnett. John Bickers, Dagny and David Widger',
        language='English', revision="2026-10-16",
        bytes=1202773, sha256="4a84a709a6e355f5fa555c7276c8a90125eb9d06f63bc8663410c3d1297eb688",
        start=921, end=1183866, body="22857ccba9648c1a545952e90f55c565c9089ce265f7584c38d81eb43b98486b",
        license="c94c6be83dda5317070081a3953613bb5c10a1a59e0106d522d3e4cea919aa6c",
        splits=["25318aff61d6c0b88a7147bf514fd779893bde3eab615c69b534bf1ff8253d2b",
                "795ba9e4709ae395c706a3c22ea19892d8d8c41903fe748415b348500eccc336",
                "9b12d7b43a6549d39cbdab934f566ffa64b5b5a1a0cc8546b3ac282f551590f0"]),
    "montaigne": dict(
        ebook=3600, title='Essays of Michel de Montaigne — Complete', author='Michel de Montaigne',
        credits='Editor: William Carew Hazlitt. Translator: Charles Cotton. David Widger',
        language='English', revision="2023-03-16",
        bytes=3105655, sha256="1b4c87312f0890e04cecee48e3a5fa263de65743230b819e16cb1bd72f7aee59",
        start=994, end=3086726, body="9afb8a3d86fbc108a4ba8ec49a53249b99347936fcf48d134ee492505bbc0fc3",
        license="f42545539262e23fd7291d20f6b51b1ab20163651c43d7bb57d9fdec6475769d",
        splits=["2ccbf8fc563e07d9630fae25511867f1e4442061b448256d5d36f9835269c616",
                "ee0598991dacacc6dcb7cd2e4e3446135786b24ce5e9aecd79d438bcf0909802",
                "591c8348dbbe90abe7474fc84f456ca64c790b355ef6f03876d1a8fb0eef3e0a"]),
    "iliad": dict(
        ebook=6130, title='The Iliad', author='Homer',
        credits='Translator: Alexander Pope. Annotator: Theodore Alois Buckley. Anne Soulard, Juliet Sutherland, Charles Franks, and The Online Distributed Proofreading Team',
        language='English', revision="2026-02-07",
        bytes=1161373, sha256="ca4f23115b384b0219427ef208e875f0351820b8f80f28259272997ea581c36b",
        start=964, end=1142477, body="029c648dcf67289e10488fbcdc3e167a464bd56084e7085f0e37187d00a6a148",
        license="0ce088950aa9c7dd8a51af47e6656e0307dbbd7fea2cff2840c3f5c7a67078c6",
        splits=["ed19d51b9a757238f178b77619b38097694a42e00e0b748eed26d795c3e8679a",
                "328dea0aba7c4be67a693e6f61e2173a9b9ba036d5fe8e2201636d0f5791e83c",
                "c1c042fd577254b6c05bfb7312c15d70da4fcc41b82f94dfe049aed13dcb2a4e"]),
    "expectations": dict(
        ebook=1400, title='Great Expectations', author='Charles Dickens',
        credits='An Anonymous Volunteer and David Widger',
        language='English', revision="2024-12-17",
        bytes=1058204, sha256="9a637118af8e953e9764ec603d9b0a032883384d465acac2e27966a80cf1c6f8",
        start=881, end=1039299, body="8f127eb9c96bedab362aef9acfb2937aa0bbfe88858aa5bb7a835b191f07a152",
        license="9e755f7523d523b89f7cbd567f58fa42345fe23f1440e2376ef1d414967f6bb9",
        splits=["9ef0587053e4871d4c7f5c4a5c6489c87d55038448eb1e9833c1547e68e80335",
                "f4320f40cffdec76a6cd47b995d30ea502cb96e06103ccb2dd2563b3f74f5843",
                "30dd85f2cf49013ecc90daa16b8613eb29a8db11083b2963bba567a1398f48de"]),
}
CORPORA = tuple(SOURCES)
TITLES = {name: s["title"] for name, s in SOURCES.items()}


def expected_manifest(dataset):
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    s = SOURCES[dataset]
    page = f"https://www.gutenberg.org/ebooks/{s['ebook']}"
    source = {k: s[k] for k in ("ebook", "title", "author", "credits", "language", "revision", "bytes", "sha256")}
    source.update(provider="Project Gutenberg", attribution_url=page, rights_url=page,
                  url=f"https://www.gutenberg.org/cache/epub/{s['ebook']}/pg{s['ebook']}.txt",
                  rights="Unmodified source and full Project Gutenberg terms retained. "
                         "See LICENSE.txt and check local rights before redistribution.")
    a, b = s["start"], s["end"]
    length = b-a
    cuts = (a, a+8*length//10, a+9*length//10, b)
    credit = _attribution(source)
    files = {"source.txt": dict(bytes=s["bytes"], sha256=s["sha256"]),
             "LICENSE.txt": dict(bytes=s["bytes"]-b, sha256=s["license"]),
             "ATTRIBUTION.txt": dict(bytes=len(credit), sha256=sha256(credit))}
    for split, left, right, digest, minimum in zip(
            SPLITS, cuts[:-1], cuts[1:], s["splits"], (600_000, 75_000, 75_000), strict=True):
        if not 0 <= left < right < s["bytes"] or right-left < minimum:
            raise ValueError("Invalid split positions or insufficient bytes")
        files[split+".txt"] = dict(source_start=left, source_end=right, bytes=right-left, sha256=digest)
    return dict(schema="td-portfolio-byte-corpus-v1", dataset=dataset, source=source, files=files,
                selection=dict(source_start=a, source_end=b, bytes=length, sha256=s["body"]),
                tokenization=dict(unit="byte", vocabulary_size=256, dtype="int64", normalization="none"),
                split_rule="Body between START and END marker texts including line endings, floor 80% and 90% cuts",
                leakage_boundary="Disjoint byte positions within one work. Natural repetitions retained.",
                test_policy="Reserved for a separate locked evaluation. No trainer reads test.txt.")


def _manifest(dataset, root):
    m = expected_manifest(dataset)
    directory = Path(root)/dataset
    path = directory/"manifest.json"
    if directory.is_symlink() or path.is_symlink() or path.read_bytes() != _json_bytes(m):
        raise ValueError("Dataset or manifest differs from pinned contract")
    return directory, m, sha256(_json_bytes(m))


def load_data(dataset, root=DEFAULT_ROOT):
    directory, m, digest = _manifest(dataset, root)
    arrays = {s: _array(directory, m, s) for s in ("train", "validation")}
    meta = dict(dataset=dataset, manifest_sha256=digest, source_sha256=m["source"]["sha256"], unit="byte")
    for s in arrays:
        file = directory/(s+".txt")
        meta[s] = dict(m["files"][file.name], path=str(file.resolve()))
    return arrays, meta


def load_subset(row, root=DEFAULT_ROOT):
    arrays, meta = load_data(row["dataset"], root)
    size, parent = row["train_bytes"], meta["train"]
    if type(size) is not int or size not in TRAIN_BYTES or size > parent["bytes"]:
        raise ValueError("Invalid train_bytes prefix")
    arrays["train"] = arrays["train"][:size].copy()
    meta["train"] = dict(parent, bytes=size, source_end=parent["source_start"]+size,
                         sha256=sha256(arrays["train"].astype(np.uint8).tobytes()),
                         parent_sha256=parent["sha256"], parent_bytes=parent["bytes"],
                         parent_source_end=parent["source_end"],
                         selection="First train_bytes bytes of the original train file. Path refers to the parent file.")
    return arrays, meta


def load_test(dataset, root=DEFAULT_ROOT):
    directory, m, _ = _manifest(dataset, root)
    return _array(directory, m, "test")


def audit_dataset(dataset, root=DEFAULT_ROOT):
    directory, m, digest = _manifest(dataset, root)
    raw = _read_file(directory/"source.txt", m["files"]["source.txt"])
    for name, blob in _payload(m, raw).items():
        if name != "source.txt" and _read_file(directory/name, m["files"][name]) != blob:
            raise ValueError(f"Reconstructed {name} differs from disk")
    return dict(dataset=dataset, status="passed", manifest_sha256=digest, source_sha256=sha256(raw),
                body_bytes=m["selection"]["bytes"], split_bytes={s: m["files"][s+".txt"]["bytes"] for s in SPLITS})


def prepare_dataset(dataset, root=DEFAULT_ROOT, source_bytes=None):
    """Prepare from a downloaded file, a staged source.txt, or an HTTPS fetch."""
    m = expected_manifest(dataset)
    directory = Path(root)/dataset
    if directory.is_symlink():
        raise ValueError("Symlink dataset forbidden")
    if source_bytes is not None:
        _payload(m, source_bytes)
    staged = directory/"source.txt"
    if directory.exists():
        if set(directory.iterdir()) != {staged}:
            return audit_dataset(dataset, root)
        raw = _read_file(staged, m["files"]["source.txt"])
    else:
        raw = _download(m["source"]["url"]) if source_bytes is None else source_bytes
    blobs = _payload(m, raw)
    if directory.exists():
        del blobs["source.txt"]
    else:
        directory.mkdir(parents=True)
    for name, blob in {**blobs, "manifest.json": _json_bytes(m)}.items():
        with (directory/name).open("xb") as stream:
            stream.write(blob)
    return audit_dataset(dataset, root)


def prepare_all(root=DEFAULT_ROOT, source_dir=None):
    receipts = []
    for dataset in CORPORA:
        raw = None
        if source_dir is not None:
            raw = _read_file(Path(source_dir)/f"{SOURCES[dataset]['ebook']}.txt", SOURCES[dataset])
        receipts.append(prepare_dataset(dataset, root, raw))
    return receipts


def inspect_collection():
    """Offline, from the repository root with all previous split files restored."""
    old = Path("catalog/exposure-text-20261228")
    prior = json.loads((old/"sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for key, spec in item["split_files"].items():
            path = Path(prior["root"])/item["dataset"]/(key+".txt")
            previous[str(path)] = spec["sha256"]
    datasets, current = [], {}
    for dataset in CORPORA:
        audit = audit_dataset(dataset)
        m = expected_manifest(dataset)
        split_files = {key: m["files"][key+".txt"] for key in SPLITS}
        for key, spec in split_files.items():
            path = DEFAULT_ROOT/dataset/(key+".txt")
            current[str(path)] = _read_file(path, spec)
        train = current[str(DEFAULT_ROOT/dataset/"train.txt")]
        datasets.append(dict(dataset=dataset, manifest_sha256=audit["manifest_sha256"],
                             source=m["source"], split_files=split_files,
                             prefix_sha256={str(n): sha256(train[:n]) for n in TRAIN_BYTES}))
    matches = runpy.run_path(str(old/"audit.py"))["matches"]
    return datasets, previous, list(matches(current, previous))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source-dir", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--verify-overlap", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_overlap:
        if args.root != DEFAULT_ROOT:
            parser.error("--verify-overlap requires the original data tree")
        record = json.loads(Path("catalog/retrieval-text-20261229/sources.json").read_bytes())
        audit = record["overlap_audit"]
        if inspect_collection() != (record["datasets"], audit["previous_split_sha256"],
                                    audit["maximal_exact_matches"]):
            raise ValueError("Corpus or overlap audit differs from sources.json")
        print("Corpus and overlap audit reproduced")
        return
    results = ([audit_dataset(d, args.root) for d in CORPORA] if args.verify_only
               else prepare_all(args.root, args.source_dir))
    print(json.dumps({"datasets": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
