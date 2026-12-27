"""Holdouts for the long-horizon study, with byte-preserving train/validation/test splits.

Run python -m scripts.long_text [--source-dir DIR] or --verify-only.
Offline originals are quijote.txt and wealth.txt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.portfolio_text import _array, _attribution
from scripts.transfer_data import SPLITS, _download, _json_bytes, _read_file, sha256

DEFAULT_ROOT = Path("data/long-text-20261227")
SOURCES = {
    "quijote": dict(
        ebook=2000, title="Don Quijote", author="Miguel de Cervantes Saavedra",
        credits="an anonymous Project Gutenberg volunteer and Joaquin Cuenca Abela",
        language="Spanish", revision="2026-11-05",
        bytes=2225777, sha256="8a3738c61aa507f2319fad526a886c2de74c17c7ba1d64726c53d3591fa62321",
        start=902, end=2206879, body="7d4118a025bc9025049dbdccaf0571cd600474a7d1ab5bfcac6d74526bf4032c",
        license="9454fa2ca6aff3be287d012439cc6d99081a7f353e78e6430f37605e7c4b6fc4",
        splits=["6c7b2d8a9f73f4458e550923caf254f34b808b67e8351f229ae077aa6ea7589f",
                "20abc49c3634417941a91679ec4d27a1abf94d9cd5fd8a400c72c3ccc336b865",
                "9a367d714cf5cb8207d064da2e2737183a2cd99d114388505e9a248bf31107b2"]),
    "wealth": dict(
        ebook=3300, title="An Inquiry into the Nature and Causes of the Wealth of Nations",
        author="Adam Smith", credits="Colin Muir and David Widger",
        language="English", revision="2025-07-03",
        bytes=2468951, sha256="e91d52dca43fd0fd69baf7776b00a5d8e74b69675b6b608ca8a0378aaf3ae58d",
        start=1000, end=2450002, body="84c1296de953d01ab45c07976275cad300ed57ffbd846f6ec2a0bed3d61880d7",
        license="ac0aa33703d50fb48fa81e11d0819aa9f28fa70b4fcfb3270a327a6ea4c98215",
        splits=["3a0554a1d3005496fe7e4c1935df24a867ce6c44071f614bed1b8a4c0f08e14c",
                "feb9d99cca15be703c0ca60cba0f73e65d6a7050f14533a7082e58b3823919c7",
                "d11aaeb740837fc5f62441d727ac849e6e9e1506e224c5b3cd49d6b3211fa658"]),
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
                  rights="This edition is listed as public domain in the USA. The unchanged source "
                         "and full terms are retained. Follow LICENSE.txt for redistribution.")
    a, b = s["start"], s["end"]
    length = b-a
    cuts = (a, a+8*length//10, a+9*length//10, b)
    credit = _attribution(source)
    files = {"source.txt": dict(bytes=s["bytes"], sha256=s["sha256"]),
             "LICENSE.txt": dict(bytes=s["bytes"]-b, sha256=s["license"]),
             "ATTRIBUTION.txt": dict(bytes=len(credit), sha256=sha256(credit))}
    for split, left, right, digest, minimum in zip(
            SPLITS, cuts[:-1], cuts[1:], s["splits"], (1048576, 90000, 90000), strict=True):
        if not 0 <= left < right < s["bytes"] or right-left < minimum:
            raise ValueError("Invalid split positions or insufficient bytes")
        files[split+".txt"] = dict(source_start=left, source_end=right, bytes=right-left, sha256=digest)
    return dict(schema="td-portfolio-byte-corpus-v1", dataset=dataset, source=source, files=files,
                selection=dict(source_start=a, source_end=b, bytes=length, sha256=s["body"]),
                tokenization=dict(unit="byte", vocabulary_size=256, dtype="int64", normalization="none"),
                split_rule="Body between START and END marker texts including line endings, floor 80% and 90% cuts",
                leakage_boundary="Disjoint source byte positions. Natural repetitions retained.",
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
    if type(size) is not int or not 8192 <= size <= parent["bytes"]:
        raise ValueError("Invalid train_bytes prefix")
    arrays["train"] = arrays["train"][:size].copy()
    meta["train"] = dict(parent, bytes=size, source_end=parent["source_start"]+size,
                         sha256=sha256(arrays["train"].astype(np.uint8).tobytes()),
                         parent_sha256=parent["sha256"], parent_bytes=parent["bytes"],
                         parent_source_end=parent["source_end"],
                         selection="first train_bytes bytes of the original train file; path is the parent file")
    return arrays, meta


def load_test(dataset, root=DEFAULT_ROOT):
    directory, m, _ = _manifest(dataset, root)
    return _array(directory, m, "test")


def _payload(m, raw):
    """Recreate all derived files and verify their pins before any writes."""
    a, b = m["selection"]["source_start"], m["selection"]["source_end"]
    if sha256(raw) != m["source"]["sha256"] or sha256(raw[a:b]) != m["selection"]["sha256"]:
        raise ValueError("Pinned source or body mismatch")
    blobs = {"source.txt": raw, "LICENSE.txt": raw[b:], "ATTRIBUTION.txt": _attribution(m["source"])}
    for name, info in m["files"].items():
        if "source_start" in info:
            blobs[name] = raw[info["source_start"]:info["source_end"]]
        if len(blobs[name]) != info["bytes"] or sha256(blobs[name]) != info["sha256"]:
            raise ValueError(f"Derived file mismatch: {name}")
    return blobs


def audit_dataset(dataset, root=DEFAULT_ROOT):
    directory, m, digest = _manifest(dataset, root)
    raw = _read_file(directory/"source.txt", m["files"]["source.txt"])
    for name, blob in _payload(m, raw).items():
        if name != "source.txt" and _read_file(directory/name, m["files"][name]) != blob:
            raise ValueError(f"Reconstructed {name} differs from disk")
    return dict(dataset=dataset, status="passed", manifest_sha256=digest, source_sha256=sha256(raw),
                body_bytes=m["selection"]["bytes"], split_bytes={s: m["files"][s+".txt"]["bytes"] for s in SPLITS})


def prepare_dataset(dataset, root=DEFAULT_ROOT, source_bytes=None):
    m = expected_manifest(dataset)
    directory = Path(root)/dataset
    if directory.exists():
        if source_bytes is not None:
            _payload(m, source_bytes)
        return audit_dataset(dataset, root)
    raw = _download(m["source"]["url"]) if source_bytes is None else source_bytes
    blobs = _payload(m, raw)
    directory.mkdir(parents=True)
    for name, blob in {**blobs, "manifest.json": _json_bytes(m)}.items():
        with (directory/name).open("xb") as stream:
            stream.write(blob)
    return audit_dataset(dataset, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", choices=CORPORA, action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source-dir", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    results = []
    for dataset in args.dataset or CORPORA:
        if args.verify_only:
            results.append(audit_dataset(dataset, args.root))
        else:
            raw = (args.source_dir/(dataset+".txt")).read_bytes() if args.source_dir else None
            results.append(prepare_dataset(dataset, args.root, raw))
    print(json.dumps({"datasets": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
