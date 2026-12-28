"""Six fresh works for nested data reuse with fixed validation and test splits.

Use python -m scripts.exposure_text [--verify-only | --source-dir DIR].
Offline originals are named after CORPORA, e.g., karamazov.txt. Each work is one
study context with ordered, disjoint byte ranges within the same book.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.long_text import _payload
from scripts.portfolio_text import _array, _attribution
from scripts.transfer_data import SPLITS, _download, _json_bytes, _read_file, sha256

DEFAULT_ROOT = Path("data/exposure-text-20261228")
# The source byte offsets exclude Gutenberg marker text and retain line endings.
TRAIN_BYTES = (60_000, 180_000, 540_000)
SOURCES = {
    "karamazov": dict(
        ebook=28054, title='The Brothers Karamazov', author='Fyodor Dostoyevsky',
        credits='Translated by Constance Garnett',
        language="English", revision="2026-09-18",
        bytes=2039141, sha256="2e75c187cb750df3f7c910fa90970b264b9a4fee212be2a73c6bb507d9ad22fe",
        start=885, end=2020232, body="18b0c9162857a1fd6005d3ecb0b2249d06854f48c019902098dfc370fc75ff13",
        license="8d73121bf7f11f5384d3ccc8317bbbd976deed9da2bbab68dafdb3b2f64bb4d2",
        splits=["bc96291814db24bd6bc92393873be9de2e6c004c2b22b91320ae46d9fd0d0d1b",
                "d068a78f50733f4fc682a75c6ebd12338eb6222f84f42b83fe9261154172f208",
                "5a6bad72d9436dcade348a2f7d3e4ba3e3d710219df2cbebdce202d34f0101af"]),
    "mousquetaires": dict(
        ebook=13951, title='Les trois mousquetaires', author='Alexandre Dumas and Auguste Maquet',
        credits='No separate production credits listed in the edition header.',
        language="French", revision="2024-10-28",
        bytes=1450561, sha256="46c01913219e6ff165256b8cbcaec7034b004f785a147341911b3caee70ccfcc",
        start=872, end=1431651, body="ab8a10a9f7f1bb22e36115676876475ccfa5bdc9c148881ef63873df9a707893",
        license="b6f881877965fd2e145dd233659ee295c26dc74cda6b2521b5cc49d879431b69",
        splits=["e07195e336730c5f1a7ac1673e6cf06e69fc464a37d1809bf10d12ba067b9973",
                "0a8f234fa2b6b973df19450e9e89e47f70f59c349ebf6ee90c0feed129d89d0a",
                "1fee87b267ecd60174cdea2f1454c30ae3f4011aff53de3f92c1b21d1e6c46cf"]),
    "regenta": dict(
        ebook=17073, title='La Regenta', author='Leopoldo Alas',
        credits='Produced by Chuck Greif',
        language="Spanish", revision="2020-12-12",
        bytes=1889429, sha256="29cd4c40b2a89cf643f7b3f3a53f8bbef1e67b9be204333bcb9a4dd50b61e86f",
        start=846, end=1870532, body="f8313026102bcb3a7f112cae6b389966315bd06bd3b95c481267849b93fe14f0",
        license="34adcfbeeb61b6cd7ef319069da3e797835287602eee84756cf3afa0947a444b",
        splits=["bca2bc4fb494d2ed4a97a805cfe2b1654cecb49a418e3fe6d4c994ff3809baab",
                "e172ae03542dd9d22776fa038f9cde1fe6d5afce5a3c51f5e7b193413224bcb7",
                "7d09b1fb181c821fff94b429da69c950279c70350e599416a934295896b160bc"]),
    "shuihu": dict(
        ebook=23863, title='水滸傳', author="Nai'an Shi",
        credits='Produced by Xiu-Mei Lin',
        language="Chinese", revision="2016-05-20",
        bytes=1632003, sha256="9d5b723b57f462545d412593870e7f48157829777b9329350a29bc44fd654789",
        start=835, end=1613107, body="f92c53bb93f67550cb75a7a7be1f2f3d5064850d48a05b1abd45046876a35baf",
        license="b9abb5fe5d001df6af9da376e8fa33759440359e4a606ea9f8474a1568573678",
        splits=["49908499a00ebeb74751d997a48b1f9ac0476418cf60dc3c1788e84bf4678d19",
                "5e2fa9cd083449a9b58a665d4420299399ab6e14d4af6fe20438e0d268833e78",
                "80e2e2996f127797af3e64428b91fc32d109828ab5bbec7e3fe38da7faadcea3"]),
    "zauberberg": dict(
        ebook=65661, title='Der Zauberberg. Erster Band', author='Thomas Mann',
        credits='Jens Sadowski and the Online Distributed Proofreading Team at https://www.pgdp.net',
        language="German", revision="2021-06-21",
        bytes=1028977, sha256="744006eb20ad2119672f1935fd550e59c273a070a0fb521723d0edf0553b341f",
        start=925, end=1010004, body="3b8f8bc64f1f0cd8ee65d30c2b5a074ad62d8cf1c16c8815df4bb61d2783ff32",
        license="4c757277e456c4df13b231559828e5ac5dac19775495ebbbfd423f566f639e56",
        splits=["90febd8729753089381152c708a7080ca6a94145b1bbf3f036d1855d0899bcfe",
                "6b7b943c4848faa0e0745d83cf1d7d21fdbf5a377163d339b8eabfb215925ce9",
                "1716d01439eed80b115eb07125b3af5f4c597ca6ce3b76bf6de37a484ce0c530"]),
    "amaro": dict(
        ebook=31971, title='O crime do padre Amaro, scenas da vida devota', author='Eça de Queirós',
        credits='Produced by Rita Farinha and the Online Distributed Proofreading Team at https://www.pgdp.net (This file was produced from images generously made available by National Library of Portugal (Biblioteca Nacional de Portugal).)',
        language="Portuguese", revision="2021-01-06",
        bytes=897869, sha256="a447e10ccb6a39bd7dde53157c7a81a145b6533afd006a497dce224826bf139d",
        start=1179, end=878937, body="1a904f123dd6eb7185f27b85739f6e8a0d5ff0597411fc5cab0ca4f7b621fa85",
        license="9ce0d2f02dd94d27984c5a1150b0a526be2d47ff2580bb2b490840bd6c367b69",
        splits=["d30d770fa3562601d6c7e22c40045513324850d63a7de08ca1bfca59b5c937d1",
                "f2e4d7304292a9511613ad21e2154eff29e889cd076de3acd788b451360876be",
                "d60c684f0c7f783b57621efdb6b9b96090c86ad5089a19ad335904054ca7c216"]),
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
    m = expected_manifest(dataset)
    directory = Path(root)/dataset
    if directory.exists() or directory.is_symlink():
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
