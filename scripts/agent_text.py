"""Eight held-out works for the budget-matched agent search pilot.

Use python -m scripts.agent_text [--verify-only | --source-dir DIR].
Offline originals are named after CORPORA, e.g., grant.txt. Each work is one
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

DEFAULT_ROOT = Path("data/agent-text-20261228")
# The source byte offsets exclude Gutenberg marker text and retain line endings.
SOURCES = {
    "grant": dict(
        ebook=4367, title="Personal Memoirs of U. S. Grant, Complete", author="Ulysses S. Grant",
        credits='David Widger',
        language="English", revision="2026-06-10",
        bytes=1669276, sha256="9c3691e53fd0542db6f1e1eebd22fb34b03e624d9d063684c5b0d8136e8a8085",
        start=920, end=1650348, body="d218fc133e7d11888282888aa3274d4e96a7f43bcadc87c0510fb4f50abd7f44",
        license="3b76dbd109b2ffd0ef1468ea61043771577bbf8f3b3a8b48a11491fdae84fe69",
        splits=["7c1e8cc35ffc7ad283e9783f0c9c1a893546ecc8f4916dfa0e77734df827f8b1",
                "baa3823c4d2f9b2d50fd08dac7f9d7fb189b50085347368decda32d0ca69cfb8",
                "702f89f4403e823582273b4be8625c67a0d19945ce0ba24d13366226295f9980"]),
    "ulysses": dict(
        ebook=4300, title="Ulysses", author="James Joyce",
        credits='EBook produced by Col Choat.',
        language="English", revision="2025-11-27",
        bytes=1586344, sha256="e03094626f9528cf3fc287a49d6edbdbf47cd40483cb13ceb301e74e15ebbf9e",
        start=833, end=1567450, body="6344413f13c9a22ab2abd058976a4e71b48f1ec1399af29d04f7405a87a11ac6",
        license="9e9d0eab8a12e86ed320a3bd9ae5a40995021046f31818a12450da8a11a78537",
        splits=["18d2f94fce89315e96740024c7584541cd4ea2334cb685655f4ea0b5e61cdd9c",
                "5deabeff451bcaa995432c55f94cd0a6a1bdd6e2d719707678c046e1daeba26a",
                "bb7c8e0ef583b6d963639676d65632dc5de15f4b8ebaedd4fdbc88d9800e120d"]),
    "germinal": dict(
        ebook=5711, title="Germinal", author="Émile Zola",
        credits='This eBook was produced by Carlo Traverso',
        language="French", revision="2020-12-29",
        bytes=1076977, sha256="7bbd0d116a119b0626b88d7f8e7e5196831e348395249df6d0ec61abc30e583b",
        start=847, end=1058082, body="402f4ee6e881f0b4aee9bdc7fd2fa0b95b7cfec3518640e27bef6f55862d2875",
        license="f79ed6a7585ae23df16f2b43c86c050f64453e8f6b3ea7eb90dbbfb09a136906",
        splits=["6ae5d9cd36e1e25ff94dd8f7fa14fd509a409790bb559aa538a97dd85dbd9061",
                "14a3162a79eb963823c9c90ed7f22db339b66bde9458d093448e9bd0605750d8",
                "67720f2f826ee5baff8a089e0dd96d2477852254230864eb0ed100090a449b67"]),
    "honglou": dict(
        ebook=24264, title="紅樓夢", author="Xueqin Cao",
        credits='Wei-yi Kao',
        language="Chinese", revision="2021-12-22",
        bytes=2663455, sha256="ff1526996bf4b81807651921a85e5c1c0f1d1d123c9fa4553057ba6a3ec72011",
        start=826, end=2644559, body="6ee95ab90fe3b28386d6e17e9f81da7c7367dfa82a2088144466d635ee737523",
        license="f36cb702be6f79d2eb02fb0703a21fbde0e291a87c326a607405528362e6de23",
        splits=["1981ffcb8b8d861c9da5a68b4fb20ffcd3459b2bf88cdca0f3853a2c8e92086a",
                "627ea422cec377e86d554800482835859ff4561714c6ebe6b4f126a20fc40596",
                "c2eef040a4b921427163b8b502c70561c7ae96aa4af1c23633ce3175f71a275c"]),
    "sposi": dict(
        ebook=45334, title="I promessi sposi.", author="Alessandro Manzoni",
        credits='Produced by Giovanni Fini and the Online Distributed Proofreading Team at http://www.pgdp.net (This file was produced from images generously made available by The Internet Archive/Canadian Libraries)',
        language="Italian", revision="2024-10-24",
        bytes=1472619, sha256="52b68a6f19094ef58c048e6a069beef27836adc71d722558491c9746736cc951",
        start=1104, end=1453656, body="598529a04dcb146ef3e06e7a4b0c2d9ef31d8540b6599fa62fe92691e23740fb",
        license="295acd84348c9bc54ea4d8cd962f07b9666872df80932c5f176e61cf44f5d873",
        splits=["0a8442ac69303f8990504d35ce63f7c1094923b39136707dd799cd47a43623c6",
                "590fee59996955f5fe2a25a2467aff94c1e02d36e17baee6478ba004e776c285",
                "a870df6e981d0f6bc2ddecc2bdb1a350fd859ffcad08a4b741de995b144f08ba"]),
    "kant": dict(
        ebook=6342, title="Kritik der reinen Vernunft", author="Immanuel Kant",
        credits='This text has been derived from HTML files at "Projekt Gutenberg DE", prepared by Gerd Bouillon',
        language="German", revision="2020-12-29",
        bytes=1278432, sha256="06f5eabded1db9add2628aa20166a621547188f08aa9814c9f3804c4f6c91204",
        start=960, end=1259519, body="523b7565b3936d3d31683a3300c8eb9ab7a9db34755e9ff771fd120e183a44d2",
        license="0e19adad23d1e608265ed9d278b70fb5e97f6fde3ef136e1c73a26a3a15ef28c",
        splits=["36f128d993c62e8cf98bc2e6377de1040730d63fca2f077e11ba8316d6607f24",
                "06ab6f24cad846e927a8fcb6122c0f4db2d58c5e3f00ade833270a05fea2cfd0",
                "b2bdcdafe14c05f3c489d0d2d2cdacbccaf1211ed1bf742f1f0947bac254a4f7"]),
    "federalist": dict(
        ebook=1404, title="The Federalist Papers", author="Alexander Hamilton, John Jay and James Madison",
        credits='The Constitution Society, Anonymous Volunteers and David Widger',
        language="English", revision="2024-10-29",
        bytes=1186849, sha256="0b92fadc9d7afd767eefd27805a20e44417ff26d1fb2f964229f39dcc7b2a65d",
        start=957, end=1167941, body="2c9095d7faad0767cea5952ea3822deafa2241bd72e0f0f97b48433b7823773b",
        license="df7a8ed80c7611f7431b047cadccf1d928553272552db6a4b42fb6032c9c5d39",
        splits=["b0513234da2c8ef0c38361c2b0c1b6c0e46be12bfa1fcaa0862cbddaf2658465",
                "05af8f2b33b48710e9aa6c61962d786a57f7c018ad00f1cd365e5ec53ab7c34b",
                "2b97440d0fdbe690bebcea21188cec3cee14c9b2a938bf9d30881e7ec5b81b7b"]),
    "maias": dict(
        ebook=40409, title="Os Maias: episodios da vida romantica", author="Eça de Queirós",
        credits='Produced by Rita Farinha, Alberto Manuel Brandão Simões, Graça Horta and the Online Distributed Proofreading Team at http://www.pgdp.net (This file was produced from images generously made available by National Library of Portugal (Biblioteca Nacional de Portugal) and Biblioteca Dulce Ferrão -- Biblioteca-Museu República e Resistência.)',
        language="Portuguese", revision="2024-10-23",
        bytes=1360239, sha256="843d9f5f2fdf6fb855338ad98dcfec535dd5426c26de9cf83ef9252696f71d72",
        start=1295, end=1341315, body="a5523e2adf940afbb19f32b2b98de288d860f4e5730b3c978c4983b4eef0815e",
        license="d4bdd0f84a9e7d493c2709d29825c32e4fdb492afa8f5f185dd41be4765bc1a0",
        splits=["3d62ca1b5aef0baaaca7263d66635d7eb8a6caae9a72ae8e98d2e1f0a92af4a9",
                "8c5fa7c084f3da983bda1c308329140e377071cae752fea81cc46b0617ba3640",
                "e3b872f6ddc3f5e4b6f4eb295a3ff74955638520f720de551222a51ddf50f2a1"]),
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
            SPLITS, cuts[:-1], cuts[1:], s["splits"], (800_000, 100_000, 100_000), strict=True):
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
