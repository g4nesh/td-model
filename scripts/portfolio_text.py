"""Frozen text for four-corpus rate selection. Only training and validation enter load_data.

Run python -m scripts.portfolio_text [--source-dir DIR] or use --verify-only.
The offline inputs are monte.txt, david.txt, darwin.txt and Python-3.12.8.tar.xz.
The prepared code corpus retains the full selected modules as bytes and the distribution
license. No CPython module is executed.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

import numpy as np

from scripts.transfer_data import SPLITS, _download, _json_bytes, _read_file, sha256

DEFAULT_ROOT = Path("data/portfolio-text-20261227")
PYTHON = "Python-3.12.8"
ARCHIVE_HASH = "c909157bb25ec114e5869124cc2a9c4a4d4c1e957ca4ff553f1edc692101154e"
ARCHIVE_BYTES = 20_489_808
MODULES = ("_collections_abc", "_pydatetime", "argparse", "ast", "configparser", "dataclasses",
           "difflib", "enum", "fractions", "functools", "ipaddress", "pathlib", "statistics",
           "threading", "inspect", "typing")
MODULE_BYTES = (32089, 92204, 101155, 64260, 53789, 62085, 83308, 81438, 38147, 37888, 79124,
                51052, 50227, 60199, 126915, 118744)
SOURCES = {
    "monte": dict(
        ebook=1184, title="The Count of Monte Cristo", author="Alexandre Dumas and Auguste Maquet",
        credits="Anonymous Project Gutenberg Volunteers, Dan Muller and David Widger",
        bytes=2785469, sha256="99245b8f3f6b637a3670d37305bb1ba52003f05797b6638571562999fd623f9c",
        start=956, end=2766557, body="511ba089a412fa631bbc4618d07d14fb824bc11a439cf838195d26cf90077c91",
        license="d2eba454e749a9afc57227f06a6edcd5732cdc45f8e8537ad17541efd63fb485",
        splits=["ef1ad46a3c6911ecfe37875c630aea0ead27e63ac60c7493179850db1910b6d1",
                "76d96f26a97b61a3bda234ed11fc4efddf9ce262fdbfb492ba8d2bac8c09c598",
                "c6ddd2c3137fea6f5beb94d797697caf81121797754faf4c4402fc37e0eb8d1c"]),
    "david": dict(
        ebook=766, title="David Copperfield", author="Charles Dickens",
        credits="Jo Churcher and David Widger",
        bytes=2033321, sha256="51650d348820a64ca4d4233da035f804819d2231801b59373db4e1279a1985e0",
        start=906, end=2014417, body="fa9a0ccfd2d31c69f47f22ff47224f65170591e36dfc3c61c5a7e114bfd5eded",
        license="00a0f98485210f452e89938e8f49f5bae2e96667b59b5adde64b4d2c9a780b2e",
        splits=["01f7c91b040dc7bcca8e4784449261d5c1e69bb62272851d9196698edd86557a",
                "e87e37fbf326f5f629513e6f1064234d83134bcaba06dee12c5777803f109594",
                "a79fc8b246080f5185bb7ad8e17d129d439c6fc1efbce57fad5823c06ddc1308"]),
    "darwin": dict(
        ebook=1228, title="On the Origin of Species By Means of Natural Selection", author="Charles Darwin",
        credits="Sue Asscher and David Widger",
        bytes=970611, sha256="362142cb7c6f90850477520cfe2a62fe423ae92ea8eb6d9cd8b30ddb39de60b9",
        start=976, end=951670, body="2b6263e62f9f015dba423eeea0197dc995d15441e50e9ef25364a960e851ebaa",
        license="9f6bf91b810e58e8651c837578b1b4b5e885eabe1f1d52d5350e8bf0c99982d1",
        splits=["7caf46cd0f6d87c1525a671308f2338a4fe6cb322827beb0275b92e1f1f5bbe1",
                "cff53f96a61836f49510bd1a9a0b1c57e08533c052b5fd5ef103c513799d430a",
                "86740a161fc6e27b12b944f2ca88888dea5c27273b8f0785a24e0ed6be8252f7"]),
    "python": dict(
        title="CPython 3.12.8 standard library", author="Python Software Foundation and contributors",
        credits="The authors of the CPython modules listed in manifest.json",
        bytes=1132624, sha256="2f7f2cb59c6b549d7d3d71acb7ccf0293dbf991a7c9eeae895330cc83c33dede",
        start=0, end=1132624, body="2f7f2cb59c6b549d7d3d71acb7ccf0293dbf991a7c9eeae895330cc83c33dede",
        license="3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf",
        splits=["682030c4f9f9ca4b59622a565c90a99201325f65f5adfcaed4e52508805cb3b8",
                "815b8852e025d41e51392988294d7d35797b2ddf9f8dd84655c842db58c1d1a4",
                "be40a34a6fdb72a801c14bafaa2ac006c30b32f94e2ef4f6daafa0b658d93571"]),
}
CORPORA = tuple(SOURCES)
TITLES = {k: s["title"] for k, s in SOURCES.items()}


def _source(dataset):
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    s = SOURCES[dataset]
    source = {k: s[k] for k in ("title", "author", "credits", "bytes", "sha256")}
    if dataset == "python":
        offset = 0
        modules = []
        for i, (module, length) in enumerate(zip(MODULES, MODULE_BYTES, strict=True)):
            split = "train" if i < len(MODULES)-2 else SPLITS[i-len(MODULES)]
            modules.append(dict(path=f"{PYTHON}/Lib/{module}.py", source_start=offset,
                                source_end=offset+length, split=split))
            offset += length
        if len(set(MODULES)) != len(MODULES) or offset != s["bytes"]:
            raise ValueError("Invalid CPython module table")
        return dict(source, provider="Python Software Foundation", language="Python",
                    url=f"https://www.python.org/ftp/python/3.12.8/{PYTHON}.tar.xz",
                    attribution_url="https://www.python.org/downloads/release/python-3128/",
                    rights_url="https://docs.python.org/3.12/license.html",
                    rights="PSF License Version 2 and notices in LICENSE.txt. Selected whole modules "
                           "concatenated unchanged in the order recorded in manifest.json.",
                    modules=modules, archive_sha256=ARCHIVE_HASH, archive_bytes=ARCHIVE_BYTES)
    number = s["ebook"]
    page = f"https://www.gutenberg.org/ebooks/{number}"
    return dict(source, provider="Project Gutenberg", language="English", ebook=number,
                url=f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt",
                attribution_url=page, rights_url=page,
                rights="Project Gutenberg lists this edition as public domain in the USA. "
                       "The unchanged source and full terms are retained. Splits exclude the header "
                       "and footer. Follow the terms in LICENSE.txt for redistribution.")


def _attribution(source):
    return ("{title}\nAuthor: {author}\nProvider: {provider}\nCredits: {credits}\n"
            "Release: {attribution_url}\nDownload: {url}\nRights: {rights_url}\n"
            "{rights}\n".format(**source)).encode()


def expected_manifest(dataset):
    source = _source(dataset)
    s = SOURCES[dataset]
    start, end = s["start"], s["end"]
    n = end-start
    if dataset == "python":
        cuts = [start, *(m["source_start"] for m in source["modules"][-2:]), end]
        terms_size = 13936
        rule = "Complete modules, ending with inspect.py for validation and typing.py for test"
    else:
        cuts = [start, start+8*n//10, start+9*n//10, end]
        terms_size = s["bytes"]-end
        rule = "Body between START and END marker texts including line endings, floor 80% and 90% cuts"
    attribution = _attribution(source)
    files = {"source.txt": dict(bytes=s["bytes"], sha256=s["sha256"]),
             "LICENSE.txt": dict(bytes=terms_size, sha256=s["license"]),
             "ATTRIBUTION.txt": dict(bytes=len(attribution), sha256=sha256(attribution))}
    for split, left, right, digest, minimum in zip(
            SPLITS, cuts[:-1], cuts[1:], s["splits"], (524288, 90000, 90000), strict=True):
        if not 0 <= left < right <= s["bytes"] or right-left < minimum:
            raise ValueError("Invalid source offsets or insufficient corpus length")
        files[split+".txt"] = dict(source_start=left, source_end=right, bytes=right-left, sha256=digest)
    return dict(schema="td-portfolio-byte-corpus-v1", dataset=dataset, source=source, files=files,
                selection=dict(source_start=start, source_end=end, bytes=n, sha256=s["body"]),
                tokenization=dict(unit="byte", vocabulary_size=256, dtype="int64", normalization="none"),
                split_rule=rule, leakage_boundary="Half-open disjoint positions. Natural repetitions retained.",
                test_policy="Reserved for a separate locked evaluation. No trainer reads test.txt.")


def _manifest(dataset, root):
    value = expected_manifest(dataset)
    directory = Path(root)/dataset
    path = directory/"manifest.json"
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("Dataset or manifest symlink forbidden")
    blob = path.read_bytes()
    if blob != _json_bytes(value):
        raise ValueError("Manifest differs from pinned corpus contract")
    return directory, value, sha256(blob)


def _array(directory, manifest, split):
    name = split+".txt"
    blob = _read_file(directory/name, manifest["files"][name])
    return np.frombuffer(blob, dtype=np.uint8).astype(np.int64)


def load_data(dataset, root=DEFAULT_ROOT):
    directory, manifest, digest = _manifest(dataset, root)
    arrays = {}
    meta = dict(dataset=dataset, manifest_sha256=digest, source_sha256=manifest["source"]["sha256"], unit="byte")
    for split in ("train", "validation"):
        arrays[split] = _array(directory, manifest, split)
        path = directory/(split+".txt")
        meta[split] = dict(manifest["files"][path.name], path=str(path.resolve()))
    return arrays, meta


def load_test(dataset, root=DEFAULT_ROOT):
    """Separate audit-only access after freezing decisions."""
    directory, manifest, _ = _manifest(dataset, root)
    return _array(directory, manifest, "test")


def load_subset(row, root=DEFAULT_ROOT):
    size = row["train_bytes"]
    arrays, meta = load_data(row["dataset"], root)
    parent = meta["train"]
    if type(size) is not int or not 8192 <= size <= parent["bytes"]:
        raise ValueError("train_bytes must be an integer between 8192 and the train split length")
    arrays["train"] = arrays["train"][:size].copy()
    meta["train"] = dict(parent, bytes=size, source_end=parent["source_start"]+size,
                         sha256=sha256(arrays["train"].astype(np.uint8).tobytes()),
                         parent_sha256=parent["sha256"], parent_bytes=parent["bytes"],
                         parent_source_end=parent["source_end"],
                         selection="first train_bytes bytes of the original train file; path is the parent file")
    return arrays, meta


def audit_dataset(dataset, root=DEFAULT_ROOT):
    """Check the original source, license and all three position ranges, including reserved bytes."""
    directory, manifest, digest = _manifest(dataset, root)
    blobs = {name: _read_file(directory/name, info) for name, info in manifest["files"].items()}
    raw = blobs["source.txt"]
    for split in SPLITS:
        info = manifest["files"][split+".txt"]
        if blobs[split+".txt"] != raw[info["source_start"]:info["source_end"]]:
            raise ValueError("Split differs from declared source range")
    body = b"".join(blobs[s+".txt"] for s in SPLITS)
    if sha256(body) != manifest["selection"]["sha256"]:
        raise ValueError("Reassembled corpus differs from pinned body")
    return dict(dataset=dataset, status="passed", manifest_sha256=digest, source_sha256=sha256(raw),
                body_bytes=len(body), split_bytes={s: len(blobs[s+".txt"]) for s in SPLITS})


def _code(download, source):
    if len(download) != source["archive_bytes"] or sha256(download) != source["archive_sha256"]:
        raise ValueError("Pinned CPython release mismatch")
    # Read only allowlisted regular files from the verified archive, never extract or run them.
    with tarfile.open(fileobj=io.BytesIO(download), mode="r:xz") as tar:
        def member(name):
            info = tar.getmember(name)
            if not info.isfile():
                raise ValueError("Expected regular archive member")
            return tar.extractfile(info).read()

        modules = []
        for entry in source["modules"]:
            blob = member(entry["path"])
            if len(blob) != entry["source_end"]-entry["source_start"]:
                raise ValueError("Module size mismatch")
            modules.append(blob)
        return b"".join(modules), member(PYTHON+"/LICENSE")


def prepare_dataset(dataset, root=DEFAULT_ROOT, source_bytes=None):
    """Create once, then audit on subsequent calls. source_bytes is the original upstream download."""
    manifest = expected_manifest(dataset)
    source = manifest["source"]
    directory = Path(root)/dataset
    if directory.exists() and source_bytes is None:
        return audit_dataset(dataset, root)
    if source_bytes is None:
        if dataset == "python" and not shutil.which("curl"):
            with urlopen(source["url"], timeout=90) as response:
                source_bytes = response.read(ARCHIVE_BYTES+1)
        else:
            source_bytes = _download(source["url"])
    if dataset == "python":
        raw, license_text = _code(source_bytes, source)
    else:
        raw, license_text = source_bytes, source_bytes[manifest["selection"]["source_end"]:]
    if sha256(raw) != source["sha256"]:
        raise ValueError("Pinned source mismatch")
    if directory.exists():
        return audit_dataset(dataset, root)
    payload = {"source.txt": raw, "LICENSE.txt": license_text, "ATTRIBUTION.txt": _attribution(source)}
    for split in SPLITS:
        info = manifest["files"][split+".txt"]
        payload[split+".txt"] = raw[info["source_start"]:info["source_end"]]
    for name, blob in payload.items():
        info = manifest["files"][name]
        if len(blob) != info["bytes"] or sha256(blob) != info["sha256"]:
            raise ValueError(f"Derived file mismatch: {name}")
    directory.mkdir(parents=True)
    for name, blob in {**payload, "manifest.json": _json_bytes(manifest)}.items():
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
    receipts = []
    for dataset in args.dataset or CORPORA:
        if args.verify_only:
            receipts.append(audit_dataset(dataset, args.root))
        else:
            name = PYTHON+".tar.xz" if dataset == "python" else dataset+".txt"
            blob = (args.source_dir/name).read_bytes() if args.source_dir else None
            receipts.append(prepare_dataset(dataset, args.root, blob))
    print(json.dumps({"datasets": receipts}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
