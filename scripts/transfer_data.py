"""Pinned byte corpora for transfer studies; the training API never opens test text.

Prepare: python -m scripts.transfer_data [--root DIR] [--source-dir DIR]
Audit:   python -m scripts.transfer_data --verify-only [--root DIR]
An offline source directory contains shakespeare.txt and prose.txt, untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.request import Request, urlopen

import numpy as np

DEFAULT_ROOT = Path("data/transfer-text-20261227")
SPLITS = ("train", "validation", "test")
SOURCES = {
    "shakespeare": {
        "title": "Tiny Shakespeare: subset of William Shakespeare's works",
        "author": "William Shakespeare",
        "provider": "Andrej Karpathy / char-rnn",
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "attribution_url": "https://github.com/karpathy/char-rnn#data",
        "rights_url": "https://www.gutenberg.org/ebooks/100",
        "rights": "Underlying Shakespeare works are public domain in the USA. The linked Gutenberg record corroborates the original work's status; it is not the source of these exact curated bytes. No license for char-rnn code is inferred.",
        "bytes": 1115394,
        "sha256": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        "body_start": 0, "body_end": 1115394,
        "body_sha256": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        "split_sha256": [
            "8564bb90b6305620187b212d62ee40694e1b3639401878b3fdc4ec395016ec4a",
            "ef3b6eb3897a96dde32bc0b42686ea22f84dbf93746e611936b431d2a9524fac",
            "c54f3753a4e6e3c3d1759212815a7caf826e68a33021b25312984400bed40a1f",
        ],
    },
    "prose": {
        "title": "Pride and Prejudice, Project Gutenberg eBook 1342",
        "author": "Jane Austen",
        "provider": "Project Gutenberg; Chuck Greif and the Online Distributed Proofreading Team",
        "url": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "attribution_url": "https://www.gutenberg.org/ebooks/1342",
        "rights_url": "https://www.gutenberg.org/ebooks/1342",
        "rights": "Project Gutenberg lists this edition as public domain in the USA. The unchanged source and its full Project Gutenberg license are retained. Redistribution of the Gutenberg-branded source follows that license; no worldwide copyright claim is made.",
        "bytes": 772479,
        "sha256": "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883",
        "body_start": 1025, "body_end": 753514,
        "body_sha256": "e06f19f896ef08376d6a1a45c224b5b102092137309823091a13c3a3d5767a7f",
        "split_sha256": [
            "b3e934450c41892103f24854d76ec9b30be7b6ee78ee15f71c898c14d356b79a",
            "d704b2bdac6a91067a340d3fee20bf58a472d6529124fe7fda1131a09b48e875",
            "876301446fa0e6c0c4f6dc67786ba83446ab9529bc1ebbc0ff735c7724e7057a",
        ],
        "license_sha256": "4603106bca4550cf127ff53f0f14cb29b4c3d1d8e746b175fe275a19257bde17",
    },
}


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def _spec(dataset):
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset: {dataset!r}; choose {sorted(SOURCES)}")
    return SOURCES[dataset]


def _attribution(dataset):
    s = _spec(dataset)
    return (f"{s['title']}\nAuthor: {s['author']}\nProvider: {s['provider']}\n"
            f"Downloaded text: {s['url']}\nAttribution: {s['attribution_url']}\n"
            f"Rights reference: {s['rights_url']}\n{s['rights']}\n"
            "source.txt is unchanged. Derived splits are ordered byte slices; "
            "no Unicode, newline or whitespace normalization was applied.\n").encode()


def expected_manifest(dataset):
    """All content identities and boundaries are code-pinned, not trusted from disk."""
    s = _spec(dataset)
    start, end = s["body_start"], s["body_end"]
    n = end - start
    cuts = [start, start + 8*n//10, start + 9*n//10, end]
    files = {"source.txt": {"bytes": s["bytes"], "sha256": s["sha256"]}}
    for i, split in enumerate(SPLITS):
        size = cuts[i+1] - cuts[i]
        if size <= 2048:
            raise ValueError("Every split must exceed 2048 bytes")
        files[f"{split}.txt"] = {"bytes": size, "sha256": s["split_sha256"][i],
                                "source_start": cuts[i], "source_end": cuts[i+1]}
    attribution = _attribution(dataset)
    files["ATTRIBUTION.txt"] = {"bytes": len(attribution), "sha256": sha256(attribution)}
    if "license_sha256" in s:
        files["LICENSE.txt"] = {"bytes": s["bytes"]-end, "sha256": s["license_sha256"]}
    return {
        "schema": "td-transfer-byte-corpus-v1", "dataset": dataset,
        "source": {k: s[k] for k in ("title", "author", "provider", "url", "attribution_url", "rights_url", "rights", "bytes", "sha256")},
        "selection": {"source_start": start, "source_end": end,
                      "sha256": s["body_sha256"],
                      "rule": "entire source" if start == 0 else "strictly between Gutenberg START and END marker lines; marker text excluded"},
        "tokenization": {"unit": "byte", "vocabulary_size": 256, "dtype": "int64", "normalization": "none"},
        "split_rule": "ordered contiguous 80/10/10; cuts floor(8*n/10), floor(9*n/10); half-open source byte offsets",
        "leakage_boundary": "source positions disjoint; batches must remain within each split; natural repeated phrases are not deduplicated",
        "test_policy": "reserved; load_data never reads source.txt or test.txt and never returns test tokens",
        "files": files,
    }


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_file(path, expected):
    if path.is_symlink():
        raise ValueError(f"Symlink forbidden: {path.name}")
    blob = path.read_bytes()
    if len(blob) != expected["bytes"] or sha256(blob) != expected["sha256"]:
        raise ValueError(f"Pinned bytes mismatch: {path.name}")
    return blob


def _read_manifest(dataset, directory):
    path = directory/"manifest.json"
    if path.is_symlink():
        raise ValueError("Symlink manifest forbidden")
    blob = path.read_bytes()
    manifest = json.loads(blob, object_pairs_hook=_unique_object)
    if manifest != expected_manifest(dataset):
        raise ValueError("Manifest differs from pinned source/split contract")
    return manifest, sha256(blob)


def load_data(dataset, root=DEFAULT_ROOT):
    """Return only verified train/validation int64 byte arrays and provenance."""
    _spec(dataset)
    directory = Path(root)/dataset
    manifest, manifest_hash = _read_manifest(dataset, directory)
    arrays = {}
    metadata = {"dataset": dataset, "manifest_sha256": manifest_hash,
                "source_sha256": manifest["source"]["sha256"], "unit": "byte"}
    for split in ("train", "validation"):
        path = directory/f"{split}.txt"
        expected = manifest["files"][path.name]
        blob = _read_file(path, expected)
        arrays[split] = np.frombuffer(blob, dtype=np.uint8).astype(np.int64)
        metadata[split] = {**expected, "path": str(path.resolve())}
    return arrays, metadata


def audit_dataset(dataset, root=DEFAULT_ROOT):
    """Explicit ingestion audit of all files; never used by the training loader."""
    directory = Path(root)/dataset
    manifest, manifest_hash = _read_manifest(dataset, directory)
    blobs = {name: _read_file(directory/name, info) for name, info in manifest["files"].items()}
    source = blobs["source.txt"]
    for split in SPLITS:
        info = manifest["files"][f"{split}.txt"]
        if blobs[f"{split}.txt"] != source[info["source_start"]:info["source_end"]]:
            raise ValueError("Split is not its pinned source slice")
    body = b"".join(blobs[f"{split}.txt"] for split in SPLITS)
    if sha256(body) != manifest["selection"]["sha256"]:
        raise ValueError("Split concatenation differs from selected source body")
    return {"dataset": dataset, "status": "passed", "manifest_sha256": manifest_hash,
            "source_sha256": sha256(source), "split_bytes": {s: len(blobs[f"{s}.txt"]) for s in SPLITS}}


def _download(url):
    # System curl uses the host certificate store on macOS; never disable TLS checks.
    if shutil.which("curl"):
        return subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                               "--proto", "=https", "--proto-redir", "=https", "--max-time", "60", url],
                              check=True, capture_output=True).stdout
    with urlopen(Request(url, headers={"User-Agent": "TD-Model-research-data/1.0"}), timeout=60) as response:
        return response.read(10_000_001)


def prepare_dataset(dataset, root=DEFAULT_ROOT, source_bytes=None):
    """Preserve existing output; changed downloads fail before any dataset write."""
    s = _spec(dataset)
    directory = Path(root)/dataset
    if directory.exists():
        if source_bytes is not None and sha256(source_bytes) != s["sha256"]:
            raise ValueError("Pinned source mismatch")
        return audit_dataset(dataset, root)
    raw = _download(s["url"]) if source_bytes is None else source_bytes
    if len(raw) != s["bytes"] or sha256(raw) != s["sha256"]:
        raise ValueError("Pinned source mismatch; preserve changed source separately, do not update pins silently")
    manifest = expected_manifest(dataset)
    payloads = {"source.txt": raw, "ATTRIBUTION.txt": _attribution(dataset)}
    for split in SPLITS:
        info = manifest["files"][f"{split}.txt"]
        payloads[f"{split}.txt"] = raw[info["source_start"]:info["source_end"]]
    if "license_sha256" in s:
        payloads["LICENSE.txt"] = raw[s["body_end"]:]
    for name, blob in payloads.items():
        info = manifest["files"][name]
        if len(blob) != info["bytes"] or sha256(blob) != info["sha256"]:
            raise ValueError(f"Derived content mismatch: {name}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()  # Exclusive: incomplete directories remain inspectable, never overwritten.
    for name, blob in {**payloads, "manifest.json": _json_bytes(manifest)}.items():
        with (directory/name).open("xb") as stream:
            stream.write(blob)
    return audit_dataset(dataset, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source-dir", type=Path, help="offline untouched DATASET.txt downloads")
    parser.add_argument("--dataset", choices=sorted(SOURCES), action="append")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    results = []
    for dataset in args.dataset or SOURCES:
        if args.verify_only:
            results.append(audit_dataset(dataset, args.root))
        else:
            raw = (args.source_dir/f"{dataset}.txt").read_bytes() if args.source_dir else None
            results.append(prepare_dataset(dataset, args.root, raw))
    print(json.dumps({"datasets": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
