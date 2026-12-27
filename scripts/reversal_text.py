"""Hash-pinned Gutenberg novels for the reversal study; trainers never open test/source text.

Prepare: python -m scripts.reversal_text [--source-dir DIR] [--root DIR]
Audit:   python -m scripts.reversal_text --verify-only [--root DIR]
Offline source directories contain unchanged moby.txt and middle.txt downloads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.transfer_data import SPLITS, _download, _json_bytes, _read_file, _unique_object, sha256

DEFAULT_ROOT = Path("data/reversal-text-20261227")
MIN_TRAIN_BYTES, MAX_TRAIN_BYTES = 65_536, 524_288
SOURCES = {
    "moby": {
        "ebook": 2701, "title": "Moby Dick; Or, The Whale", "author": "Herman Melville",
        "credits": "Daniel Lazarus, Jonesey, and David Widger",
        "bytes": 1276315,
        "sha256": "b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d",
        "body_start": 899, "body_end": 1257404,
        "body_sha256": "f2fad5bf8c857d42b9d5515e75bd75fce60320a9c0fbbdd12ace1f0fbcde36dc",
        "split_sha256": [
            "ee3d81e1ed2975cce69f0a66987c8fc532066a3926d111bed99b079251ae7af3",
            "6602072714af6d928cf01210fc9f6cd376900b9c96824e3cb7b750c10db61b3b",
            "f2a5ee912811e734d44dfcde2eef3ac4ffcc55318813675ca572b79dc460cdf6",
        ],
        "license_sha256": "3107ee68ca540b97f65ef6c4b5e95de4f4da78a83ff4caf2260beb4c68a6992e",
    },
    "middle": {
        "ebook": 145, "title": "Middlemarch", "author": "George Eliot",
        "credits": "No additional credits listed in the source header",
        "bytes": 1865684,
        "sha256": "dc2e0107e6ae07e8e33da934b2ec4e8e600826a2e0cd48df265119cd02e5fb50",
        "body_start": 800, "body_end": 1846786,
        "body_sha256": "9ec53782aaa19109bdb060370ec01e0309d631c0472b647f472a39942eb00647",
        "split_sha256": [
            "cf33ffdbb8ae2b0c2998ddf3854c8b31fcff092df5243ab340828c1c7fe8f173",
            "f15124afdb4146b71ce75828d4e0d2a426a4759e9949cd0bbe9b361a692df85f",
            "43c722eea1e1fdf2dc297d8dc434bd88a59da386c17746d28f1341e43139848b",
        ],
        "license_sha256": "8a9cda432af1af1b827e07cb65805cb0cec6f53688f2162643375394ff713cd4",
    },
}
CORPORA = tuple(SOURCES)
TITLES = {dataset: spec["title"] for dataset, spec in SOURCES.items()}
RIGHTS = ("Project Gutenberg lists this English edition as public domain in the USA. "
          "The original download and full Gutenberg terms are retained. Redistribution "
          "of the Gutenberg-branded source follows those terms; no worldwide copyright claim is made.")


def _spec(dataset):
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset: {dataset!r}; choose {sorted(SOURCES)}")
    return SOURCES[dataset]


def _urls(spec):
    number = spec["ebook"]
    return f"https://www.gutenberg.org/ebooks/{number}", f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"


def _attribution(dataset):
    s = _spec(dataset)
    page, raw = _urls(s)
    return (f"{s['title']}\nAuthor: {s['author']}\n"
            f"Provider: Project Gutenberg\nCredits: {s['credits']}\nSource and rights: {page}\n"
            f"Unchanged download: {raw}\n{RIGHTS}\n"
            "source.txt is unchanged; LICENSE.txt retains the full source footer. "
            "Model splits exclude the Gutenberg header/footer and preserve every selected byte, "
            "including Unicode, line endings, front matter and internal formatting.\n").encode("utf-8")


def expected_manifest(dataset):
    s = _spec(dataset)
    start, end = s["body_start"], s["body_end"]
    n = end-start
    if not 0 <= start < end < s["bytes"]:
        raise ValueError("Invalid body offsets")
    cuts = [start, start+8*n//10, start+9*n//10, end]
    if any(b-a < minimum for a, b, minimum in zip(cuts, cuts[1:], (MAX_TRAIN_BYTES, 90_000, 90_000))):
        raise ValueError("Corpus too short for the required train/validation/test splits")
    files = {"source.txt": {"bytes": s["bytes"], "sha256": s["sha256"]},
             "LICENSE.txt": {"bytes": s["bytes"]-end, "sha256": s["license_sha256"]}}
    attribution = _attribution(dataset)
    files["ATTRIBUTION.txt"] = {"bytes": len(attribution), "sha256": sha256(attribution)}
    for index, split in enumerate(SPLITS):
        files[split+".txt"] = {"source_start": cuts[index], "source_end": cuts[index+1],
                               "bytes": cuts[index+1]-cuts[index], "sha256": s["split_sha256"][index]}
    page, url = _urls(s)
    return {
        "schema": "td-reversal-byte-corpus-v1", "dataset": dataset,
        "source": {**{key: s[key] for key in ("ebook", "title", "author", "credits", "bytes", "sha256")},
                   "provider": "Project Gutenberg", "language": "English", "url": url,
                   "attribution_url": page, "rights_url": page, "rights": RIGHTS},
        "selection": {"source_start": start, "source_end": end, "bytes": n, "sha256": s["body_sha256"],
                      "rule": "bytes after START marker text and before END marker text; intervening line endings retained"},
        "tokenization": {"unit": "byte", "vocabulary_size": 256, "dtype": "int64", "normalization": "none"},
        "split_rule": "contiguous ordered 80/10/10; floor(8*n/10), floor(9*n/10); half-open source byte offsets",
        "leakage_boundary": "No source positions overlap; batches must remain inside each split. Natural repeated text is not deduplicated.",
        "test_policy": "reserved; trainer load_data opens only manifest.json, train.txt and validation.txt",
        "files": files,
    }


def _manifest(dataset, root):
    _spec(dataset)
    directory = Path(root)/dataset
    if directory.is_symlink() or (directory/"manifest.json").is_symlink():
        raise ValueError("Dataset or manifest symlink forbidden")
    blob = (directory/"manifest.json").read_bytes()
    value = json.loads(blob, object_pairs_hook=_unique_object)
    if blob != _json_bytes(expected_manifest(dataset)):
        raise ValueError("Manifest differs from pinned corpus contract")
    return directory, value, sha256(blob)


def load_data(dataset, root=DEFAULT_ROOT):
    """Offline train/validation-only int64 arrays, never source/test file reads."""
    directory, manifest, digest = _manifest(dataset, root)
    arrays = {}
    metadata = {"dataset": dataset, "manifest_sha256": digest,
                "source_sha256": manifest["source"]["sha256"], "unit": "byte"}
    for split in ("train", "validation"):
        path = directory/(split+".txt")
        info = manifest["files"][path.name]
        arrays[split] = np.frombuffer(_read_file(path, info), dtype=np.uint8).astype(np.int64)
        metadata[split] = {**info, "path": str(path.resolve())}
    return arrays, metadata


def load_subset(row, root=DEFAULT_ROOT):
    """Read verified parent files, then restrict training to a declared prefix."""
    size = row["train_bytes"]
    if type(size) is not int or not MIN_TRAIN_BYTES <= size <= MAX_TRAIN_BYTES:
        raise ValueError("train_bytes must be an integer from 65536 through 524288")
    arrays, metadata = load_data(row["dataset"], root)
    parent = metadata["train"]
    arrays["train"] = arrays["train"][:size].copy()
    digest = sha256(arrays["train"].astype(np.uint8).tobytes())
    metadata["train"] = {
        **parent, "bytes": size, "sha256": digest, "source_end": parent["source_start"]+size,
        "parent_sha256": parent["sha256"], "parent_bytes": parent["bytes"],
        "parent_source_end": parent["source_end"],
        "selection": "first train_bytes bytes of the original train file; path is the parent file",
    }
    return arrays, metadata


def audit_dataset(dataset, root=DEFAULT_ROOT):
    """Explicit ingestion integrity check, including reserved-byte hashes."""
    directory, manifest, digest = _manifest(dataset, root)
    blobs = {name: _read_file(directory/name, info) for name, info in manifest["files"].items()}
    raw = blobs["source.txt"]
    for split in SPLITS:
        info = manifest["files"][split+".txt"]
        if blobs[split+".txt"] != raw[info["source_start"]:info["source_end"]]:
            raise ValueError("Split differs from pinned source positions")
    if sha256(b"".join(blobs[s+".txt"] for s in SPLITS)) != manifest["selection"]["sha256"]:
        raise ValueError("Split concatenation differs from selected body")
    return {"dataset": dataset, "status": "passed", "manifest_sha256": digest,
            "source_sha256": sha256(raw), "body_bytes": manifest["selection"]["bytes"],
            "split_bytes": {s: len(blobs[s+".txt"]) for s in SPLITS}}


def prepare_dataset(dataset, root=DEFAULT_ROOT, source_bytes=None):
    """Immutable preparation; changed upstream text fails rather than updating pins."""
    s = _spec(dataset)
    directory = Path(root)/dataset
    if directory.exists():
        if source_bytes is not None and sha256(source_bytes) != s["sha256"]:
            raise ValueError("Pinned source mismatch")
        return audit_dataset(dataset, root)
    raw = _download(_urls(s)[1]) if source_bytes is None else source_bytes
    if len(raw) != s["bytes"] or sha256(raw) != s["sha256"]:
        raise ValueError("Pinned source mismatch; do not silently repin changed downloads")
    manifest = expected_manifest(dataset)
    payload = {"source.txt": raw, "LICENSE.txt": raw[s["body_end"]:], "ATTRIBUTION.txt": _attribution(dataset)}
    for split in SPLITS:
        info = manifest["files"][split+".txt"]
        payload[split+".txt"] = raw[info["source_start"]:info["source_end"]]
    for name, blob in payload.items():
        info = manifest["files"][name]
        if len(blob) != info["bytes"] or sha256(blob) != info["sha256"]:
            raise ValueError(f"Derived file mismatch: {name}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()  # Exclusive. Incomplete output remains inspectable, never overwritten.
    for name, blob in {**payload, "manifest.json": _json_bytes(manifest)}.items():
        with (directory/name).open("xb") as stream:
            stream.write(blob)
    return audit_dataset(dataset, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--dataset", choices=sorted(SOURCES), action="append")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    results = []
    for dataset in args.dataset or SOURCES:
        if args.verify_only:
            results.append(audit_dataset(dataset, args.root))
        else:
            raw = (args.source_dir/(dataset+".txt")).read_bytes() if args.source_dir else None
            results.append(prepare_dataset(dataset, args.root, raw))
    print(json.dumps({"datasets": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
