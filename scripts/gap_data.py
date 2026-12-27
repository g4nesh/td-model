"""Hash-pinned large Gutenberg byte corpora; trainers never open test/source text.

Prepare: python -m scripts.gap_data [--source-dir DIR] [--root DIR]
Audit:   python -m scripts.gap_data --verify-only [--root DIR]
Offline source directories contain unchanged war.txt and lesmis.txt downloads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.transfer_data import SPLITS, _download, _json_bytes, _read_file, _unique_object, sha256

DEFAULT_ROOT = Path("data/holdout-text-20261227")
MIN_BODY_BYTES = 2_000_000
SOURCES = {
    "war": {
        "ebook": 2600, "title": "War and Peace", "author": "Leo Tolstoy",
        "translators": "Aylmer Maude and Louise Maude",
        "credits": "An Anonymous Volunteer and David Widger",
        "bytes": 3359610,
        "sha256": "2d5bb2ad5f422765e714617e21fa31bbaf8958aa79682c86fca6660fcc5d1b2b",
        "body_start": 914, "body_end": 3340710,
        "body_sha256": "64bfaa007c415936b5ddb2ee4a05dfc6412fa17d5b69e02b07df73dfc64722e2",
        "split_sha256": [
            "ed5d8fd93ce85c5515af68880cecde84511eda8888b8fcced67d038f71cd0e5d",
            "6434e49748590f84d6b7b43361d467ef49ac65bc95cc0ff88aef4033168acbf9",
            "f010121cf2795537bc84568ad2c845fd98b3a99c64a333eddba745d6cc586ac2",
        ],
        "license_sha256": "27b40b11494bdc3e095b1c9f59268be5e4b42833e4abf6245051ae4d6ad99c72",
    },
    "lesmis": {
        "ebook": 135, "title": "Les Misérables", "author": "Victor Hugo",
        "translators": "Isabel Florence Hapgood", "credits": "Judith Boss and David Widger",
        "bytes": 3369207,
        "sha256": "6cf3b9d6fc5e6f733737425267d3af296d7f99f9b9fd1d255a3ab7689a6346ab",
        "body_start": 894, "body_end": 3350305,
        "body_sha256": "06669aba910c6249101e8caba52a4f1562f07ae0ef766e445cbb16e2f4ecece2",
        "split_sha256": [
            "06f5d72eaf34e665a90c3e422eb9c4023d086d698e9fc13ae22884b30ee2ffcc",
            "a521517fc2c656dea99f436336e3cb3f7c4f424561dfe51c30a613f845497f21",
            "2620bab7d7a2495ff847655f6e37db44dda160a85f1ec6ef6ef74b0875cd2892",
        ],
        "license_sha256": "54b56119c754eae46a45a54b46a74956e73116a7acd25c44a2d1206df0361451",
    },
}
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
    return (f"{s['title']}\nAuthor: {s['author']}\nEnglish translation: {s['translators']}\n"
            f"Provider: Project Gutenberg\nCredits: {s['credits']}\nSource and rights: {page}\n"
            f"Unchanged download: {raw}\n{RIGHTS}\n"
            "source.txt is unchanged; LICENSE.txt retains the full source footer. "
            "Model splits exclude the Gutenberg header/footer and preserve every selected byte, "
            "including Unicode, line endings, front matter and internal formatting.\n").encode("utf-8")


def expected_manifest(dataset):
    s = _spec(dataset)
    start, end = s["body_start"], s["body_end"]
    n = end-start
    if n <= MIN_BODY_BYTES or not 0 <= start < end < s["bytes"]:
        raise ValueError("Selected book body must exceed 2 MB and exclude its source footer")
    cuts = [start, start+8*n//10, start+9*n//10, end]
    files = {"source.txt": {"bytes": s["bytes"], "sha256": s["sha256"]},
             "LICENSE.txt": {"bytes": s["bytes"]-end, "sha256": s["license_sha256"]}}
    attribution = _attribution(dataset)
    files["ATTRIBUTION.txt"] = {"bytes": len(attribution), "sha256": sha256(attribution)}
    for index, split in enumerate(SPLITS):
        files[split+".txt"] = {"source_start": cuts[index], "source_end": cuts[index+1],
                               "bytes": cuts[index+1]-cuts[index], "sha256": s["split_sha256"][index]}
    page, url = _urls(s)
    return {
        "schema": "td-holdout-byte-corpus-v1", "dataset": dataset,
        "source": {**{key: s[key] for key in ("ebook", "title", "author", "translators", "credits", "bytes", "sha256")},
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
    if value != expected_manifest(dataset):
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
