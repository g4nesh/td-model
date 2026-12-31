"""Two calibration works and 24 held-out works for matched averaging Transformer searches.

python -m scripts.matched_text [--source-dir DIR | --verify-only]
Stage the checked-in source catalog and each <dataset>/source.txt on the pod.
Use --verify-overlap only with the complete prior corpora restored.
"""
from __future__ import annotations

from importlib import util
import json
from pathlib import Path
import runpy

from scripts.portfolio_text import _attribution
from scripts.transfer_data import SPLITS, _json_bytes, _read_file, _unique_object, sha256

DEFAULT_ROOT = Path("data/matched-text-20261230")
TRAIN_BYTES = (60_000, 105_000, 180_000)
CATALOG = Path(__file__).resolve().parents[1]/"catalog/matched-text-20261230/sources.json"
CATALOG_SHA256 = "240e0e1289b006671dd3462cc01d4a08033885c82f5beedf7527aedf8f1b109f"


def _sources():
    raw = CATALOG.read_bytes()
    if sha256(raw) != CATALOG_SHA256:
        raise ValueError("Matched averaging catalog changed")
    items = json.loads(raw, object_pairs_hook=_unique_object)["datasets"]
    sources = {}
    for i, item in enumerate(items):
        name = item["dataset"]
        if (name in sources or item["partition"] != ("development" if i < 2 else "confirmation")
                or item["genre"] != ("fiction" if i % 2 == 0 else "nonfiction")):
            raise ValueError("Invalid matched averaging corpus order")
        selection = item["selection"]
        sources[name] = dict(
            item["source"], start=selection["source_start"], end=selection["source_end"],
            body=selection["sha256"], license=item["license_sha256"],
            splits=[item["split_files"][k]["sha256"] for k in SPLITS])
    if any(len({v[k] for v in sources.values()}) != 26 for k in ("author", "ebook", "sha256")):
        raise ValueError("Expected 26 separate authors, works and sources")
    return sources


SOURCES = _sources()
CORPORA = tuple(SOURCES)
TITLES = {name: s["title"] for name, s in SOURCES.items()}
DEVELOPMENT, CONFIRMATION = CORPORA[:2], CORPORA[2:]
FICTION, NONFICTION = CORPORA[::2], CORPORA[1::2]


def expected_manifest(dataset):
    if dataset not in SOURCES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    s = SOURCES[dataset]
    source = {k: v for k, v in s.items() if k not in {"start", "end", "body", "license", "splits"}}
    a, b = s["start"], s["end"]
    length = b-a
    cuts = (a, a+8*length//10, a+9*length//10, b)
    credit = _attribution(source)
    files = {"source.txt": dict(bytes=s["bytes"], sha256=s["sha256"]),
             "LICENSE.txt": dict(bytes=s["bytes"]-b, sha256=s["license"]),
             "ATTRIBUTION.txt": dict(bytes=len(credit), sha256=sha256(credit))}
    for split, left, right, digest, minimum in zip(
            SPLITS, cuts[:-1], cuts[1:], s["splits"], (max(TRAIN_BYTES), 20_000, 20_000), strict=True):
        if not 0 <= left < right < s["bytes"] or right-left < minimum:
            raise ValueError("Invalid split positions or insufficient bytes")
        files[split+".txt"] = dict(source_start=left, source_end=right, bytes=right-left, sha256=digest)
    return dict(schema="td-portfolio-byte-corpus-v1", dataset=dataset, source=source, files=files,
                selection=dict(source_start=a, source_end=b, bytes=length, sha256=s["body"]),
                tokenization=dict(unit="byte", vocabulary_size=256, dtype="int64", normalization="none"),
                split_rule="Body between START and END marker texts including line endings, floor 80% and 90% cuts",
                leakage_boundary="Disjoint byte positions within one work. Natural repetitions retained.",
                test_policy="Reserved for a separate locked evaluation. No trainer reads test.txt.")


# Preserve the scale study's exact split loading and hashing code in its own
# module namespace. This corpus uses shorter works with different minimums.
_spec = util.find_spec("scripts.scale_text")
_loader = util.module_from_spec(_spec)
_spec.loader.exec_module(_loader)
_loader.DEFAULT_ROOT = DEFAULT_ROOT
_loader.SOURCES = SOURCES
_loader.CORPORA = CORPORA
_loader.TITLES = TITLES
_loader.TRAIN_BYTES = TRAIN_BYTES
_loader.expected_manifest = expected_manifest


def prepare_dataset(dataset, root=DEFAULT_ROOT, source_bytes=None):
    return _loader.prepare_dataset(dataset, root, source_bytes)


def prepare_all(root=DEFAULT_ROOT, source_dir=None, *, datasets=None):
    return _loader.prepare_all(root, source_dir, datasets=datasets)


def audit_dataset(dataset, root=DEFAULT_ROOT):
    return _loader.audit_dataset(dataset, root)


def load_data(dataset, root=DEFAULT_ROOT):
    return _loader.load_data(dataset, root)


def load_subset(row, root=DEFAULT_ROOT):
    return _loader.load_subset(row, root)


def load_test(dataset, root=DEFAULT_ROOT):
    return _loader.load_test(dataset, root)


def inspect_collection():
    """Check all 78 splits pairwise and against the 363 historical splits."""
    record = json.loads(CATALOG.read_bytes(), object_pairs_hook=_unique_object)
    prior = json.loads(Path("catalog/cold-text-20261230/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for key, spec in item["split_files"].items():
            previous[str(Path(prior["root"])/item["dataset"]/(key+".txt"))] = spec["sha256"]
    if len(previous) != 363 or previous != record["overlap_audit"]["previous_split_sha256"]:
        raise ValueError("Historical corpus mismatch")
    current = {}
    for item in record["datasets"]:
        dataset = item["dataset"]
        receipt = audit_dataset(dataset)
        for key in SPLITS:
            path = DEFAULT_ROOT/dataset/(key+".txt")
            current[str(path)] = _read_file(path, item["split_files"][key])
        train = current[str(DEFAULT_ROOT/dataset/"train.txt")]
        if (item["manifest_sha256"] != receipt["manifest_sha256"] or
                item["prefix_sha256"] != {str(n): sha256(train[:n]) for n in TRAIN_BYTES}):
            raise ValueError("Split or training prefix mismatch")
    matches = runpy.run_path("catalog/exposure-text-20261228/audit.py")["matches"]
    for match in matches(current, previous):
        raise ValueError(f"Unexpected exact overlap of at least 128 bytes: {match}")
    return record


_loader.inspect_collection = inspect_collection
_loader.__doc__ = __doc__
main = _loader.main

if __name__ == "__main__":
    main()
