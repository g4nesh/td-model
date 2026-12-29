"""Two nonfiction holdouts for the factorial search.

python -m scripts.factor_text [--source-dir DIR | --verify-only]
The overlap check needs the full restored project and prints the source catalog.
"""
from __future__ import annotations

from importlib import util
import json
from pathlib import Path
import runpy

from scripts.transfer_data import SPLITS, _json_bytes, _read_file, sha256


DEFAULT_ROOT = Path("data/factor-text-20261229")
SOURCES = {
    "mississippi": dict(
        ebook=245, title='Life on the Mississippi',
        author='Mark Twain', credits='Produced by David Widger. Earliest PG text edition produced by Graham Allan',
        language="English", revision="2021-01-01",
        bytes=843430, sha256="91388a58a49f9c321fc5b1611560b0302d043a7e955c2f3f6c619d91befc8f01",
        start=924, end=824520, body="836d19c3d1d7a2a03f7813d4bd2001d74949a0c8839b70e4d40d8d985f6e96b9",
        license="613430f693b296dbb7e3bc17b485f2a3c6f09bb516bde15c91000f4b3d393294",
        splits=["6d9c3f178b01d3d91599555f2555528f5d69820e59f4c4f0fa8e07d8f7742285",
                "47a294660efb7a3676a3fdc017bf7d7ed309695f2bf2c94163bb5a4e8a5f4a91",
                "1ddccf8748f4058454823b4f98ce808e6351ee0501bf63fac5be3948de05baf3"]),
    "south": dict(
        ebook=5199, title="South: The Story of Shackleton's Last Expedition, 1914-1917",
        author='Sir Ernest Henry Shackleton', credits='Geoffrey Cowling, Jose Menendez and Eric Eldred',
        language="English", revision="2021-07-18",
        bytes=866443, sha256="5e3424a1828b82bab9018505d73edca01e50321709d593523641a33bae4acfdb",
        start=1024, end=847497, body="e3f86b079f443cb20b8e42b705cac1a492abe197c364cef6b305e0fda155bc27",
        license="78d06254d083102dfd0aa04d26bfea2971d8f60d13fc2829dc7e94e1969cfe97",
        splits=["1db72e2b87ec6b8b8d0aec3546d0e1f3c0c41340be15def9af98a94087af4288",
                "9ef48fdbe708e5c163c7b8899425748d8a7e7c9388394b11b1b8bf959bdbc0fb",
                "11e6a994431379c2af40e5d1454f9677a96339d6708685dad37a577a813ddb65"]),
}
CORPORA = tuple(SOURCES)
TITLES = {name: s["title"] for name, s in SOURCES.items()}


# The frozen loader binds its catalog at module scope. Give it an isolated
# namespace so the six-work study remains unchanged, even within one process.
_spec = util.find_spec("scripts.scale_text")
_loader = util.module_from_spec(_spec)
_spec.loader.exec_module(_loader)
_loader.DEFAULT_ROOT = DEFAULT_ROOT
_loader.SOURCES = SOURCES
_loader.CORPORA = CORPORA
_loader.TITLES = TITLES
TRAIN_BYTES = _loader.TRAIN_BYTES
expected_manifest = _loader.expected_manifest

# Always pass root explicitly. The original functions' defaults were bound
# when the loader was defined.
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
    """Fail closed on changed or overlapping splits, including held-out text."""
    prior = json.loads(Path("catalog/scale-text-20261229/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for key, spec in item["split_files"].items():
            path = Path(prior["root"])/item["dataset"]/(key+".txt")
            previous[str(path)] = spec["sha256"]
    if len(previous) != 117:
        raise ValueError("Expected 99 earlier splits and all 18 from the scale study")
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
    matches = runpy.run_path("catalog/exposure-text-20261228/audit.py")["matches"]
    for match in matches(current, previous):
        raise ValueError(f"Unexpected exact overlap of at least 128 bytes: {match}")
    collection = dict(
        provider=prior["collection"]["provider"], revisions=prior["collection"]["revisions"],
        format=prior["collection"]["format"],
        excluded_works=[dict(ebook=2044, title="The Education of Henry Adams",
                             sha256="512eb06e74482bff4df27073501c0bca62a2ef49038999c3360a6b5553d3ca73",
                             reason="Excluded before training. Two spans of 591 and 174 bytes "
                                    "in the first 60,000 training bytes matched validation text.")],
        verification="python -m scripts.factor_text --verify-only")
    return dict(
        schema="td-factor-corpora-collection-v1", root=str(DEFAULT_ROOT),
        scope="Two English nonfiction works by new authors. Each training prefix shares "
              "validation and test bytes within a work. Sizes and seeds are repeated measures.",
        collection=collection, datasets=datasets,
        overlap_audit=dict(minimum_span_bytes=128, previous_split_sha256=previous, maximal_exact_matches=[],
                           scope="Every pair among the six new full splits plus each against 117 earlier "
                                 "full splits. Does not rule out shorter matches or paraphrases.",
                           verification="python -m scripts.factor_text --verify-overlap"))


_loader.inspect_collection = inspect_collection
_loader.__doc__ = __doc__
main = _loader.main

if __name__ == "__main__":
    main()
