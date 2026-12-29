"""Six new works for a prospective scale and budget test.

Prepare with python -m scripts.scale_text [--source-dir DIR]. A staged
<root>/<dataset>/source.txt or an offline DIR/<ebook>.txt must match the pins.
Run --verify-only on the pod. On a checkout with the previous corpora present,
--verify-overlap checks every split and prints an archive-ready audit.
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

DEFAULT_ROOT = Path("data/scale-text-20261229")
TRAIN_BYTES = (60_000, 180_000)
SOURCES = {
    "dracula": dict(
        ebook=345, title='Dracula', author='Bram Stoker',
        credits='Chuck Greif and the Online Distributed Proofreading Team',
        language="English", revision="2025-09-24",
        bytes=890348, sha256="96cd16eacdbfebae8fdda5591f66e0cc8ee76be18e0cd1aca02bc00615782d28",
        start=863, end=871454, body="d95d5324ada19f54e28f1a5f97b1c1a6c657e6c04e799287cb32dc659f944509",
        license="8fc1b3a5e41c6a7fc6002f97c926b103a34e5aa5c40f474460ab40e2deddd6c0",
        splits=["013df64973461b1b374ea4d91024c744b6d28dfb469ccf04d83961419ae27693",
                "20554ba6b78d88610768bf13606602daf37e20bc4530e26aee1060e6fa5cc082",
                "7a16250ab460053e463c690d012cc2d74e902d4af9765fc9af93d374b655b50b"]),
    "littlewomen": dict(
        ebook=514, title='Little Women', author='Louisa May Alcott',
        credits='No separate production credits listed in the edition header.',
        language="English", revision="2026-10-06",
        bytes=1071398, sha256="36831477b339dbcd7e7206119d77e9e58b9727ef3c299d1a1dc4446e1db97850",
        start=808, end=1052499, body="b9eab1a67da9fe2641f9c3ad33d7ec079ee4dfa60457ac89ad37ce018419f90b",
        license="68984805e80252da2894016285b57ec0266c6fe95ec69d47eeaef913cecedf48",
        splits=["088e449f1c340a7322a8cf153aba4677856791ea77712915886e38f394cdbbdc",
                "1fe8195da1ec04b2e638b692e3dcd235ecde812dfea9e9373cc3d5fd4e33bd76",
                "cd4512661c90360d76472e98138b109282fe963349cc6e99ee33f29232480fe6"]),
    "vanity": dict(
        ebook=599, title='Vanity Fair', author='William Makepeace Thackeray',
        credits='Produced by Juli Rew.',
        language="English", revision="2024-03-19",
        bytes=1765821, sha256="36c7db9809ec4e833125f9ccc81ee66583ea6d698114b2907d2220599126fddd",
        start=849, end=1746923, body="a8dda97c260f45d69935b221f5dc5e811753b6199a859be9f88c5f93ebc07353",
        license="ea5e37b44dbbccd6a959f89aaae2ee6fd7c842e60dbf171e0d04af1e738b8237",
        splits=["bf0868082c3fbe17ff7599a774740b518213b4bf9cab83cac8584aedd3346a77",
                "42e85d21c74fabae2f0f04412c1de0a5d299ef4646f16498d755d93f3156871d",
                "3592102582aa0d62e9e18d52a9a578be44f8bc47c80bb490a16774e1b431f820"]),
    "womanwhite": dict(
        ebook=583, title='The Woman in White', author='Wilkie Collins',
        credits='No separate production credits listed in the edition header.',
        language="English", revision="2026-07-28",
        bytes=1419450, sha256="c8cb8872f6c0a2a5b6489873c6c7b8c39f006c3fa44219738186a96f2c1d1254",
        start=822, end=1400545, body="cc169f47b7001b4fdc66d047c66fc3da16bb94de46986a49f5e30dfe3708d450",
        license="eeded1b5754dbba06d95ed664954a896c7b8b2b769e5c63789efedeb36e11146",
        splits=["d1edb6989a6e8d6c1588c7c690f48c3f08067c9a6db6e8ce41c90b1acd840124",
                "3de94c3f1f5c56beebee1cd23de0f0cbf44a262e906b959f962024dc8414db9e",
                "a34928f6572355df08070921bba25efddebc00d799f019da4c865fa8c8ca84df"]),
    "cabin": dict(
        ebook=203, title="Uncle Tom's Cabin", author='Harriet Beecher Stowe',
        credits='Judith Boss, an Anonymous Volunteer and David Widger',
        language="English", revision="2026-01-13",
        bytes=1079453, sha256="95e4ce1153f8506d9903df84541cfa99c8ac6ad3ad69bcf5ea37d042d01a0a98",
        start=898, end=1060549, body="d472ebe517a2b890fe6d915f43c87bc526493b27e55d78318a3ce11c26ca4480",
        license="35858e70d35f43cceda9de53cfe04d73be960b6344c58ade6af4c2cdd9a7a583",
        splits=["dae75b74a0b34a2676494ad315f8d2abeda2fbb8dea0cdab92903db4e7a1d3c0",
                "e356a2f7eb3b425da3ce805a71305dd16640215a4e06c64ee486bf03c4db77c8",
                "d4285eeec56519d18a5e5b0130263275f3e2280f1d8d0fc6fc7218922db4a961"]),
    "northsouth": dict(
        ebook=4276, title='North and South', author='Elizabeth Cleghorn Gaskell',
        credits='Produced by Chuck Greif and the Online Distributed Proofreading Team',
        language="English", revision="2025-01-16",
        bytes=1054663, sha256="675a034c9711be4483f17316ac09fc9ec58d4503516db9b95ed70dc64fce9c79",
        start=911, end=1035761, body="01114f3b6810dcc10d052f58605872964b65d38fcd1d503c0f91ca9afbd29419",
        license="9251d1955bf1789bfdf637b96533fdda9a0e15d05dfea4885cf2a731b8cfd5f7",
        splits=["dfc816f65352fb026f0c4a3d0a9024b550a2f385248b52fece965dc8ee627d62",
                "7240f86eb2582c6ed7180da99f3e8d5e5d1d8414b9e96c0cf54ff02780c6e51d",
                "dbb899ff42c6b23b6a1282ffc53b4f58879333afaa26f293e4d5c9c16bd1b017"]),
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
    if source_bytes is not None and directory.exists():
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


def prepare_all(root=DEFAULT_ROOT, source_dir=None, *, datasets=None):
    receipts = []
    for dataset in CORPORA if datasets is None else datasets:
        raw = None
        if source_dir is not None:
            raw = _read_file(Path(source_dir)/f"{SOURCES[dataset]['ebook']}.txt", SOURCES[dataset])
        receipts.append(prepare_dataset(dataset, root, raw))
    return receipts


def inspect_collection():
    """Check all 18 new splits against each other and all 99 previous splits."""
    prior = json.loads(Path("catalog/retrieval-text-20261229/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for key, spec in item["split_files"].items():
            path = Path(prior["root"])/item["dataset"]/(key+".txt")
            previous[str(path)] = spec["sha256"]
    if len(previous) != 99:
        raise ValueError("Unexpected number of earlier splits")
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
    # Keep the same aligned-anchor implementation as the two earlier studies.
    matches = runpy.run_path("catalog/exposure-text-20261228/audit.py")["matches"]
    for match in matches(current, previous):
        raise ValueError(f"Unexpected exact overlap of at least 128 bytes: {match}")
    return dict(
        schema="td-scale-corpora-collection-v1", root=str(DEFAULT_ROOT),
        scope="Six English novels by six authors. Each training prefix has the same validation "
              "and test bytes within its work. Size changes also change available content.",
        collection=dict(
            provider="Project Gutenberg",
            revisions="Last update date from the header. SHA256 pins exact original bytes.",
            format="Unmodified body after START marker and before END marker, including line endings. "
                   "80% and 90% byte cuts rounded down. Byte cuts may split a UTF-8 sequence.",
            excluded_works=[dict(ebook=815, title="Democracy in America — Volume 1",
                                 sha256="734b3b0352dc2ec312a6b2b9e9165aac054439eee2d6e8d83d1fd9a35d1c9e2d",
                                 reason="Excluded before training. Spans of 145 and 144 bytes past "
                                        "the proposed training prefix matched Federalist validation bytes.")],
            verification="python -m scripts.scale_text --verify-only"),
        datasets=datasets,
        overlap_audit=dict(minimum_span_bytes=128, previous_split_sha256=previous, maximal_exact_matches=[],
                           scope="Every pair among the 18 new full splits, plus each against 99 earlier "
                                 "full splits. Does not rule out shorter matches or paraphrases.",
                           verification="python -m scripts.scale_text --verify-overlap"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", choices=CORPORA, action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source-dir", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--verify-overlap", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_overlap:
        if args.root != DEFAULT_ROOT or args.dataset:
            parser.error("--verify-overlap requires the complete original data tree")
        print(json.dumps(inspect_collection(), indent=2, sort_keys=True))
        return
    results = ([audit_dataset(name, args.root) for name in args.dataset or CORPORA]
               if args.verify_only else prepare_all(args.root, args.source_dir, datasets=args.dataset))
    print(json.dumps({"datasets": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
