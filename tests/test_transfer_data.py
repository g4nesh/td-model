import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import transfer_data as td


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    # Distinct contiguous bytes, including non-ASCII and CRLF, with >2048 per split.
    raw = bytes(range(256))*110 + b"\r\nuntouched tail\r\n"
    spec = copy.deepcopy(td.SOURCES["shakespeare"])
    n = len(raw)
    cuts = [0, n*8//10, n*9//10, n]
    spec.update(bytes=n, sha256=td.sha256(raw), body_start=0, body_end=n,
                body_sha256=td.sha256(raw),
                split_sha256=[td.sha256(raw[a:b]) for a, b in zip(cuts, cuts[1:])])
    monkeypatch.setitem(td.SOURCES, "shakespeare", spec)
    td.prepare_dataset("shakespeare", tmp_path, raw)
    return tmp_path, raw


def test_exact_ordered_disjoint_slices_and_no_normalization(corpus):
    root, raw = corpus
    directory = root/"shakespeare"
    manifest = json.loads((directory/"manifest.json").read_text())
    blobs = [(directory/f"{s}.txt").read_bytes() for s in td.SPLITS]
    assert b"".join(blobs) == raw
    assert all(len(x)>2048 for x in blobs)
    for left, right in zip(td.SPLITS, td.SPLITS[1:]):
        assert manifest["files"][f"{left}.txt"]["source_end"] == manifest["files"][f"{right}.txt"]["source_start"]
    assert (directory/"source.txt").read_bytes() == raw
    assert td.audit_dataset("shakespeare", root)["status"] == "passed"


def test_loader_never_opens_source_or_test_even_if_missing(corpus, monkeypatch):
    root, raw = corpus
    original = Path.read_bytes
    opened = []

    def guarded(path):
        opened.append(path.name)
        assert path.name not in {"source.txt", "test.txt", "LICENSE.txt"}
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    arrays, metadata = td.load_data("shakespeare", root)
    assert set(arrays) == {"train", "validation"}
    assert set(opened) == {"manifest.json", "train.txt", "validation.txt"}
    assert all(x.dtype == np.int64 for x in arrays.values())
    np.testing.assert_array_equal(arrays["train"], np.frombuffer(raw[:len(arrays["train"])], dtype=np.uint8))
    assert "test" not in metadata
    (root/"shakespeare"/"test.txt").unlink()
    (root/"shakespeare"/"source.txt").unlink()
    td.load_data("shakespeare", root)


@pytest.mark.parametrize("name", ["train.txt", "validation.txt", "manifest.json"])
def test_tampering_rejected(corpus, name):
    root, _ = corpus
    path = root/"shakespeare"/name
    if name == "manifest.json":
        value = json.loads(path.read_text())
        value["files"]["train.txt"]["source_end"] += 1
        path.write_text(json.dumps(value))
    else:
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0]^1])+raw[1:])
    with pytest.raises(ValueError):
        td.load_data("shakespeare", root)


def test_existing_good_files_are_not_rewritten_and_conflicts_preserved(corpus):
    root, raw = corpus
    directory = root/"shakespeare"
    before = {p.name: p.stat().st_mtime_ns for p in directory.iterdir()}
    td.prepare_dataset("shakespeare", root, raw)
    assert before == {p.name: p.stat().st_mtime_ns for p in directory.iterdir()}
    p = directory/"test.txt"
    p.write_bytes(b"do not replace")
    with pytest.raises(ValueError, match="Pinned bytes"):
        td.prepare_dataset("shakespeare", root, raw)
    assert p.read_bytes() == b"do not replace"


def test_download_drift_and_unknown_dataset_rejected_before_writing(tmp_path):
    with pytest.raises(ValueError, match="Pinned source"):
        td.prepare_dataset("shakespeare", tmp_path, b"changed upstream")
    assert not (tmp_path/"shakespeare").exists()
    for name in ("../escape", "unknown"):
        with pytest.raises(ValueError, match="Unknown dataset"):
            td.load_data(name, tmp_path)


def test_pinned_sources_have_distinct_domains_and_valid_boundaries():
    manifests = [td.expected_manifest(name) for name in td.SOURCES]
    assert len({m["source"]["sha256"] for m in manifests}) == 2
    for m in manifests:
        assert all(m["files"][f"{s}.txt"]["bytes"]>2048 for s in td.SPLITS)
        assert sum(m["files"][f"{s}.txt"]["bytes"] for s in td.SPLITS) == m["selection"]["source_end"]-m["selection"]["source_start"]
    assert "LICENSE.txt" in manifests[1]["files"]


def test_symlink_and_duplicate_manifest_keys_rejected(corpus):
    root, _ = corpus
    directory = root/"shakespeare"
    path = directory/"train.txt"
    path.unlink()
    path.symlink_to(directory/"test.txt")
    with pytest.raises(ValueError, match="Symlink"):
        td.load_data("shakespeare", root)
    p = directory/"manifest.json"
    p.write_text('{"dataset":"shakespeare","dataset":"prose"}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        td.load_data("shakespeare", root)
