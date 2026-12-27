"""Offline checks for the four fresh byte corpora and bounded training prefixes."""
from io import BytesIO
from pathlib import Path
import tarfile

import numpy as np
import pytest

from scripts import gap_data, portfolio_text as pt, reversal_text, transfer_data


def test_held_out_sources_have_disjoint_positions_and_room_for_full_prefixes():
    older = (gap_data, reversal_text, transfer_data)
    old = {s["sha256"] for mod in older for s in mod.SOURCES.values()}
    assert pt.CORPORA == ("monte", "david", "darwin", "python")
    hashes = set()
    for dataset in pt.CORPORA:
        m = pt.expected_manifest(dataset)
        sha = m["source"]["sha256"]
        assert sha not in old | hashes
        hashes.add(sha)
        end = m["selection"]["source_start"]
        for split, minimum in zip(pt.SPLITS, (524288, 90000, 90000)):
            info = m["files"][split+".txt"]
            assert info["source_start"] == end
            end = info["source_end"]
            assert end - info["source_start"] == info["bytes"] >= minimum
        assert end == m["selection"]["source_end"]
    code = pt.expected_manifest("python")
    modules = code["source"]["modules"]
    assert len({m["path"] for m in modules}) == len(modules) == 16
    assert [m["split"] for m in modules] == ["train"]*14 + ["validation", "test"]
    for mod in modules:
        split = code["files"][mod["split"]+".txt"]
        assert split["source_start"] <= mod["source_start"] < mod["source_end"] <= split["source_end"]


@pytest.fixture
def book(tmp_path, monkeypatch):
    header, body, terms = b"intro\r\n", bytes(range(256))*4096, b"end\nterms"
    raw = header + body + terms
    cuts = (0, 8*len(body)//10, 9*len(body)//10, len(body))
    spec = dict(pt.SOURCES["david"], bytes=len(raw), sha256=pt.sha256(raw),
                start=len(header), end=len(header)+len(body), body=pt.sha256(body),
                license=pt.sha256(terms), splits=[pt.sha256(body[a:b]) for a, b in zip(cuts, cuts[1:])])
    monkeypatch.setitem(pt.SOURCES, "david", spec)
    pt.prepare_dataset("david", tmp_path, raw)
    return tmp_path, raw, body


def test_training_cannot_open_source_or_test(book, monkeypatch):
    root, raw, body = book
    original, paths = Path.read_bytes, []

    def monitor(path):
        paths.append(path.name)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", monitor)
    arrays, meta = pt.load_subset(dict(dataset="david", train_bytes=524288), root)
    assert paths == ["manifest.json", "train.txt", "validation.txt"]
    assert set(arrays) == {"train", "validation"}
    assert all(v.dtype == np.int64 for v in arrays.values())
    assert arrays["train"].astype(np.uint8).tobytes() == body[:524288]
    assert arrays["validation"].astype(np.uint8).tobytes() == body[8*len(body)//10:9*len(body)//10]
    tr = meta["train"]
    assert tr["parent_source_end"] == meta["validation"]["source_start"]
    assert tr["parent_sha256"] == pt.sha256(body[:8*len(body)//10])
    assert tr["bytes"] == 524288
    assert tr["sha256"] == pt.sha256(raw[tr["source_start"]:tr["source_end"]])
    paths.clear()
    assert pt.load_test("david", root).astype(np.uint8).tobytes() == body[9*len(body)//10:]
    assert paths == ["manifest.json", "test.txt"]


@pytest.mark.parametrize("path", ["source.txt", "train.txt", "validation.txt", "test.txt", "manifest.json",
                                 "ATTRIBUTION.txt", "LICENSE.txt"])
def test_immutable_audit_and_failure_on_tampering(book, path):
    root, raw, body = book
    receipt = pt.prepare_dataset("david", root, raw)
    assert receipt["body_bytes"] == len(body)
    assert receipt == pt.audit_dataset("david", root)
    file = root/"david"/path
    changed = file.read_bytes() + b" "
    file.write_bytes(changed)
    with pytest.raises(ValueError):
        pt.prepare_dataset("david", root)
    assert file.read_bytes() == changed
    if path in ("train.txt", "validation.txt", "manifest.json"):
        with pytest.raises(ValueError):
            pt.load_subset({"dataset": "david", "train_bytes": 8192}, root)


def test_reject_short_or_oversized_prefix_and_changed_downloads(book):
    root, raw, body = book
    for n in (True, 8191, 8192.0, 8*len(body)//10+1):
        with pytest.raises(ValueError, match="train_bytes"):
            pt.load_subset({"dataset": "david", "train_bytes": n}, root)
    for name in ("monte", "david", "python", "darwin"):
        with pytest.raises(ValueError, match="Pinned"):
            pt.prepare_dataset(name, root, raw+b"!")
    with pytest.raises(ValueError, match="Unknown dataset"):
        pt.load_data("../david", root)


def test_cpython_reads_only_bound_modules_and_checks_file_lengths():
    data = BytesIO()
    with tarfile.open(fileobj=data, mode="w:xz") as tar:
        for name, blob in (("one", b"one"), ("unused", b"unused"), ("two", b"two"),
                           (pt.PYTHON+"/LICENSE", b"terms")):
            entry = tarfile.TarInfo(name)
            entry.size = len(blob)
            tar.addfile(entry, BytesIO(blob))
    raw = data.getvalue()
    selected = [dict(path="two", source_start=0, source_end=3), dict(path="one", source_start=3, source_end=6)]
    spec = dict(archive_sha256=pt.sha256(raw), archive_bytes=len(raw), modules=selected)
    assert pt._code(raw, spec) == (b"twoone", b"terms")
    selected[0]["source_end"] = 4
    with pytest.raises(ValueError, match="Module size"):
        pt._code(raw, spec)
    with pytest.raises(ValueError, match="Pinned CPython"):
        pt._code(b"!" + raw[1:], spec)
