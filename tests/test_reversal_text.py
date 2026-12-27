"""Offline checks for the fresh Gutenberg corpus and bounded training prefixes."""
from pathlib import Path

import numpy as np
import pytest

from scripts import gap_data, reversal_text as rt, transfer_data


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    header, body, footer = b"header\r\n", bytes(range(256))*3907, b"end\nterms\n"
    raw = header + body + footer
    n = len(body)
    cuts = [0, 8*n//10, 9*n//10, n]
    spec = dict(rt.SOURCES["moby"], bytes=len(raw), sha256=rt.sha256(raw),
                body_start=len(header), body_end=len(header)+n,
                body_sha256=rt.sha256(body), license_sha256=rt.sha256(footer),
                split_sha256=[rt.sha256(body[a:b]) for a, b in zip(cuts, cuts[1:])])
    monkeypatch.setitem(rt.SOURCES, "moby", spec)
    rt.prepare_dataset("moby", tmp_path, raw)
    return tmp_path, raw, body, footer


def test_pins_cover_two_new_authors_and_sufficient_disjoint_splits():
    older = list(gap_data.SOURCES.values()) + list(transfer_data.SOURCES.values())
    assert rt.CORPORA == ("moby", "middle")
    assert {s["author"] for s in rt.SOURCES.values()} == {"Herman Melville", "George Eliot"}
    for dataset in rt.CORPORA:
        m = rt.expected_manifest(dataset)
        s = m["source"]
        assert s["title"] == rt.TITLES[dataset]
        assert all(s["sha256"] != x["sha256"] and s["author"] != x["author"] for x in older)
        assert s["rights_url"] == f"https://www.gutenberg.org/ebooks/{s['ebook']}"
        assert s["language"] == "English"
        previous = m["selection"]["source_start"]
        for split, minimum in zip(rt.SPLITS, (524288, 90000, 90000)):
            info = m["files"][split+".txt"]
            assert info["source_start"] == previous
            assert info["bytes"] == info["source_end"] - previous >= minimum
            previous = info["source_end"]
        assert previous == m["selection"]["source_end"]


@pytest.mark.parametrize("size", [65536, 70001, 262144, 524288])
def test_prefix_metadata_and_no_reserved_reads(prepared, monkeypatch, size):
    root, raw, body, _ = prepared
    original = Path.read_bytes
    opened = []

    def guard(path):
        opened.append(path.name)
        assert path.name in {"manifest.json", "train.txt", "validation.txt"}
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guard)
    arrays, meta = rt.load_subset({"dataset": "moby", "train_bytes": size}, root)
    assert opened == ["manifest.json", "train.txt", "validation.txt"]
    assert set(arrays) == {"train", "validation"} and "test" not in meta
    assert all(x.dtype == np.int64 for x in arrays.values())
    assert arrays["train"].astype(np.uint8).tobytes() == body[:size]
    n = len(body)
    assert arrays["validation"].astype(np.uint8).tobytes() == body[8*n//10:9*n//10]
    info = meta["train"]
    assert info["sha256"] == rt.sha256(body[:size])
    assert info["bytes"] == size == info["source_end"] - info["source_start"]
    assert raw[info["source_start"]:info["source_end"]] == body[:size]
    assert info["parent_sha256"] == rt.sha256(body[:8*n//10])
    assert info["parent_bytes"] == 8*n//10
    assert info["parent_source_end"] == meta["validation"]["source_start"]
    assert info["path"] == str((root/"moby"/"train.txt").resolve())


def test_immutable_source_splits_license_and_replay(prepared):
    root, raw, body, footer = prepared
    path = root/"moby"
    assert (path/"source.txt").read_bytes() == raw
    assert (path/"LICENSE.txt").read_bytes() == footer
    assert b"Herman Melville" in (path/"ATTRIBUTION.txt").read_bytes()
    assert b"".join((path/(s+".txt")).read_bytes() for s in rt.SPLITS) == body
    times = {p.name: p.stat().st_mtime_ns for p in path.iterdir()}
    receipt = rt.prepare_dataset("moby", root, raw)
    assert receipt == rt.audit_dataset("moby", root)
    assert receipt["body_bytes"] == sum(receipt["split_bytes"].values()) == len(body)
    assert times == {p.name: p.stat().st_mtime_ns for p in path.iterdir()}
    (path/"test.txt").write_bytes(b"conflict")
    with pytest.raises(ValueError, match="Pinned bytes"):
        rt.prepare_dataset("moby", root, raw)
    assert (path/"test.txt").read_bytes() == b"conflict"


@pytest.mark.parametrize("file", ["train.txt", "validation.txt", "manifest.json"])
def test_tampering_outside_prefix_also_fails(prepared, file):
    root, *_ = prepared
    path = root/"moby"/file
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        rt.load_subset({"dataset": "moby", "train_bytes": 65536}, root)


def test_bad_source_id_and_size_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="Pinned source"):
        rt.prepare_dataset("middle", tmp_path, b"changed download")
    assert not (tmp_path/"middle").exists()
    for dataset in ("war", "prose", "../moby"):
        with pytest.raises(ValueError, match="Unknown dataset"):
            rt.load_subset({"dataset": dataset, "train_bytes": 65536}, tmp_path)
    for size in (65535, 524289, -1, True, 65536.0, "65536"):
        with pytest.raises(ValueError, match="train_bytes"):
            rt.load_subset({"dataset": "middle", "train_bytes": size}, tmp_path)
