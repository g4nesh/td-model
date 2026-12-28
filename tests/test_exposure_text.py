"""Corpus contracts and isolation checks that run without network access."""
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from scripts import agent_text, exposure_text as et, gap_data, long_text, portfolio_text, reversal_text, transfer_data

CATALOG = Path(__file__).resolve().parents[1] / "catalog" / "exposure-text-20261228"


def test_new_works_and_ordered_byte_ranges():
    previous = [s for m in (agent_text, gap_data, long_text, portfolio_text, reversal_text, transfer_data)
                for s in m.SOURCES.values()]
    assert et.CORPORA == ("karamazov", "mousquetaires", "regenta", "shuihu", "zauberberg", "amaro")
    assert len({s["language"] for s in et.SOURCES.values()}) == 6
    assert len({s["ebook"] for s in et.SOURCES.values()}) == len(et.CORPORA)
    assert len({s["sha256"] for s in et.SOURCES.values()}) == len(et.CORPORA)
    for dataset in et.CORPORA:
        m = et.expected_manifest(dataset)
        src = m["source"]
        assert src["title"] == et.TITLES[dataset]
        assert src["sha256"] not in {s["sha256"] for s in previous}
        assert src["ebook"] not in {s.get("ebook") for s in previous} | {100, 1342}
        assert src["rights_url"] == f"https://www.gutenberg.org/ebooks/{src['ebook']}"
        start, end = m["selection"]["source_start"], m["selection"]["source_end"]
        size = end - start
        offsets = (start, start + size * 8 // 10, start + size * 9 // 10, end)
        for i, split in enumerate(et.SPLITS):
            info = m["files"][split + ".txt"]
            assert (info["source_start"], info["source_end"]) == offsets[i:i+2]
            assert info["bytes"] == offsets[i+1] - offsets[i] >= (600_000 if i == 0 else 75_000)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    header, body, terms = b"header\r\n", bytes(range(256)) * 4001, b"footer\r\n"
    raw = header + body + terms
    cuts = (0, 8*len(body)//10, 9*len(body)//10, len(body))
    spec = dict(et.SOURCES["karamazov"], start=len(header), end=len(header)+len(body), bytes=len(raw),
                sha256=et.sha256(raw), body=et.sha256(body), license=et.sha256(terms),
                splits=[et.sha256(body[a:b]) for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
    monkeypatch.setitem(et.SOURCES, "karamazov", spec)
    receipt = et.prepare_dataset("karamazov", tmp_path, raw)
    assert receipt == et.audit_dataset("karamazov", tmp_path)
    assert receipt["body_bytes"] == sum(receipt["split_bytes"].values()) == len(body)
    return tmp_path, raw, body


@pytest.mark.parametrize("size", et.TRAIN_BYTES)
def test_locked_test_file_is_separate(prepared, monkeypatch, size):
    root, _, body = prepared
    opened, read = [], Path.read_bytes

    def record(path):
        opened.append(path.name)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", record)
    arrays, meta = et.load_subset({"dataset": "karamazov", "train_bytes": size}, root)
    assert opened == ["manifest.json", "train.txt", "validation.txt"]
    assert set(arrays) == {"train", "validation"}
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in arrays.values())
    assert arrays["train"].astype(np.uint8).tobytes() == body[:size]
    assert meta["train"]["sha256"] == et.sha256(body[:size])
    assert meta["train"]["parent_sha256"] == et.sha256(body[:8*len(body)//10])
    assert meta["train"]["source_end"] == meta["train"]["source_start"] + size
    assert arrays["validation"].astype(np.uint8).tobytes() == body[8*len(body)//10:9*len(body)//10]
    assert meta["train"]["parent_source_end"] == meta["validation"]["source_start"]
    opened.clear()
    assert et.load_test("karamazov", root).astype(np.uint8).tobytes() == body[9*len(body)//10:]
    assert opened == ["manifest.json", "test.txt"]


@pytest.mark.parametrize("name", ["source.txt", "test.txt", "train.txt", "validation.txt",
                                 "manifest.json", "ATTRIBUTION.txt", "LICENSE.txt"])
def test_tamper_is_detected_without_overwrite(prepared, name):
    root, raw, _ = prepared
    file = root / "karamazov" / name
    changed = file.read_bytes() + b" "
    file.write_bytes(changed)
    with pytest.raises(ValueError):
        et.prepare_dataset("karamazov", root, raw)
    assert file.read_bytes() == changed


def test_rejects_substitutions_and_invalid_prefixes(prepared):
    root, raw, _ = prepared
    with pytest.raises(ValueError, match="Unknown dataset"):
        et.load_data("../karamazov", root)
    with pytest.raises(ValueError, match="Pinned source"):
        et.prepare_dataset("amaro", root, raw)
    assert not (root / "amaro").exists()
    for size in (True, 8191, 60_000.0, 60_001, 600_000, len(raw)):
        with pytest.raises(ValueError, match="train_bytes"):
            et.load_subset({"dataset": "karamazov", "train_bytes": size}, root)
    validation = root / "karamazov" / "validation.txt"
    validation.rename(root / "validated.txt")
    validation.symlink_to(root / "validated.txt")
    with pytest.raises(ValueError, match="Symlink"):
        et.load_data("karamazov", root)


def test_catalog_matches_contract():
    assert et.TRAIN_BYTES == (60_000, 180_000, 540_000)
    catalog = json.loads((CATALOG / "sources.json").read_text())
    assert tuple(d["dataset"] for d in catalog["datasets"]) == et.CORPORA
    for d in catalog["datasets"]:
        m = et.expected_manifest(d["dataset"])
        assert d["source"] == m["source"]
        assert d["manifest_sha256"] == et.sha256(et._json_bytes(m))
        assert d["split_files"] == {s: m["files"][s+".txt"] for s in et.SPLITS}
        assert set(map(int, d["prefix_sha256"])) == set(et.TRAIN_BYTES)


def test_overlap_detector_includes_unaligned_boundary_and_long_matches(tmp_path):
    matches = runpy.run_path(str(CATALOG / "audit.py"))["matches"]
    block = bytes(range(200))
    old = tmp_path / "old"
    old.write_bytes(b"old" + block + b".")
    previous = {str(old): et.sha256(old.read_bytes())}
    for size in (127, 128, 200):
        new = {"A": b"x" + block[:size], "B": b"y" * 63 + block[:size]}
        spans = list(matches(new, previous))
        pairs = {(s["first"], s["first_offset"], s["second"], s["second_offset"]) for s in spans}
        expected = {("A", 1, "B", 63), ("A", 1, str(old), 3), ("B", 63, str(old), 3)}
        assert pairs == (expected if size >= 128 else set())
        assert len(spans) == len(pairs)
        assert all(s["length"] == size for s in spans)
    old.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Previous split differs"):
        list(matches(new, previous))
