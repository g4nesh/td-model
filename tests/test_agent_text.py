"""Corpus contracts and isolation checks that run without network access."""
from pathlib import Path

import numpy as np
import pytest

from scripts import agent_text as at, gap_data, long_text, portfolio_text, reversal_text, transfer_data


def test_new_works_and_ordered_byte_ranges():
    previous = [s for m in (gap_data, long_text, portfolio_text, reversal_text, transfer_data)
                for s in m.SOURCES.values()]
    assert at.CORPORA == ("grant", "ulysses", "germinal", "honglou", "sposi", "kant", "federalist", "maias")
    assert len({s["language"] for s in at.SOURCES.values()}) == 6
    assert len({s["ebook"] for s in at.SOURCES.values()}) == len(at.CORPORA)
    assert len({s["sha256"] for s in at.SOURCES.values()}) == len(at.CORPORA)
    for dataset in at.CORPORA:
        m = at.expected_manifest(dataset)
        src = m["source"]
        assert src["title"] == at.TITLES[dataset]
        assert src["sha256"] not in {s["sha256"] for s in previous}
        assert src["ebook"] not in {s.get("ebook") for s in previous} | {100, 1342}
        assert src["rights_url"] == f"https://www.gutenberg.org/ebooks/{src['ebook']}"
        start, end = m["selection"]["source_start"], m["selection"]["source_end"]
        size = end - start
        offsets = (start, start + size * 8 // 10, start + size * 9 // 10, end)
        for i, split in enumerate(at.SPLITS):
            info = m["files"][split + ".txt"]
            assert (info["source_start"], info["source_end"]) == offsets[i:i+2]
            assert info["bytes"] == offsets[i+1] - offsets[i] >= (800_000 if i == 0 else 100_000)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    header, body, terms = b"header\r\n", bytes(range(256)) * 4001, b"footer\r\n"
    raw = header + body + terms
    cuts = (0, 8*len(body)//10, 9*len(body)//10, len(body))
    spec = dict(at.SOURCES["grant"], start=len(header), end=len(header)+len(body), bytes=len(raw),
                sha256=at.sha256(raw), body=at.sha256(body), license=at.sha256(terms),
                splits=[at.sha256(body[a:b]) for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
    monkeypatch.setitem(at.SOURCES, "grant", spec)
    receipt = at.prepare_dataset("grant", tmp_path, raw)
    assert receipt == at.audit_dataset("grant", tmp_path)
    assert receipt["body_bytes"] == sum(receipt["split_bytes"].values()) == len(body)
    return tmp_path, raw, body


def test_locked_test_file_is_separate(prepared, monkeypatch):
    root, _, body = prepared
    opened, read = [], Path.read_bytes

    def record(path):
        opened.append(path.name)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", record)
    arrays, meta = at.load_subset({"dataset": "grant", "train_bytes": 600_000}, root)
    assert opened == ["manifest.json", "train.txt", "validation.txt"]
    assert set(arrays) == {"train", "validation"}
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in arrays.values())
    assert arrays["train"].astype(np.uint8).tobytes() == body[:600_000]
    assert meta["train"]["sha256"] == at.sha256(body[:600_000])
    assert meta["train"]["parent_sha256"] == at.sha256(body[:8*len(body)//10])
    assert meta["train"]["parent_source_end"] == meta["validation"]["source_start"]
    opened.clear()
    assert at.load_test("grant", root).astype(np.uint8).tobytes() == body[9*len(body)//10:]
    assert opened == ["manifest.json", "test.txt"]


@pytest.mark.parametrize("name", ["source.txt", "test.txt", "train.txt", "validation.txt",
                                 "manifest.json", "ATTRIBUTION.txt", "LICENSE.txt"])
def test_tamper_is_detected_without_overwrite(prepared, name):
    root, raw, _ = prepared
    file = root / "grant" / name
    changed = file.read_bytes() + b" "
    file.write_bytes(changed)
    with pytest.raises(ValueError):
        at.prepare_dataset("grant", root, raw)
    assert file.read_bytes() == changed


def test_rejects_substitutions_and_invalid_prefixes(prepared):
    root, raw, _ = prepared
    with pytest.raises(ValueError, match="Unknown dataset"):
        at.load_data("../grant", root)
    with pytest.raises(ValueError, match="Pinned source"):
        at.prepare_dataset("maias", root, raw)
    assert not (root / "maias").exists()
    for size in (True, 8191, 8192.0, len(raw)):
        with pytest.raises(ValueError, match="train_bytes"):
            at.load_subset({"dataset": "grant", "train_bytes": size}, root)
    validation = root / "grant" / "validation.txt"
    validation.rename(root / "validated.txt")
    validation.symlink_to(root / "validated.txt")
    with pytest.raises(ValueError, match="Symlink"):
        at.load_data("grant", root)
