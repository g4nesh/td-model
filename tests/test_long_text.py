"""Reproduce offline long-horizon corpus access and integrity guarantees."""
from pathlib import Path

import numpy as np
import pytest

from scripts import gap_data, long_text as lt, portfolio_text, reversal_text, transfer_data


def test_fresh_titles_and_disjoint_offsets():
    old = {s["sha256"] for m in (gap_data, portfolio_text, reversal_text, transfer_data) for s in m.SOURCES.values()}
    assert lt.CORPORA == ("quijote", "wealth")
    for name, language, ebook in (("quijote", "Spanish", 2000), ("wealth", "English", 3300)):
        m = lt.expected_manifest(name)
        source = m["source"]
        assert source["language"] == language and source["ebook"] == ebook
        assert source["sha256"] not in old and source["title"] == lt.TITLES[name]
        assert source["rights_url"] == f"https://www.gutenberg.org/ebooks/{ebook}"
        end = m["selection"]["source_start"]
        for split, minimum in zip(lt.SPLITS, (1_048_576, 90_000, 90_000)):
            info = m["files"][split+".txt"]
            assert end == info["source_start"]
            assert info["source_end"] - end == info["bytes"] >= minimum
            end = info["source_end"]
        assert end == m["selection"]["source_end"]


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    header, body, terms = b"header\r\n", bytes(range(256))*6600, b"footer\r\n"
    raw = header + body + terms
    n = len(body)
    cuts = (0, 8*n//10, 9*n//10, n)
    s = dict(lt.SOURCES["quijote"], start=len(header), end=len(header)+n, bytes=len(raw),
             sha256=lt.sha256(raw), body=lt.sha256(body), license=lt.sha256(terms),
             splits=[lt.sha256(body[a:b]) for a, b in zip(cuts, cuts[1:])])
    monkeypatch.setitem(lt.SOURCES, "quijote", s)
    receipt = lt.prepare_dataset("quijote", tmp_path, raw)
    assert receipt == lt.audit_dataset("quijote", tmp_path)
    assert receipt["body_bytes"] == sum(receipt["split_bytes"].values()) == n
    return tmp_path, raw, body


def test_prefix_provenance_and_test_isolation(prepared, monkeypatch):
    root, raw, body = prepared
    opened, original = [], Path.read_bytes

    def track(path):
        opened.append(path.name)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", track)
    arrays, meta = lt.load_subset({"dataset": "quijote", "train_bytes": 1048576}, root)
    assert opened == ["manifest.json", "train.txt", "validation.txt"]
    assert all(a.dtype == np.int64 for a in arrays.values())
    tr = meta["train"]
    assert tr["sha256"] == lt.sha256(body[:1048576])
    assert tr["parent_sha256"] == lt.sha256(body[:8*len(body)//10])
    assert tr["parent_source_end"] == meta["validation"]["source_start"]
    assert arrays["train"].astype(np.uint8).tobytes() == raw[tr["source_start"]:tr["source_end"]]
    opened.clear()
    assert lt.load_test("quijote", root).astype(np.uint8).tobytes() == body[9*len(body)//10:]
    assert opened == ["manifest.json", "test.txt"]


@pytest.mark.parametrize("name", ["manifest.json", "source.txt", "train.txt", "validation.txt",
                                 "test.txt", "LICENSE.txt", "ATTRIBUTION.txt"])
def test_changed_artifacts_are_never_overwritten(prepared, name):
    root, raw, _ = prepared
    path = root/"quijote"/name
    changed = path.read_bytes()+b" "
    path.write_bytes(changed)
    with pytest.raises(ValueError):
        lt.prepare_dataset("quijote", root, raw)
    assert path.read_bytes() == changed


def test_bound_source_and_prefix_size(prepared):
    root, raw, _ = prepared
    with pytest.raises(ValueError, match="Unknown dataset"):
        lt.load_data("../wealth", root)
    with pytest.raises(ValueError, match="Pinned source"):
        lt.prepare_dataset("wealth", root, raw)
    assert not (root/"wealth").exists()
    for size in (True, 8191, 8192.0, len(raw)):
        with pytest.raises(ValueError, match="train_bytes"):
            lt.load_subset({"dataset": "quijote", "train_bytes": size}, root)
