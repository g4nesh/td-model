"""New-book independence, offline staging, split integrity and telemetry isolation."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import (agent_text, exposure_text, gap_data, long_text, portfolio_text,
                     retrieval_text, reversal_text, scale_text as st, transfer_data)


def test_overlap_receipt_covers_all_previous_splits():
    catalog = Path(__file__).resolve().parents[1]/"catalog"
    prior = json.loads((catalog/"retrieval-text-20261229/sources.json").read_bytes())
    record = json.loads((catalog/"scale-text-20261229/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for split, info in item["split_files"].items():
            previous[str(Path(prior["root"])/item["dataset"]/(split+".txt"))] = info["sha256"]
    audit = record["overlap_audit"]
    assert len(previous) == 99 and previous == audit["previous_split_sha256"]
    assert audit["minimum_span_bytes"] == 128 and audit["maximal_exact_matches"] == []
    assert record["root"] == str(st.DEFAULT_ROOT)
    assert tuple(item["dataset"] for item in record["datasets"]) == st.CORPORA
    for item in record["datasets"]:
        m = st.expected_manifest(item["dataset"])
        assert item["source"] == m["source"]
        assert item["manifest_sha256"] == st.sha256(st._json_bytes(m))
        assert item["split_files"] == {key: m["files"][key+".txt"] for key in st.SPLITS}
        assert set(map(int, item["prefix_sha256"])) == set(st.TRAIN_BYTES)


def test_pinned_works_are_new_and_large_enough():
    old = [s for module in (agent_text, exposure_text, gap_data, long_text, portfolio_text,
                            retrieval_text, reversal_text, transfer_data)
           for s in module.SOURCES.values()]
    assert st.CORPORA == ("dracula", "littlewomen", "vanity", "womanwhite", "cabin", "northsouth")
    assert st.TRAIN_BYTES == (60_000, 180_000)
    for key in ("author", "ebook", "sha256"):
        values = {s[key] for s in st.SOURCES.values()}
        assert len(values) == 6
        assert values.isdisjoint(s.get(key) for s in old)
    assert {s["ebook"] for s in st.SOURCES.values()}.isdisjoint({100, 1342, 158, 815})
    for name in st.CORPORA:
        m = st.expected_manifest(name)
        start = m["selection"]["source_start"]
        n = m["selection"]["bytes"]
        boundaries = [start, start + 8*n//10, start + 9*n//10, start+n]
        for split, a, b in zip(st.SPLITS, boundaries[:-1], boundaries[1:], strict=True):
            info = m["files"][split+".txt"]
            assert (info["source_start"], info["source_end"], info["bytes"]) == (a, b, b-a)
            assert b-a >= (max(st.TRAIN_BYTES) if split == "train" else 75_000)


@pytest.fixture
def fixture_book(monkeypatch):
    # No network, prior archives, or real training/test bytes needed.
    header, body, terms = b"header\r\n", bytes(range(256))*3907, b"terms\r\n"
    raw = header+body+terms
    cuts = (0, 8*len(body)//10, 9*len(body)//10, len(body))
    parts = [body[a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    spec = dict(st.SOURCES["dracula"], start=len(header), end=len(header)+len(body), bytes=len(raw),
                sha256=st.sha256(raw), body=st.sha256(body), license=st.sha256(terms),
                splits=[st.sha256(b) for b in parts])
    monkeypatch.setitem(st.SOURCES, "dracula", spec)
    monkeypatch.setattr(st, "_download", lambda _: pytest.fail("unexpected network access"))
    return raw, parts


@pytest.mark.parametrize("mode", ["offline", "staged", "https"])
def test_prepare_once_and_verify_one_work(tmp_path, monkeypatch, fixture_book, mode, capsys):
    raw, _ = fixture_book
    root = tmp_path/"data"
    args = ["--dataset", "dracula", "--root", str(root)]
    extra = []
    if mode == "offline":
        (tmp_path/"345.txt").write_bytes(raw)
        extra = ["--source-dir", str(tmp_path)]
    elif mode == "staged":
        (root/"dracula").mkdir(parents=True)
        (root/"dracula/source.txt").write_bytes(raw)
    else:
        monkeypatch.setattr(st, "_download", lambda _: raw)
    st.main(args + extra)
    receipt = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(st, "_download", lambda _: pytest.fail("unnecessary download"))
    assert receipt["datasets"] == st.prepare_all(root, datasets=["dracula"])
    st.main(args + ["--verify-only"])
    assert json.loads(capsys.readouterr().out) == receipt
    assert {d.name for d in root.iterdir()} == {"dracula"}


def test_nested_prefixes_and_isolated_holdout(tmp_path, fixture_book, monkeypatch):
    raw, (train, validation, test) = fixture_book
    st.prepare_dataset("dracula", tmp_path, raw)
    opened, read = [], Path.read_bytes

    def record(path):
        opened.append(path.name)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", record)
    for size in st.TRAIN_BYTES:
        arrays, meta = st.load_subset(dict(dataset="dracula", train_bytes=size), tmp_path)
        assert opened == ["manifest.json", "train.txt", "validation.txt"]
        opened.clear()
        assert arrays["train"].astype(np.uint8).tobytes() == train[:size]
        assert arrays["validation"].astype(np.uint8).tobytes() == validation
        assert meta["train"]["sha256"] == st.sha256(train[:size])
        assert meta["train"]["parent_sha256"] == st.sha256(train)
        assert meta["train"]["parent_source_end"] == meta["validation"]["source_start"]
    assert st.load_test("dracula", tmp_path).astype(np.uint8).tobytes() == test
    assert opened == ["manifest.json", "test.txt"]
    for size in (True, 60_000., -1, 180_001, 540_000):
        with pytest.raises(ValueError, match="train_bytes"):
            st.load_subset(dict(dataset="dracula", train_bytes=size), tmp_path)


@pytest.mark.parametrize("name", ["source.txt", "manifest.json", "train.txt", "validation.txt",
                                  "test.txt", "LICENSE.txt", "ATTRIBUTION.txt"])
def test_corruption_fails_without_overwriting_input(tmp_path, fixture_book, name):
    raw, _ = fixture_book
    st.prepare_dataset("dracula", tmp_path, raw)
    path = tmp_path/"dracula"/name
    changed = path.read_bytes()+b"!"
    path.write_bytes(changed)
    with pytest.raises(ValueError):
        st.prepare_dataset("dracula", tmp_path)
    assert path.read_bytes() == changed


def test_reject_substitutions(tmp_path, fixture_book):
    raw, _ = fixture_book
    with pytest.raises(ValueError, match="Unknown dataset"):
        st.prepare_dataset("../dracula", tmp_path, raw)
    with pytest.raises(ValueError, match="Pinned source"):
        st.prepare_dataset("cabin", tmp_path, raw)
    assert not (tmp_path/"cabin").exists()
    (tmp_path/"dracula").mkdir()
    source = tmp_path/"345.txt"
    source.write_bytes(raw)
    (tmp_path/"dracula/source.txt").symlink_to(source)
    with pytest.raises(ValueError, match="Symlink"):
        st.prepare_dataset("dracula", tmp_path)
