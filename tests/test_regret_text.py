"""Check the six-work elimination study's isolated, three-size text contract."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import (agent_text, exposure_text, factor_text, gap_data, long_text, portfolio_text,
                     regret_text as books, retrieval_text, reversal_text, scale_text, transfer_data)


def test_new_works_and_independent_catalogs():
    previous = (agent_text, exposure_text, factor_text, gap_data, long_text, portfolio_text,
                retrieval_text, reversal_text, scale_text, transfer_data)
    assert books.CORPORA == ("mansfield", "leviathan", "tono", "history", "island", "republic")
    assert [s["ebook"] for s in books.SOURCES.values()] == [141, 3207, 718, 7142, 1268, 1497]
    assert books.TRAIN_BYTES == (60_000, 105_000, 180_000)
    assert books.DEFAULT_ROOT == Path("data/regret-text-20261229")
    for old in (scale_text, factor_text):
        assert old.TRAIN_BYTES == (60_000, 180_000)
        with pytest.raises(ValueError, match="Unknown dataset"):
            old.expected_manifest("mansfield")
        with pytest.raises(ValueError, match="Unknown dataset"):
            books.expected_manifest(old.CORPORA[0])
    authors = {s["author"] for s in books.SOURCES.values()}
    assert len(authors) == 6
    # Mansfield Park is fresh. One earlier study used Pride and Prejudice.
    assert authors.intersection(s.get("author") for mod in previous
                                for s in mod.SOURCES.values()) == {"Jane Austen"}
    assert transfer_data.SOURCES["prose"]["title"].startswith("Pride and Prejudice")
    for field in ("ebook", "sha256"):
        values = {s[field] for s in books.SOURCES.values()}
        assert len(values) == 6
        assert values.isdisjoint(s.get(field) for mod in previous for s in mod.SOURCES.values())


def test_catalog_covers_every_preceding_split():
    catalog = Path(__file__).resolve().parents[1]/"catalog"
    prior = json.loads((catalog/"factor-text-20261229/sources.json").read_bytes())
    record = json.loads((catalog/"regret-text-20261229/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for split, info in item["split_files"].items():
            previous[str(Path(prior["root"])/item["dataset"]/(split+".txt"))] = info["sha256"]
    audit = record["overlap_audit"]
    assert len(previous) == 123 and previous == audit["previous_split_sha256"]
    assert audit["minimum_span_bytes"] == 128 and audit["maximal_exact_matches"] == []
    assert record["root"] == str(books.DEFAULT_ROOT)
    assert tuple(d["dataset"] for d in record["datasets"]) == books.CORPORA
    for d in record["datasets"]:
        m = books.expected_manifest(d["dataset"])
        assert d["source"] == m["source"]
        assert d["manifest_sha256"] == books.sha256(books._json_bytes(m))
        assert d["split_files"] == {s: m["files"][s+".txt"] for s in books.SPLITS}
        assert set(map(int, d["prefix_sha256"])) == set(books.TRAIN_BYTES)
        assert len(set(d["prefix_sha256"].values())) == len(books.TRAIN_BYTES)
        a, b, c = [d["split_files"][s] for s in books.SPLITS]
        assert a["bytes"] >= max(books.TRAIN_BYTES)
        assert a["source_end"] == b["source_start"] and b["source_end"] == c["source_start"]


def test_nested_prefixes_share_holdout_and_do_not_read_test(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    body = bytes(range(256))*4000
    raw = b"header"+body+b"terms"
    parts = (body[:819200], body[819200:921600], body[921600:])
    spec = dict(books.SOURCES["tono"], start=6, end=6+len(body), bytes=len(raw),
                sha256=books.sha256(raw), body=books.sha256(body), license=books.sha256(b"terms"),
                splits=[books.sha256(p) for p in parts])
    monkeypatch.setitem(books.SOURCES, "tono", spec)
    folder = books.DEFAULT_ROOT/"tono"
    folder.mkdir(parents=True)
    (folder/"source.txt").write_bytes(raw)
    books.main(["--dataset", "tono"])
    assert json.loads(capsys.readouterr().out)["datasets"] == books.prepare_all(datasets=["tono"])
    assert books.prepare_dataset("tono") == books.audit_dataset("tono")
    assert books.load_test("tono").astype(np.uint8).tobytes() == parts[2]
    (folder/"test.txt").write_bytes(b"changed")
    for n in books.TRAIN_BYTES:
        x, meta = books.load_subset(dict(dataset="tono", train_bytes=n))
        assert set(x) == {"train", "validation"}
        assert x["train"].astype(np.uint8).tobytes() == body[:n]
        assert x["validation"].astype(np.uint8).tobytes() == parts[1]
        assert meta["train"]["sha256"] == books.sha256(body[:n])
    for n in (104_999, 105_000.0, 180_001):
        with pytest.raises(ValueError, match="Invalid train_bytes"):
            books.load_subset(dict(dataset="tono", train_bytes=n))
    with pytest.raises(ValueError, match="Pinned bytes"):
        books.load_test("tono")
    with pytest.raises(ValueError, match="Pinned bytes"):
        books.audit_dataset("tono")
