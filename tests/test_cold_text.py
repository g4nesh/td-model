"""Check the cold-start split, shared holdout and historical author boundary."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import (agent_text, exposure_text, factor_text, gap_data, long_text, portfolio_text,
                     regret_text, retrieval_text, reversal_text, scale_text, shortlist_text, overnight_text,
                     cold_text as books,
                     transfer_data)


def test_new_works_and_independent_catalogs():
    previous = (agent_text, exposure_text, factor_text, gap_data, long_text, portfolio_text,
                regret_text, retrieval_text, reversal_text, scale_text, shortlist_text, overnight_text, transfer_data)
    assert books.CORPORA[::2] == books.FICTION
    assert books.CORPORA[1::2] == books.NONFICTION
    assert len(books.FICTION) == len(books.NONFICTION) == 13
    assert books.DEVELOPMENT + books.CONFIRMATION == books.CORPORA
    assert len(books.DEVELOPMENT) == 2 and len(books.CONFIRMATION) == 24
    assert set(books.DEVELOPMENT).isdisjoint(books.CONFIRMATION)
    for group in (books.DEVELOPMENT, books.CONFIRMATION):
        assert len(set(group).intersection(books.FICTION)) == len(group)//2
    assert books.TRAIN_BYTES == (60_000, 105_000, 180_000)
    assert books.DEFAULT_ROOT == Path("data/cold-text-20261230")
    for old in (scale_text, factor_text, regret_text, shortlist_text, overnight_text):
        with pytest.raises(ValueError, match="Unknown dataset"):
            old.expected_manifest("pioneers")
        with pytest.raises(ValueError, match="Unknown dataset"):
            books.expected_manifest(old.CORPORA[0])
    for field in ("ebook", "sha256", "author"):
        values = {s[field] for s in books.SOURCES.values()}
        assert len(values) == 26
        assert values.isdisjoint(s.get(field) for mod in previous for s in mod.SOURCES.values())


def test_catalog_covers_every_preceding_split():
    catalog = Path(__file__).resolve().parents[1]/"catalog"
    prior = json.loads((catalog/"overnight-text-20261230/sources.json").read_bytes())
    record = json.loads((catalog/"cold-text-20261230/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    for item in prior["datasets"]:
        for split, info in item["split_files"].items():
            previous[str(Path(prior["root"])/item["dataset"]/(split+".txt"))] = info["sha256"]
    audit = record["overlap_audit"]
    assert len(previous) == 285 and previous == audit["previous_split_sha256"]
    assert audit["minimum_span_bytes"] == 128 and audit["maximal_exact_matches"] == []
    assert record["root"] == str(books.DEFAULT_ROOT)
    assert tuple(d["dataset"] for d in record["datasets"]) == books.CORPORA
    for d in record["datasets"]:
        m = books.expected_manifest(d["dataset"])
        assert d["genre"] == ("fiction" if d["dataset"] in books.FICTION else "nonfiction")
        assert d["partition"] == ("development" if d["dataset"] in books.DEVELOPMENT else "confirmation")
        assert d["selection"] == m["selection"]
        assert d["license_sha256"] == m["files"]["LICENSE.txt"]["sha256"]
        assert d["source"] == m["source"]
        assert all(d["source"][k] for k in ("credits", "rights", "author", "title", "revision"))
        i = d["source"]["ebook"]
        assert d["source"]["url"] == f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
        assert d["source"]["rights_url"] == f"https://www.gutenberg.org/ebooks/{i}"
        assert d["manifest_sha256"] == books.sha256(books._json_bytes(m))
        assert d["split_files"] == {s: m["files"][s+".txt"] for s in books.SPLITS}
        assert set(map(int, d["prefix_sha256"])) == set(books.TRAIN_BYTES)
        assert len(set(d["prefix_sha256"].values())) == len(books.TRAIN_BYTES)
        a, b, c = [d["split_files"][s] for s in books.SPLITS]
        assert a["bytes"] >= max(books.TRAIN_BYTES)
        assert b["bytes"] >= 20_000 and c["bytes"] >= 20_000
        assert a["source_end"] == b["source_start"] and b["source_end"] == c["source_start"]


def test_nested_prefixes_share_holdout_and_do_not_read_test(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    body = bytes(range(256))*1000
    raw = b"header"+body+b"terms"
    parts = (body[:204800], body[204800:230400], body[230400:])
    spec = dict(books.SOURCES["pioneers"], start=6, end=6+len(body), bytes=len(raw),
                sha256=books.sha256(raw), body=books.sha256(body), license=books.sha256(b"terms"),
                splits=[books.sha256(p) for p in parts])
    monkeypatch.setitem(books.SOURCES, "pioneers", spec)
    folder = books.DEFAULT_ROOT/"pioneers"
    folder.mkdir(parents=True)
    (folder/"source.txt").write_bytes(raw)
    books.main(["--dataset", "pioneers"])
    assert json.loads(capsys.readouterr().out)["datasets"] == books.prepare_all(datasets=["pioneers"])
    assert books.prepare_dataset("pioneers") == books.audit_dataset("pioneers")
    assert books.load_test("pioneers").astype(np.uint8).tobytes() == parts[2]
    (folder/"test.txt").write_bytes(b"changed")
    for n in books.TRAIN_BYTES:
        x, meta = books.load_subset(dict(dataset="pioneers", train_bytes=n))
        assert set(x) == {"train", "validation"}
        assert x["train"].astype(np.uint8).tobytes() == body[:n]
        assert x["validation"].astype(np.uint8).tobytes() == parts[1]
        assert meta["train"]["sha256"] == books.sha256(body[:n])
    for n in (104_999, 105_000.0, 180_001):
        with pytest.raises(ValueError, match="Invalid train_bytes"):
            books.load_subset(dict(dataset="pioneers", train_bytes=n))
    with pytest.raises(ValueError, match="Pinned bytes"):
        books.load_test("pioneers")
    with pytest.raises(ValueError, match="Pinned bytes"):
        books.audit_dataset("pioneers")


def test_fields_and_split_sizes_are_pinned(monkeypatch, tmp_path):
    path = tmp_path/"changed.json"
    path.write_bytes(books.CATALOG.read_bytes() + b" ")
    monkeypatch.setattr(books, "CATALOG", path)
    with pytest.raises(ValueError, match="catalog changed"):
        books._sources()
    spec = dict(books.SOURCES["freckles"], start=20, end=218000)
    monkeypatch.setitem(books.SOURCES, "freckles", spec)
    with pytest.raises(ValueError, match="insufficient bytes"):
        books.expected_manifest("freckles")
