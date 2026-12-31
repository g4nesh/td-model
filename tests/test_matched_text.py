"""Pin the new two-book calibration and keep evaluation out of the loader."""
import json
from pathlib import Path
import re

import numpy as np
import pytest

from scripts import (agent_text, cold_text, exposure_text, factor_text, gap_data, long_text,
                     matched_text as books, overnight_text, portfolio_text, regret_text,
                     retrieval_text, reversal_text, scale_text, shortlist_text, transfer_data)


def test_author_and_source_holdout():
    previous = (agent_text, cold_text, exposure_text, factor_text, gap_data, long_text,
                overnight_text, portfolio_text, regret_text, retrieval_text, reversal_text,
                scale_text, shortlist_text, transfer_data)
    assert books.DEVELOPMENT == ("stopper", "calamity")
    assert books.DEVELOPMENT + books.CONFIRMATION == books.CORPORA
    assert len(set(books.CORPORA)) == 26
    assert set(books.CORPORA).isdisjoint(name for mod in previous for name in mod.SOURCES)
    for group in (books.DEVELOPMENT, books.CONFIRMATION):
        assert len(set(group).intersection(books.FICTION)) == len(group)//2
        assert len(set(group).intersection(books.NONFICTION)) == len(group)//2
    for field in ("author", "ebook", "sha256"):
        ids = {s[field] for s in books.SOURCES.values()}
        assert len(ids) == 26
        assert ids.isdisjoint(s.get(field) for mod in previous for s in mod.SOURCES.values())
    for mod in previous:
        if hasattr(mod, "expected_manifest"):
            with pytest.raises(ValueError, match="Unknown dataset"):
                books.expected_manifest(next(iter(mod.SOURCES)))


def test_frozen_catalog_and_splits():
    prior = json.loads(cold_text.CATALOG.read_bytes())
    audit = prior["overlap_audit"]["previous_split_sha256"].copy()
    for d in prior["datasets"]:
        for k, spec in d["split_files"].items():
            audit[str(Path(prior["root"])/d["dataset"]/(k+".txt"))] = spec["sha256"]
    catalog = json.loads(books.CATALOG.read_bytes())
    assert catalog["root"] == str(books.DEFAULT_ROOT) == "data/matched-text-20261230"
    assert len(audit) == 363 and audit == catalog["overlap_audit"]["previous_split_sha256"]
    assert catalog["overlap_audit"]["minimum_span_bytes"] == 128
    assert catalog["overlap_audit"]["maximal_exact_matches"] == []
    assert tuple(r["dataset"] for r in catalog["datasets"]) == books.CORPORA
    for d in catalog["datasets"]:
        name = d["dataset"]
        assert d["partition"] == ("development" if name in books.DEVELOPMENT else "confirmation")
        assert d["genre"] == ("fiction" if name in books.FICTION else "nonfiction")
        m = books.expected_manifest(name)
        assert m["source"] == d["source"] and m["selection"] == d["selection"]
        assert d["manifest_sha256"] == books.sha256(books._json_bytes(m))
        assert d["license_sha256"] == m["files"]["LICENSE.txt"]["sha256"]
        assert d["split_files"] == {k: m["files"][k+".txt"] for k in books.SPLITS}
        a, b, c = [d["split_files"][k] for k in books.SPLITS]
        assert a["bytes"] >= 180000 and min(b["bytes"], c["bytes"]) >= 20000
        assert a["source_end"] == b["source_start"] and b["source_end"] == c["source_start"]
        assert set(map(int, d["prefix_sha256"])) == set(books.TRAIN_BYTES)
        src = d["source"]
        assert all(src[k] for k in ("title", "author", "credits", "rights"))
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", src["revision"]) and src["language"] == "English"
        i = src["ebook"]
        assert src["url"] == f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"


def test_offline_staging_and_sealed_test(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    name = books.DEVELOPMENT[0]
    raw = b"header"+bytes(range(256))*1000+b"terms"
    pieces = [raw[6:204806], raw[204806:230406], raw[230406:-5]]
    digest = books.sha256
    source = dict(books.SOURCES[name], start=6, end=len(raw)-5, bytes=len(raw),
                  sha256=digest(raw), body=digest(raw[6:-5]), license=digest(raw[-5:]),
                  splits=[digest(v) for v in pieces])
    monkeypatch.setitem(books.SOURCES, name, source)
    directory = books.DEFAULT_ROOT/name
    directory.mkdir(parents=True)
    (directory/"source.txt").write_bytes(raw)
    books.main(["--dataset", name])
    assert json.loads(capsys.readouterr().out)["datasets"] == [books.audit_dataset(name)]
    assert books.load_test(name).astype(np.uint8).tobytes() == pieces[-1]
    (directory/"test.txt").write_bytes(b"sealed")
    for n in books.TRAIN_BYTES:
        v, meta = books.load_subset(dict(dataset=name, train_bytes=n))
        assert set(v) == {"train", "validation"}
        assert v["train"].astype(np.uint8).tobytes() == pieces[0][:n]
        assert v["validation"].astype(np.uint8).tobytes() == pieces[1]
        assert meta["train"]["sha256"] == digest(pieces[0][:n])
    with pytest.raises(ValueError, match="Pinned bytes"):
        books.load_test(name)
    changed = tmp_path/"tampered.json"
    changed.write_bytes(books.CATALOG.read_bytes()+b" ")
    monkeypatch.setattr(books, "CATALOG", changed)
    with pytest.raises(ValueError, match="catalog changed"):
        books._sources()
