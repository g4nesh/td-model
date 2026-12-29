"""Integrity checks for the factorial supplement's isolated nonfiction inputs."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import (agent_text, exposure_text, factor_text as ft, gap_data, long_text,
                     portfolio_text, retrieval_text, reversal_text, scale_text, transfer_data)


def test_factor_catalog_and_original_catalog_coexist():
    previous = (agent_text, exposure_text, gap_data, long_text, portfolio_text,
                retrieval_text, reversal_text, scale_text, transfer_data)
    assert ft.CORPORA == ("mississippi", "south")
    assert ft.TRAIN_BYTES == (60_000, 180_000)
    assert ft.DEFAULT_ROOT == Path("data/factor-text-20261229")
    assert scale_text.DEFAULT_ROOT == Path("data/scale-text-20261229")
    assert scale_text.expected_manifest("dracula")["source"]["ebook"] == 345
    with pytest.raises(ValueError, match="Unknown dataset"):
        scale_text.expected_manifest("south")
    with pytest.raises(ValueError, match="Unknown dataset"):
        ft.expected_manifest("dracula")
    for key in ("author", "ebook", "sha256"):
        values = {s[key] for s in ft.SOURCES.values()}
        assert len(values) == 2
        assert values.isdisjoint(s.get(key) for mod in previous for s in mod.SOURCES.values())
    assert {s["ebook"] for s in ft.SOURCES.values()} == {245, 5199}


def test_full_split_coverage_and_source_pins():
    catalog = Path(__file__).resolve().parents[1]/"catalog"
    prior = json.loads((catalog/"scale-text-20261229/sources.json").read_bytes())
    record = json.loads((catalog/"factor-text-20261229/sources.json").read_bytes())
    previous = prior["overlap_audit"]["previous_split_sha256"].copy()
    assert len(previous) == 99
    for item in prior["datasets"]:
        for key, spec in item["split_files"].items():
            previous[str(Path(prior["root"])/item["dataset"]/(key+".txt"))] = spec["sha256"]
    audit = record["overlap_audit"]
    assert len(previous) == 117 and previous == audit["previous_split_sha256"]
    assert audit["minimum_span_bytes"] == 128 and audit["maximal_exact_matches"] == []
    assert record["root"] == str(ft.DEFAULT_ROOT)
    assert tuple(item["dataset"] for item in record["datasets"]) == ft.CORPORA
    for item in record["datasets"]:
        m = ft.expected_manifest(item["dataset"])
        assert item["source"] == m["source"]
        assert item["manifest_sha256"] == ft.sha256(ft._json_bytes(m))
        assert item["split_files"] == {s: m["files"][s+".txt"] for s in ft.SPLITS}
        assert set(map(int, item["prefix_sha256"])) == set(ft.TRAIN_BYTES)


def test_staging_default_root_and_test_isolation(tmp_path, monkeypatch, capsys):
    # Exercise the real entry points without network or archive access.
    monkeypatch.chdir(tmp_path)
    body = bytes(range(256))*4000
    raw = b"header"+body+b"terms"
    parts = (body[:819200], body[819200:921600], body[921600:])
    spec = dict(ft.SOURCES["south"], start=6, end=6+len(body), bytes=len(raw),
                sha256=ft.sha256(raw), body=ft.sha256(body), license=ft.sha256(b"terms"),
                splits=[ft.sha256(p) for p in parts])
    monkeypatch.setitem(ft.SOURCES, "south", spec)
    directory = ft.DEFAULT_ROOT/"south"
    directory.mkdir(parents=True)
    (directory/"source.txt").write_bytes(raw)
    ft.main(["--dataset", "south"])
    assert json.loads(capsys.readouterr().out)["datasets"] == ft.prepare_all(datasets=["south"])
    assert ft.prepare_dataset("south") == ft.audit_dataset("south")
    arrays, _ = ft.load_data("south")
    assert set(arrays) == {"train", "validation"}
    assert ft.load_test("south").astype(np.uint8).tobytes() == parts[2]
    (directory/"test.txt").write_bytes(b"changed")
    for size in ft.TRAIN_BYTES:
        x, meta = ft.load_subset(dict(dataset="south", train_bytes=size))
        assert x["train"].astype(np.uint8).tobytes() == body[:size]
        assert x["validation"].astype(np.uint8).tobytes() == parts[1]
        assert meta["train"]["sha256"] == ft.sha256(body[:size])
    with pytest.raises(ValueError, match="Pinned bytes"):
        ft.load_test("south")
    with pytest.raises(ValueError, match="Pinned bytes"):
        ft.audit_dataset("south")
