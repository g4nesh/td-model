"""Offline coverage of frozen corpora, nesting, staging and test isolation."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import (agent_text, exposure_text, gap_data, long_text, portfolio_text,
                     retrieval_text as rt, reversal_text, transfer_data)


CATALOG = Path(__file__).resolve().parents[1]/"catalog"


def test_catalog_and_independent_work_ids():
    prior = [s for module in (agent_text, exposure_text, gap_data, long_text,
                              portfolio_text, reversal_text, transfer_data)
             for s in module.SOURCES.values()]
    record = json.loads((CATALOG/"retrieval-text-20261229/sources.json").read_bytes())
    assert rt.CORPORA == ("bleak", "eyre", "crime", "montaigne", "iliad", "expectations")
    assert rt.TRAIN_BYTES == (60_000, 180_000)
    assert len({s["ebook"] for s in rt.SOURCES.values()}) == 6
    assert len({s["author"] for s in rt.SOURCES.values()}) == 5
    assert tuple(d["dataset"] for d in record["datasets"]) == rt.CORPORA
    for d in record["datasets"]:
        m = rt.expected_manifest(d["dataset"])
        assert d["source"] == m["source"]
        assert d["source"]["ebook"] not in {s.get("ebook") for s in prior} | {100, 1342}
        assert d["source"]["sha256"] not in {s["sha256"] for s in prior}
        assert d["manifest_sha256"] == rt.sha256(rt._json_bytes(m))
        assert d["split_files"] == {key: m["files"][key+".txt"] for key in rt.SPLITS}
        assert set(map(int, d["prefix_sha256"])) == set(rt.TRAIN_BYTES)
        selection = m["selection"]
        a, n = selection["source_start"], selection["bytes"]
        cuts = (a, a+8*n//10, a+9*n//10, selection["source_end"])
        for key, left, right in zip(rt.SPLITS, cuts[:-1], cuts[1:], strict=True):
            file = d["split_files"][key]
            assert (file["source_start"], file["source_end"], file["bytes"]) == (left, right, right-left)


def test_audit_covers_previous_collections_and_limits_repeats():
    earlier = json.loads((CATALOG/"exposure-text-20261228/sources.json").read_bytes())
    previous = earlier["overlap_audit"]["previous_split_sha256"].copy()
    for item in earlier["datasets"]:
        for key, spec in item["split_files"].items():
            previous[str(Path(earlier["root"])/item["dataset"]/(key+".txt"))] = spec["sha256"]
    audit = json.loads((CATALOG/"retrieval-text-20261229/sources.json").read_bytes())["overlap_audit"]
    assert len(previous) == 81 and previous == audit["previous_split_sha256"]
    assert audit["minimum_span_bytes"] == 128
    assert len(audit["maximal_exact_matches"]) == 59
    held_only = 0
    for match in audit["maximal_exact_matches"]:
        assert match["length"] >= 128
        assert match["first"] != match["second"]
        training_pair = False
        for side in ("first", "second"):
            assert Path(match[side]).parent == rt.DEFAULT_ROOT/"montaigne"
            if Path(match[side]).name == "train.txt":
                assert match[side+"_offset"] >= max(rt.TRAIN_BYTES)
                training_pair = True
        if not training_pair:
            held_only += 1
    assert held_only == 6


@pytest.fixture
def source(monkeypatch):
    header, body, terms = b"header\r\n", bytes(range(256))*4001, b"footer\r\n"
    raw = header + body + terms
    cuts = (0, 8*len(body)//10, 9*len(body)//10, len(body))
    spec = dict(rt.SOURCES["bleak"], start=len(header), end=len(header)+len(body), bytes=len(raw),
                sha256=rt.sha256(raw), body=rt.sha256(body), license=rt.sha256(terms),
                splits=[rt.sha256(body[a:b]) for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
    monkeypatch.setitem(rt.SOURCES, "bleak", spec)
    monkeypatch.setattr(rt, "CORPORA", ("bleak",))
    monkeypatch.setattr(rt, "_download", lambda url: pytest.fail(f"unexpected download {url}"))
    return raw, body


@pytest.mark.parametrize("mode", ["staged", "offline", "fetch"])
def test_preparation_and_reuse(tmp_path, source, monkeypatch, mode):
    raw, _ = source
    root, external = tmp_path/"data", None
    if mode == "staged":
        (root/"bleak").mkdir(parents=True)
        (root/"bleak/source.txt").write_bytes(raw)
    elif mode == "offline":
        external = tmp_path
        (external/"1023.txt").write_bytes(raw)
    else:
        monkeypatch.setattr(rt, "_download", lambda url: raw)
    result = rt.prepare_all(root, external)
    monkeypatch.setattr(rt, "_download", lambda url: pytest.fail("unnecessary fetch"))
    assert result == rt.prepare_all(root) == [rt.audit_dataset("bleak", root)]
    assert result[0]["status"] == "passed"
    assert (root/"bleak/source.txt").read_bytes() == raw


def test_train_prefixes_share_validation_and_never_open_test(tmp_path, source, monkeypatch):
    raw, body = source
    rt.prepare_dataset("bleak", tmp_path, raw)
    opened, read = [], Path.read_bytes

    def record(path):
        opened.append(path.name)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", record)
    for n in rt.TRAIN_BYTES:
        arrays, meta = rt.load_subset(dict(dataset="bleak", train_bytes=n), tmp_path)
        assert opened == ["manifest.json", "train.txt", "validation.txt"]
        opened.clear()
        assert set(arrays) == {"train", "validation"}
        assert all(a.dtype == np.int64 and a.ndim == 1 for a in arrays.values())
        assert arrays["train"].astype(np.uint8).tobytes() == body[:n]
        assert arrays["validation"].astype(np.uint8).tobytes() == body[8*len(body)//10:9*len(body)//10]
        assert meta["train"]["sha256"] == rt.sha256(body[:n])
        assert meta["train"]["parent_source_end"] == meta["validation"]["source_start"]
    assert rt.load_test("bleak", tmp_path).astype(np.uint8).tobytes() == body[9*len(body)//10:]
    assert opened == ["manifest.json", "test.txt"]


@pytest.mark.parametrize("name", ["source.txt", "manifest.json", "train.txt", "validation.txt",
                                  "test.txt", "LICENSE.txt", "ATTRIBUTION.txt"])
def test_failed_audits_do_not_overwrite_input(tmp_path, source, name):
    raw, _ = source
    rt.prepare_dataset("bleak", tmp_path, raw)
    path = tmp_path/"bleak"/name
    modified = path.read_bytes()+b"!"
    path.write_bytes(modified)
    with pytest.raises(ValueError):
        rt.prepare_all(tmp_path)
    assert path.read_bytes() == modified


def test_fail_closed_on_substitution_and_new_sizes(tmp_path, source):
    raw, _ = source
    with pytest.raises(ValueError, match="Unknown dataset"):
        rt.prepare_dataset("../bleak", tmp_path, raw)
    with pytest.raises(ValueError, match="Pinned source"):
        rt.prepare_dataset("eyre", tmp_path, raw)
    assert not (tmp_path/"eyre").exists()
    rt.prepare_dataset("bleak", tmp_path, raw)
    for size in (True, 60_000., 0, 180_001, 540_000):
        with pytest.raises(ValueError, match="train_bytes"):
            rt.load_subset(dict(dataset="bleak", train_bytes=size), tmp_path)
    link = tmp_path/"bleak/validation.txt"
    link.rename(tmp_path/"previous.txt")
    link.symlink_to(tmp_path/"previous.txt")
    with pytest.raises(ValueError, match="Symlink"):
        rt.load_subset(dict(dataset="bleak", train_bytes=60_000), tmp_path)
