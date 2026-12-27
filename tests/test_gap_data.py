import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import gap_data as gd
from scripts import transfer_data as td


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    header, body, footer = b"source header\r\n", bytes(range(256))*9000, b"END\r\nfull license preserved\r\n"
    raw = header+body+footer
    spec = copy.deepcopy(gd.SOURCES["war"])
    n = len(body)
    cuts = [0, 8*n//10, 9*n//10, n]
    spec.update(bytes=len(raw), sha256=gd.sha256(raw), body_start=len(header), body_end=len(header)+n,
                body_sha256=gd.sha256(body), license_sha256=gd.sha256(footer),
                split_sha256=[gd.sha256(body[a:b]) for a,b in zip(cuts,cuts[1:])])
    monkeypatch.setitem(gd.SOURCES,"war",spec)
    gd.prepare_dataset("war",tmp_path,raw)
    return tmp_path,raw,body,footer


def test_exact_large_ordered_splits_raw_and_terms_preserved(prepared):
    root,raw,body,footer=prepared
    path=root/"war"
    assert (path/"source.txt").read_bytes()==raw
    assert (path/"LICENSE.txt").read_bytes()==footer
    assert b"".join((path/(s+".txt")).read_bytes() for s in gd.SPLITS)==body
    manifest=json.loads((path/"manifest.json").read_text())
    assert manifest["selection"]["bytes"]>2_000_000
    for left,right in zip(gd.SPLITS,gd.SPLITS[1:]):
        assert manifest["files"][left+".txt"]["source_end"]==manifest["files"][right+".txt"]["source_start"]
    receipt=gd.audit_dataset("war",root)
    assert receipt["source_sha256"]==gd.sha256(raw)
    assert sum(receipt["split_bytes"].values())==len(body)


def test_runtime_does_not_open_source_license_or_test(prepared,monkeypatch):
    root,_,body,_=prepared
    original=Path.read_bytes
    names=[]
    def guard(path):
        names.append(path.name)
        assert path.name in {"manifest.json","train.txt","validation.txt"}
        return original(path)
    monkeypatch.setattr(Path,"read_bytes",guard)
    for name in ("source.txt","test.txt","LICENSE.txt"):
        (root/"war"/name).unlink()
    arrays,metadata=gd.load_data("war",root)
    assert names==["manifest.json","train.txt","validation.txt"]
    assert set(arrays)=={"train","validation"}
    assert "test" not in metadata and len(metadata["manifest_sha256"])==64
    assert all(x.dtype==np.int64 for x in arrays.values())
    np.testing.assert_array_equal(arrays["train"],np.frombuffer(body[:8*len(body)//10],dtype=np.uint8))


@pytest.mark.parametrize("name",["train.txt","validation.txt","manifest.json"])
def test_runtime_rejects_tampering(prepared,name):
    root,*_=prepared
    p=root/"war"/name
    if name=="manifest.json":
        value=json.loads(p.read_text());value["files"]["train.txt"]["source_end"]+=1;p.write_text(json.dumps(value))
    else:
        raw=p.read_bytes();p.write_bytes(bytes([raw[0]^1])+raw[1:])
    with pytest.raises(ValueError):gd.load_data("war",root)


def test_immutable_replay_and_changed_download(prepared):
    root,raw,*_=prepared
    directory=root/"war"
    before={p.name:p.stat().st_mtime_ns for p in directory.iterdir()}
    gd.prepare_dataset("war",root,raw)
    assert before=={p.name:p.stat().st_mtime_ns for p in directory.iterdir()}
    with pytest.raises(ValueError,match="Pinned source"):gd.prepare_dataset("war",root,b"changed")
    p=directory/"test.txt";p.write_bytes(b"preserve conflict")
    with pytest.raises(ValueError,match="Pinned bytes"):gd.prepare_dataset("war",root,raw)
    assert p.read_bytes()==b"preserve conflict"


def test_new_download_drift_unknown_ids_and_isolated_registry(tmp_path):
    old=copy.deepcopy(td.SOURCES)
    with pytest.raises(ValueError,match="Pinned source"):gd.prepare_dataset("war",tmp_path,b"drift")
    assert not (tmp_path/"war").exists()
    for name in ("../escape","prose","shakespeare"):
        with pytest.raises(ValueError,match="Unknown dataset"):gd.load_data(name,tmp_path)
    assert td.SOURCES==old
    for name in gd.SOURCES:
        m=gd.expected_manifest(name)
        assert m["selection"]["bytes"]>2_000_000
        assert all(m["files"][s+".txt"]["bytes"]>2048 for s in gd.SPLITS)
        assert "translators" in m["source"] and "LICENSE.txt" in m["files"]


def test_symlinks_duplicate_json_keys_and_small_body_rejected(prepared,monkeypatch):
    root,*_=prepared
    p=root/"war"/"train.txt";p.unlink();p.symlink_to(root/"war"/"test.txt")
    with pytest.raises(ValueError,match="Symlink"):gd.load_data("war",root)
    (root/"war"/"manifest.json").write_text('{"dataset":"war","dataset":"war"}')
    with pytest.raises(ValueError,match="Duplicate JSON"):gd.load_data("war",root)
    monkeypatch.setitem(gd.SOURCES["war"],"body_end",1000)
    with pytest.raises(ValueError,match="exceed 2 MB"):gd.expected_manifest("war")
