"""Offline browser bundle checks. No model execution, downloads or publication."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
from importlib.util import find_spec
from unittest import SkipTest

import pytest

if find_spec("zstandard") is None:
    raise SkipTest("Archive tests need the sync extra")
from scripts import agent_snapshot as snap


@pytest.fixture
def tree(tmp_path, monkeypatch):
    # Isolate the transport from the pinned corpus test in test_agent_text.
    monkeypatch.setattr(snap.agent_text, "CORPORA", ())
    monkeypatch.setattr(snap, "PART_SIZE", 1024)
    pod, target = tmp_path / "pod", tmp_path / "target"
    target.mkdir()
    run, data = (pod / name for name in snap.ROOTS)
    run.mkdir(parents=True)
    (run / "profiles").mkdir()
    (run / "profiles/startup.log").write_text("started\n")
    (run / "gpu0.lock").touch()
    (run / "predictions.json").write_text('{"prompt":"Try several rates."}\n')
    (run / "qwen.json").write_text('{"sha256":{"model-00001.safetensors":"fake"}}\n')
    with zipfile.ZipFile(run / "checkpoint.pt", "x") as z:
        z.writestr("archive/data.pkl", b"fixture")
        z.writestr("archive/data/0", bytes.fromhex(hashlib.shake_256(b"trial").hexdigest(8192)))
    data.mkdir(parents=True)
    (data / "train.txt").write_text("fixture")
    (pod / "runs/unrelated.py").write_text("ignored")
    (pod / "data/random.safetensors").write_bytes(b"excluded")
    return pod, target


def test_manifest_order_matches_sibling_file_and_folder(tree, tmp_path):
    pod, target = tree
    (pod / snap.ROOTS[0] / "profiles.json").write_text("{}")
    receipt = snap.pack(pod, tmp_path)
    restored = snap.receive(target, Path(receipt["bundle"]), receipt["sha256"])
    assert restored["files_verified"] == 7


def test_browser_roundtrip_no_second_archive(tree, tmp_path):
    pod, target = tree
    receipt = snap.pack(pod, tmp_path)
    bundle = Path(receipt["bundle"])
    assert receipt["sha256"] == snap.archive.sha(bundle)
    assert receipt["files"] == 6 and receipt["checkpoints"] == 1
    assert bundle.parent.joinpath("pack.log").is_file()
    assert set(p.name for p in bundle.parent.joinpath("parts").glob("*.json")) == {
        *snap.NAMES, "restore-receipt.json"}
    with zipfile.ZipFile(bundle) as z:
        assert all(m.compress_type == zipfile.ZIP_STORED for m in z.infolist())
        assert len(z.namelist()) > 4
    with pytest.raises(ValueError, match="Receive this bundle first"):
        snap.stream_part(target, bundle, "experiments.tar.zst.part-0000", io.BytesIO())
    first = snap.receive(target, bundle, receipt["sha256"])
    assert first["files_created"] == first["files_verified"] == 6
    assert snap.inventory(target) == snap.inventory(pod)
    assert not list(target.rglob("*.part-*"))
    assert not (target / "runs/unrelated.py").exists()
    assert not (target / "data/random.safetensors").exists()
    index = target / "catalog/artifact_snapshots"
    manifest = json.loads((index / snap.NAMES[0]).read_bytes())
    full = hashlib.sha256()
    for p in manifest["parts"]:
        out = io.BytesIO()
        snap.stream_part(target, bundle, p["name"], out)
        full.update(out.getvalue())
        assert hashlib.sha256(out.getvalue()).hexdigest() == p["sha256"]
    assert full.hexdigest() == manifest["archive_sha256"]
    again = snap.receive(target, bundle, receipt["sha256"])
    assert again["files_created"] == 0 and again["receipt"] != first["receipt"]


@pytest.mark.parametrize("name,data", [
    ("startup.log", b"token=unsafe"),
    ("startup.err", b"A" * (1024**2-7) + b" password=unsafe"),
    ("test.json", b'{"api_key":"unsafe"}'),
    ("run.lock", b"active"),
    ("settings.py", b""),
    ("weights.safetensors", b""),
    (".env", b""),
    ("id_ed25519.txt", b""),
])
def test_forbidden_input_and_fresh_retry(tree, tmp_path, name, data):
    pod, _ = tree
    unwanted = pod / snap.ROOTS[0] / name
    unwanted.write_bytes(data)
    with pytest.raises(ValueError):
        snap.pack(pod, tmp_path)
    assert unwanted.read_bytes() == data
    assert not list(tmp_path.rglob("*.zip"))
    log, = tmp_path.glob("*/pack.log")
    assert "Failed" in log.read_text()
    unwanted.rename(tmp_path / "excluded")
    fresh = snap.pack(pod, tmp_path)
    assert Path(fresh["bundle"]).parent != log.parent


def test_reject_links_and_content_inside_checkpoint(tree):
    pod, _ = tree
    run = pod / snap.ROOTS[0]
    with zipfile.ZipFile(run / "bad.pt", "x") as z:
        z.writestr("archive/data.pkl", b"fixture")
        z.writestr("archive/data/0", b"\x00token=unsafe\x00")
    with pytest.raises(ValueError, match="Possible secret"):
        snap.inventory(pod)
    (run / "bad.pt").rename(pod / "outside.pt")
    (run / "link.pt").symlink_to(pod / "outside.pt")
    with pytest.raises(ValueError, match="Symlink"):
        snap.inventory(pod)


def test_reject_changed_source_and_wrong_bundle(tree, tmp_path, monkeypatch):
    pod, target = tree
    path = pod / snap.ROOTS[0] / "predictions.json"
    pack = snap.archive.pack

    def tamper(*args):
        result = pack(*args)
        path.write_text("changed")
        return result

    monkeypatch.setattr(snap.archive, "pack", tamper)
    with pytest.raises((ValueError, FileExistsError)):
        snap.pack(pod, tmp_path)
    monkeypatch.setattr(snap.archive, "pack", pack)
    result = snap.pack(pod, tmp_path)
    bundle = Path(result["bundle"])
    with pytest.raises(ValueError, match="Bundle SHA256 mismatch"):
        snap.receive(target, bundle, "0" * 64)
    assert not list(target.iterdir())
    dest = target / snap.ROOTS[0] / "predictions.json"
    dest.parent.mkdir(parents=True)
    dest.write_text("mine")
    with pytest.raises(FileExistsError, match="preserved"):
        snap.receive(target, bundle, result["sha256"])
    assert dest.read_text() == "mine"
    assert not (target / "catalog").exists()


def test_conflicting_catalog_and_unsafe_paths(tree, tmp_path, monkeypatch):
    pod, target = tree
    result = snap.pack(pod, tmp_path)
    bundle = Path(result["bundle"])
    for name in ("data/other/file.txt", "../runs/" + snap.TAG + "/file.txt",
                 f"runs/{snap.TAG}/../file.txt", f"runs/{snap.TAG}//escape.json"):
        with pytest.raises(ValueError):
            snap._safe(name, 0)
    monkeypatch.setattr(snap, "RESERVE", 1 << 70)
    with pytest.raises(ValueError, match="free bytes"):
        snap.receive(target, bundle, result["sha256"])
    assert not list(target.iterdir())
    catalog = target / "catalog/artifact_snapshots" / snap.NAMES[0]
    catalog.parent.mkdir(parents=True)
    catalog.write_text("immutable")
    with pytest.raises(ValueError, match="Catalog conflict"):
        snap.receive(target, bundle, result["sha256"])
    assert catalog.read_text() == "immutable"
    assert not (target / "runs").exists()


def test_duplicate_inodes_are_stored_as_independent_members(tree, tmp_path):
    pod, target = tree
    run = pod / snap.ROOTS[0]
    os.link(run / "checkpoint.pt", run / "repeat.pt")
    result = snap.pack(pod, tmp_path)
    snap.receive(target, Path(result["bundle"]), result["sha256"])
    restored = target / snap.ROOTS[0]
    assert not (restored / "checkpoint.pt").samefile(restored / "repeat.pt")
