"""Offline checks for multipart Jupyter transfers and low-space verification."""
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
from unittest import SkipTest
import zipfile

import pytest

if find_spec("zstandard") is None:
    raise SkipTest("Archive tests need the sync extra")
from scripts import exposure_snapshot as snap


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(snap.exposure_text, "CORPORA", ())
    monkeypatch.setattr(snap, "PART_SIZE", 1024)
    pod, mac = tmp_path / "pod", tmp_path / "mac"
    mac.mkdir()
    run, data = (pod / name for name in snap.ROOTS)
    run.mkdir(parents=True)
    (run / "profiles").mkdir()
    (run / "profiles/startup.log").write_text("started\n")
    (run / "profiles.json").write_text("{}")
    (run / "gpu0.lock").touch()
    (run / "bad.failed.json").write_text('{"reason":"timeout"}')
    with zipfile.ZipFile(run / "checkpoint.pt", "x") as z:
        z.writestr("archive/data.pkl", b"fixture")
        z.writestr("archive/data/0", hashlib.shake_256(b"trial").digest(8192))
    data.mkdir(parents=True)
    (data / "train.txt").write_text("fixture")
    (pod / "runs/unrelated.json").write_text("ignored")
    (pod / "data/random.safetensors").write_bytes(b"excluded")
    return pod, mac


def test_export_and_stream_without_duplicate(tree, tmp_path):
    pod, mac = tree
    parent = tmp_path / "private files"
    parent.mkdir()
    previous = snap.archive.CHUNK
    receipt = snap.pack(pod, parent, tmp_path)
    assert snap.archive.CHUNK == previous
    directory = Path(receipt["directory"])
    assert not list(tmp_path.rglob("*.zip")) and not list(parent.glob(".exposure-stage-*"))
    assert not list(tmp_path.rglob("experiments.tar.zst"))
    assert (directory / "index.html").is_file()
    assert receipt["files"] == 6 and receipt["checkpoints"] == 1
    assert len(receipt["assets"]) > 3
    assert receipt["index"].startswith("/files/private%20files/")
    assert receipt == json.loads((directory / "export.json").read_bytes())
    for asset in receipt["assets"]:
        assert asset["url"] in (directory / "index.html").read_text()
        file = directory / asset["name"]
        assert file.stat().st_size == asset["bytes"]
        assert snap.archive.sha(file) == asset["sha256"]
        if asset["name"] not in snap.NAMES:
            assert 0 < asset["bytes"] <= snap.PART_SIZE
    result = snap.verify(mac, directory, receipt["sha256"])
    assert result["files_verified"] == 6 and result["files_created"] == 0
    assert not list(mac.iterdir())
    snap.verify(mac, directory, receipt["sha256"], catalog=True)
    assert {p.name for p in mac.rglob("*") if p.is_file()} == set(snap.NAMES)
    assert snap.verify(mac, directory, receipt["sha256"], restore=True)["files_created"] == 6
    assert snap.inventory(mac) == snap.inventory(pod)
    assert not (mac / "runs/unrelated.json").exists()
    assert not (mac / "data/random.safetensors").exists()
    assert snap.verify(mac, directory, receipt["sha256"], restore=True)["files_created"] == 0


@pytest.mark.parametrize("fault", ["digest", "manifest", "part", "missing", "link"])
def test_fail_closed_before_catalog_or_restore(tree, tmp_path, fault):
    pod, mac = tree
    receipt = snap.pack(pod, tmp_path)
    directory = Path(receipt["directory"])
    digest = receipt["sha256"]
    path = directory / receipt["assets"][-1]["name"]
    if fault == "digest":
        digest = "0" * 64
    elif fault == "manifest":
        (directory / snap.NAMES[1]).write_text("{}")
    elif fault == "part":
        path.write_bytes(bytes(b ^ 1 for b in path.read_bytes()))
    else:
        moved = path.rename(tmp_path / "outside")
        if fault == "link":
            path.symlink_to(moved)
    for restore in (False, True):
        with pytest.raises(ValueError):
            snap.verify(mac, directory, digest, catalog=True, restore=restore)
        assert not list(mac.iterdir())


def test_conflicts_and_repeated_inodes(tree, tmp_path):
    pod, mac = tree
    run = pod / snap.ROOTS[0]
    os.link(run / "checkpoint.pt", run / "repeat.pt")
    receipt = snap.pack(pod, tmp_path)
    directory = Path(receipt["directory"])
    dest = mac / snap.ROOTS[0] / "profiles.json"
    dest.parent.mkdir(parents=True)
    dest.write_text("mine")
    with pytest.raises(FileExistsError):
        snap.verify(mac, directory, receipt["sha256"], restore=True)
    assert dest.read_text() == "mine" and not (mac / "catalog").exists()
    index = mac / "catalog/artifact_snapshots" / snap.NAMES[0]
    index.parent.mkdir(parents=True)
    index.write_text("reserved")
    with pytest.raises(ValueError, match="Catalog conflict"):
        snap.verify(mac, directory, receipt["sha256"], catalog=True)
    assert index.read_text() == "reserved"


def test_scanned_report_outputs(tree, tmp_path):
    pod, _ = tree
    report = pod / snap.ROOTS[0] / "report"
    report.mkdir()
    for name in ("README.md", "decisions.csv", "metrics.csv"):
        (report / name).write_text("fixture")
    assert snap.pack(pod, tmp_path)["files"] == 9
    (report / "metrics.csv").write_text("password=unsafe")
    with pytest.raises(ValueError, match="Possible secret"):
        snap.inventory(pod)


def test_bad_source_or_changed_original(tree, tmp_path, monkeypatch):
    pod, _ = tree
    run = pod / snap.ROOTS[0]
    with pytest.raises(ValueError, match="inside source"):
        snap.pack(pod, run)
    log = run / "profiles/startup.log"
    log.write_text("password=not_a_real_credential")
    with pytest.raises(ValueError, match="Possible secret"):
        snap.pack(pod, tmp_path)
    log.write_text("normal")
    original = snap.archive.pack

    def change(*args):
        original(*args)
        log.write_text("late write")

    monkeypatch.setattr(snap.archive, "pack", change)
    with pytest.raises(ValueError, match="Source changed"):
        snap.pack(pod, tmp_path)
    assert not list(tmp_path.rglob("export.json"))
    assert log.read_text() == "late write"


def test_cli(tree, tmp_path, monkeypatch, capsys):
    pod, mac = tree
    monkeypatch.chdir(pod)
    snap.main(["pack", "--output-parent", str(tmp_path)])
    receipt = json.loads(capsys.readouterr().out)
    monkeypatch.chdir(mac)
    snap.main(["verify", receipt["directory"], "--sha256", receipt["sha256"]])
    assert json.loads(capsys.readouterr().out)["status"] == "verified_in_place"
