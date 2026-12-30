"""Round-trip a private overnight snapshot using only tiny opaque fixtures."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest

from scripts import overnight_transport as transfer

archive = transfer.archive


@pytest.fixture
def study(tmp_path, monkeypatch):
    pod = tmp_path/"pod"
    pod.mkdir()
    monkeypatch.chdir(pod)
    books = SimpleNamespace(DEFAULT_ROOT=Path("data/new"), CORPORA=("abc",), audit_dataset=Mock())
    root = Path("runs/new")
    for d in (books.DEFAULT_ROOT/"abc", root):
        d.mkdir(parents=True)
    (books.DEFAULT_ROOT/"abc"/"train.txt").write_text("new corpus")
    archive.write_json(root/"sealed.json", {"binding": "plan"})
    archive.write_json(root/"verified.json", {"sealed": archive.sha(root/"sealed.json")})
    with zipfile.ZipFile(root/"final.pt", "x") as z:
        z.writestr("archive/data.pkl", b"opaque, not a pickle")
        z.writestr("archive/data/0", bytes(range(256)))
    for name in transfer.LOGS:
        Path(name).write_text(name)
    Path("unrelated.log").write_text("ignore")
    return SimpleNamespace(books=books, ROOT=root, verify=lambda: "plan",
                           audit=Mock())


def test_round_trip(study, tmp_path, monkeypatch):
    pytest.importorskip("zstandard")
    bundle = tmp_path/"test.zip"
    roots = transfer.transport.ROOTS
    transfer.main(["export", str(bundle)], study=study)
    assert transfer.transport.ROOTS is roots
    with zipfile.ZipFile(bundle) as z:
        logs = {p for p in z.namelist() if p.endswith(".log")}
        assert logs == {str(study.ROOT/"session"/name) for name in transfer.LOGS}
    local = tmp_path/"mac"
    local.mkdir()
    monkeypatch.chdir(local)
    with pytest.raises(ValueError, match="digest"):
        transfer.main(["receive", str(bundle), "--sha", "0"*64], study=study)
    assert not study.ROOT.exists()
    # The Mac already has the curated corpus. Never replace different bytes.
    source = study.books.DEFAULT_ROOT/"abc"/"train.txt"
    source.parent.mkdir(parents=True)
    source.write_text("different")
    with pytest.raises(ValueError, match="Existing file differs"):
        transfer.main(["receive", str(bundle), "--sha", archive.sha(bundle)], study=study)
    assert source.read_text() == "different"
    source.write_text("new corpus")
    transfer.main(["receive", str(bundle), "--sha", archive.sha(bundle)], study=study)
    archive.write_json("runs/old/excluded.json", {"prior": True})
    Path("catalog/artifact_snapshots").mkdir(parents=True)
    transfer.main(["pack"], study=study)
    study.audit.assert_called_once()
    transfer.main(["verify"], study=study)
    files = transfer.read(Path("catalog/artifact_snapshots")/(transfer.TAG+".files.json"))["files"]
    assert len(files) == 4 + len(transfer.LOGS)
    assert all(not row["path"].startswith("runs/old") for row in files)
    with pytest.raises(ValueError, match="Snapshot tag already used"):
        transfer.main(["pack"], study=study)
    part = Path(".artifacts")/transfer.TAG/"experiments.tar.zst.part-0000"
    part.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Corrupt archive part"):
        transfer.main(["verify"], study=study)


def test_export_rejects_sensitive_logs_and_unsealed_data(study, tmp_path):
    bundle = tmp_path/"test.zip"
    args = ["export", str(bundle)]
    Path("queue.log").write_text("=".join(("token", "placeholder")))
    with pytest.raises(ValueError, match="Possible secret"):
        transfer.main(args, study=study)
    assert not bundle.exists()
    Path("queue.log").write_text("verified")
    archive.write_json(study.ROOT/"sealed.json", {"binding": "changed"})
    with pytest.raises(ValueError, match="Unverified search"):
        transfer.main(args, study=study)
    assert not bundle.exists()


def test_export_rejects_links_and_nested_destination(study, tmp_path):
    with pytest.raises(ValueError, match="Export outside"):
        transfer.main(["export", str(study.ROOT/"nested.zip")], study=study)
    (study.ROOT/"session").symlink_to(Path.cwd())
    with pytest.raises(ValueError, match="Linked session"):
        transfer.main(["export", str(tmp_path/"linked.zip")], study=study)
