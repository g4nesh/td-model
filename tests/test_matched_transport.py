"""Private transfer tests using only tiny text fixtures."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from scripts import matched_transport as tx


@pytest.fixture
def study(tmp_path, monkeypatch):
    pod = tmp_path/"pod"
    pod.mkdir()
    monkeypatch.chdir(pod)
    books = SimpleNamespace(DEFAULT_ROOT=tx.DATA, CORPORA=("sample",), audit_dataset=Mock())
    (tx.DATA/"sample").mkdir(parents=True)
    (tx.DATA/"sample/source.txt").write_text("sample")
    tx.archive.write_json(tx.RUN/"freeze.json", {"source": "test"})
    tx.archive.write_json(tx.RUN/"attempts/1.json", {"completed": False})
    tx.archive.write_json(tx.RUN/"sealed.json", {"completed": True})
    tx.archive.write_json(tx.RUN/"verified.json", {"sealed": tx.archive.sha(tx.RUN/"sealed.json")})
    for name in ("queue.log", "timing.csv", "queue.lock"):
        (tx.RUN/name).touch()
    tx.archive.write_json("runs/previous/sealed.json", {"unrelated": True})
    return SimpleNamespace(books=books, ROOT=tx.RUN, audit=Mock())


def test_roundtrip(study, tmp_path, monkeypatch):
    bundle = tmp_path/"results.zip"
    roots = tx.scan.ROOTS
    tx.main(["export", str(bundle)], study=study)
    assert tx.scan.ROOTS is roots
    study.audit.assert_called_once()
    with ZipFile(bundle) as z:
        assert len(z.namelist()) == 9
        assert str(tx.RUN/"attempts/1.json") in z.namelist()
        assert "runs/previous/sealed.json" not in z.namelist()
    local = tmp_path/"local"
    local.mkdir()
    monkeypatch.chdir(local)
    args = ["receive", str(bundle), "--sha"]
    with pytest.raises(ValueError, match="digest"):
        tx.main([*args, "0"*64], study=study)
    args.append(tx.archive.sha(bundle))
    existing = tx.RUN/"freeze.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("{}")
    with pytest.raises(ValueError, match="Existing file differs"):
        tx.main(args, study=study)
    assert existing.read_text() == "{}" and not tx.DATA.exists()
    existing.write_bytes((tmp_path/"pod"/existing).read_bytes())
    tx.main(args, study=study)
    tx.main(args, study=study)
    assert (tx.DATA/"sample/source.txt").read_text() == "sample"
    assert tx.read(tx.RUN/"attempts/1.json") == {"completed": False}


def test_local_private_snapshot(study):
    pytest.importorskip("zstandard")
    tx.main(["pack"], study=study)
    tx.main(["verify"], study=study)
    files = tx.read(Path("catalog/artifact_snapshots")/(tx.TAG+".files.json"))["files"]
    assert len(files) == 8 and all(not r["path"].startswith("runs/previous") for r in files)
    with pytest.raises(ValueError, match="already used"):
        tx.main(["pack"], study=study)
    (tx.RUN/"timing.csv").write_text("different")
    with pytest.raises(ValueError, match="differ"):
        tx.main(["verify"], study=study)


def test_refuses_changed_or_unsafe_input(study, tmp_path):
    bundle = tmp_path/"results.zip"
    args = ["export", str(bundle)]
    with pytest.raises(ValueError, match="outside"):
        tx.main(["export", str(tx.RUN/"archive.zip")], study=study)
    (tx.RUN/"queue.log").write_text("password=placeholder")
    with pytest.raises(ValueError, match="Possible secret"):
        tx.main(args, study=study)
    (tx.RUN/"queue.log").write_text("safe")
    (tx.RUN/"sealed.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified search"):
        tx.main(args, study=study)
    (tx.RUN/"linked").symlink_to(tx.DATA.resolve())
    with pytest.raises(ValueError, match="Symlink"):
        tx.main(args, study=study)
    assert not bundle.exists()
