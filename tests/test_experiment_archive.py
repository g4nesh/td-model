import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("zstandard")
spec = importlib.util.spec_from_file_location("experiment_archive", Path(__file__).resolve().parents[1] / "scripts" / "experiment_archive.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


def fixture(tmp_path):
    source, output = tmp_path / "source", tmp_path / "bundle"
    (source / "data").mkdir(parents=True)
    (source / "runs" / "test").mkdir(parents=True)
    (source / "data" / "records.jsonl").write_text('{"value":1}\n')
    (source / "runs" / "test" / "model.bin").write_bytes(bytes(range(256)))
    snapshot = archive.pack(source, output, "test-snapshot")
    manifest = json.loads((output / snapshot["files_manifest"]).read_text())
    return source, output, snapshot, manifest


def test_full_restore_and_idempotent_resume(tmp_path):
    source, output, snapshot, manifest = fixture(tmp_path)
    target = tmp_path / "target"
    target.mkdir()
    first = archive.restore(target, output, snapshot, manifest)
    assert first["files_created"] == first["files_verified"] == 2
    for row in manifest["files"]:
        assert archive.sha(target / row["path"]) == archive.sha(source / row["path"])
    assert archive.restore(target, output, snapshot, manifest)["files_created"] == 0


def test_conflicting_local_artifact_is_preserved(tmp_path):
    _, output, snapshot, manifest = fixture(tmp_path)
    target = tmp_path / "target"
    (target / "data").mkdir(parents=True)
    existing = target / "data" / "records.jsonl"
    existing.write_text("user work")
    with pytest.raises(FileExistsError):
        archive.restore(target, output, snapshot, manifest)
    assert existing.read_text() == "user work"


def test_corrupt_part_is_rejected(tmp_path):
    _, output, snapshot, manifest = fixture(tmp_path)
    (output / snapshot["parts"][0]["name"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        archive.restore(tmp_path / "target", output, snapshot, manifest)


def test_multipart_restore_does_not_reassemble_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "CHUNK", 17)
    source, output, snapshot, manifest = fixture(tmp_path)
    assert len(snapshot["parts"]) > 1
    assembled = output / "experiments.tar.zst"
    assembled.unlink()  # A cold download contains only archive parts.
    target = tmp_path / "target"
    result = archive.restore(target, output, snapshot, manifest)
    assert result["files_verified"] == 2
    assert not assembled.exists()
    for row in manifest["files"]:
        assert archive.sha(target / row["path"]) == archive.sha(source / row["path"])


@pytest.mark.parametrize("corruption", ["last_part", "combined_hash"])
def test_entire_archive_verified_before_restoring_files(tmp_path, monkeypatch, corruption):
    monkeypatch.setattr(archive, "CHUNK", 17)
    _, output, snapshot, manifest = fixture(tmp_path)
    if corruption == "last_part":
        p = output / snapshot["parts"][-1]["name"]
        data = p.read_bytes()
        p.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    else:
        snapshot["archive_sha256"] = "0" * 64
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="Corrupt|Combined"):
        archive.restore(target, output, snapshot, manifest)
    assert not target.exists()
    assert not (output / "restore-receipt.json").exists()


@pytest.mark.parametrize("name", ["../outside", "/tmp/outside", "data/../../outside", "credentials/key"])
def test_path_traversal_rejected(tmp_path, name):
    with pytest.raises(ValueError, match="Unsafe"):
        archive.destination(tmp_path, name)


def test_destination_symlink_rejected(tmp_path):
    (tmp_path / "data").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        archive.destination(tmp_path, "data/stolen")


def test_file_added_during_pack_cannot_be_silently_omitted(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "runs").mkdir(parents=True)
    (source / "runs" / "first.json").write_text("{}")
    real_add = archive.tarfile.TarFile.add

    def add_and_create_run(self, *args, **kwargs):
        result = real_add(self, *args, **kwargs)
        (source / "runs" / "new-result.json").write_text('{"new":true}')
        return result

    monkeypatch.setattr(archive.tarfile.TarFile, "add", add_and_create_run)
    with pytest.raises(RuntimeError, match="changed during packing"):
        archive.pack(source, tmp_path / "bundle", "changed-source")
    assert not (source / "catalog" / "artifact_snapshots" / "changed-source.json").exists()


@pytest.mark.parametrize("corrupt_remote", [False, True])
def test_draft_publication_requires_remote_checksums(tmp_path, monkeypatch, corrupt_remote):
    source, output, snapshot, _ = fixture(tmp_path)
    api_url = "https://api.github.com/repos/g4nesh/td-model/releases/123"
    release = {"id": 123, "draft": True, "assets": [], "html_url": "https://github.com/g4nesh/td-model/releases/tag/test-snapshot"}
    monkeypatch.setattr(archive, "ROOT", source)
    monkeypatch.setattr(archive.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=json.dumps({"apiUrl": api_url, "isDraft": True})))

    def fake_gh(*args):
        if args[0] == "api":
            assert "/tags/" not in args[1], "Drafts must be fetched by release ID"
            return json.dumps(release)
        if args[:2] == ("release", "upload"):
            path = Path(args[3])
            digest = "0" * 64 if corrupt_remote else archive.sha(path)
            release["assets"].append({"name": path.name, "size": path.stat().st_size, "digest": "sha256:" + digest})
            return ""
        if args[:2] == ("release", "edit"):
            release["draft"] = False
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(archive, "gh", fake_gh)
    if corrupt_remote:
        with pytest.raises(ValueError, match="Remote SHA256"):
            archive.publish(output, "test-snapshot")
        assert release["draft"], "Corrupt or incomplete uploads must remain unpublished"
    else:
        receipt = archive.publish(output, "test-snapshot")
        assert receipt["published"]
        assert receipt["verified_assets"] == len(snapshot["parts"]) + 2
