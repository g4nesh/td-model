"""Round-trip a private shortlist snapshot using only tiny opaque fixtures."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest

from scripts import shortlist_transport as transfer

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
                           audit=Mock(), q=transfer.transport.scale)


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
    transfer.main(["receive", str(bundle), "--sha", archive.sha(bundle)], study=study)
    for name in (study.q.plan.HISTORY, study.q.plan.WEIGHTS):
        archive.write_json(name, {"prior": True})
    Path("catalog/artifact_snapshots").mkdir(parents=True)
    transfer.main(["pack"], study=study)
    study.audit.assert_called_once()
    transfer.main(["verify"], study=study)
    part = Path(".artifacts")/transfer.TAG/"experiments.tar.zst.part-0000"
    part.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Corrupt archive part"):
        transfer.main(["verify"], study=study)


def test_export_rejects_sensitive_logs_and_unsealed_data(study, tmp_path):
    bundle = tmp_path/"test.zip"
    args = ["export", str(bundle)]
    Path("model.log").write_text("=".join(("token", "placeholder")))
    with pytest.raises(ValueError, match="Possible secret"):
        transfer.main(args, study=study)
    assert not bundle.exists()
    Path("model.log").write_text("verified")
    archive.write_json(study.ROOT/"sealed.json", {"binding": "changed"})
    with pytest.raises(ValueError, match="Unverified search"):
        transfer.main(args, study=study)
    assert not bundle.exists()
