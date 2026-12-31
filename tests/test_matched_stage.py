"""Check the frozen offline ZIP without requiring private result trees."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import matched_stage as stage


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage, "MODULES", {})
    for path in (stage.PLAN, stage.CATALOG, Path("pyproject.toml")):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"{}")
    digest = stage.sha256(b"{}")
    sources = {str(i): {"sha256": digest} for i in range(26)}
    for name in sources:
        dataset = stage.DATA/name
        dataset.mkdir(parents=True)
        (dataset/"source.txt").write_bytes(b"{}")
        (dataset/"test.txt").write_text("excluded")
    books = SimpleNamespace(DEFAULT_ROOT=stage.DATA, CATALOG=stage.CATALOG.resolve(),
                            CATALOG_SHA256=digest, CORPORA=tuple(sources), SOURCES=sources)
    files = {str(stage.PLAN): digest}
    contract = dict(source="rev", files=files)
    stage.RUN.mkdir(parents=True)
    stage.FROZEN.write_text(json.dumps(contract))
    (stage.RUN/"other.json").write_text("excluded")
    return SimpleNamespace(ROOT=stage.RUN, books=books, contract=lambda rev: contract,
                           SOURCES=list(files))


def test_source_allowlist(study):
    path = Path("first.zip")
    stage.stage(path, study)
    stage.stage(Path("second.zip"), study)
    assert path.read_bytes() == Path("second.zip").read_bytes()
    with ZipFile(path) as z:
        expected = {stage.DATA/name/"source.txt" for name in study.books.SOURCES}
        assert set(map(Path, z.namelist())) == expected|{
            stage.FROZEN, stage.PLAN, stage.CATALOG, Path("pyproject.toml")}
    with pytest.raises(FileExistsError):
        stage.stage(path, study)
    with pytest.raises(ValueError, match="outside"):
        stage.stage(stage.RUN/"nested.zip", study)


def test_changed_linked_and_secret_inputs_rejected(study):
    bundle = Path("test.zip")
    source = stage.DATA/"0/source.txt"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        stage.stage(bundle, study)
    source.rename(source.with_suffix(".bak"))
    source.symlink_to(stage.CATALOG.resolve())
    with pytest.raises(ValueError, match="linked"):
        stage.stage(bundle, study)
    Path("pyproject.toml").write_text("password=placeholder")
    with pytest.raises(ValueError, match="Possible secret"):
        stage.stage(bundle, study)
    assert not bundle.exists()


def test_stage_imports_without_checkout(tmp_path):
    paths = [stage.CATALOG, stage.PLAN, Path("pyproject.toml")]
    paths.extend(Path(pkg)/(mod+".py") for pkg, mods in stage.MODULES.items() for mod in mods.split())
    for path in paths:
        dest = tmp_path/path
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(stage.checked(path))
    subprocess.run([sys.executable, "-IB", "-c", """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from scripts import matched_queue as study, matched_report, matched_transport, average_replay
assert study.ROOT == matched_transport.RUN
assert len(study.books.CORPORA) == 26
assert set(study.contract('0'*40)['files']) == set(study.SOURCES)
for name, mod in sys.modules.items():
    if name.startswith(('scripts.', 'tdmodel.')):
        assert Path(mod.__file__).is_relative_to(Path.cwd()), name
"""], cwd=tmp_path, check=True)
