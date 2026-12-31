"""Verify the first-job wrappers never stage or archive the previous study."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from scripts import experiment_archive as archive
from scripts import firstjob_stage as stage, firstjob_transport as tx
from scripts import matched_stage as base, matched_transport as prior
from tdmodel.horizon_metrics import read


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prior.RUN.mkdir(parents=True)
    (prior.RUN/"previous.log").write_text("old results")
    sources = {}
    for i in range(24):
        name = f"book{i}"
        source = tx.DATA/name/"source.txt"
        source.parent.mkdir(parents=True)
        source.write_text(name)
        sources[name] = {"sha256": archive.sha(source)}
    books = SimpleNamespace(DEFAULT_ROOT=tx.DATA, CATALOG=stage.CATALOG.resolve(),
                            SOURCES=sources, CORPORA=tuple(sources), audit_dataset=Mock())
    return SimpleNamespace(ROOT=tx.RUN, books=books, settings=Mock(), audit=Mock())


def test_stage_includes_both_plans_and_only_new_texts(study, monkeypatch):
    monkeypatch.setattr(base, "MODULES", {
        "scripts": "matched_queue matched_transport", "tests": "test_matched_queue test_overnight_fit"})
    names = [stage.PLAN, stage.CATALOG, base.PLAN, base.CATALOG, Path("pyproject.toml"),
             *[Path("scripts")/(m+".py") for m in ("firstjob_queue", "firstjob_transport",
                                                    "firstjob_text", "matched_queue", "matched_transport")],
             *[Path("tests")/("test_"+m+".py") for m in ("firstjob_queue", "matched_queue", "overnight_fit")]]
    for p in names:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    study.SOURCES = list(map(str, names))
    study.books.CATALOG_SHA256 = archive.sha(stage.CATALOG)
    archive.write_json(stage.FROZEN, {"files": {p: archive.sha(p) for p in study.SOURCES}})
    bundle = Path("upload.zip")
    stage.stage(bundle, study)
    study.settings.assert_called_once()
    assert base.RUN == prior.RUN and base.DATA == prior.DATA
    with ZipFile(bundle) as z:
        assert set(map(Path, z.namelist())) == set(names)|{stage.FROZEN}|set(tx.DATA.glob("*/source.txt"))
    base.PLAN.write_text("changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        stage.stage(Path("other.zip"), study)
    assert not Path("other.zip").exists() and base.RUN == prior.RUN


def test_roundtrip_and_archive(study, tmp_path, monkeypatch):
    pytest.importorskip("zstandard")
    archive.write_json(tx.RUN/"sealed.json", {"results": "fixture"})
    archive.write_json(tx.RUN/"verified.json", {"sealed": archive.sha(tx.RUN/"sealed.json")})
    (tx.RUN/"telemetry.csv").write_text("timestamp,index,utilization\n")
    roots, tag = prior.ROOTS, prior.TAG
    bundle = tmp_path/"results.zip"
    tx.main(["export", str(bundle)], study=study)
    local = tmp_path/"mac"
    local.mkdir()
    monkeypatch.chdir(local)
    with pytest.raises(ValueError, match="digest"):
        tx.main(["receive", str(bundle), "--sha", "0"*64], study=study)
    assert not tx.RUN.exists() and prior.ROOTS == roots
    tx.main(["receive", str(bundle), "--sha", archive.sha(bundle)], study=study)
    tx.main(["pack"], study=study)
    tx.main(["verify"], study=study)
    files = read(Path("catalog/artifact_snapshots")/(tx.TAG+".files.json"))["files"]
    assert len(files) == 27 and not prior.RUN.exists()
    assert (tx.RUN/"telemetry.csv").exists() and (tx.DATA/"book0/source.txt").exists()
    assert prior.ROOTS == roots and prior.TAG == tag
