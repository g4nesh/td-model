"""Keep the private input ZIP independent of existing pod or Mac files."""
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import overnight_stage as stage, overnight_text as books


def test_staged_imports_without_workspace(tmp_path, monkeypatch):
    # Dependencies, frozen predictor and catalog must work in a clean checkout.
    # The raw sources are optional for this import smoke test.
    monkeypatch.setattr(books, "SOURCES", {})
    for path, raw in stage.inputs():
        assert path.suffix in (".py", ".json", ".md")
        assert path.parts[0] in {"scripts", "tdmodel", "reports", "catalog", "docs"}
        assert path.suffix != ".json" or path == stage.MODEL or path.resolve() == books.CATALOG
        out = tmp_path/path
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_bytes(raw)
    subprocess.run([sys.executable, "-IB", "-c", """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from scripts import overnight_dev, overnight_fit, overnight_cv, overnight_stats
from scripts import overnight_transport, overnight_text as b, overnight_policy as p
assert p.model()["version"] == p.est.VERSION
assert len(overnight_dev.contexts(b.DEVELOPMENT)) == 48
for name, mod in sys.modules.items():
    if name.startswith(("scripts.", "tdmodel.")):
        assert Path(mod.__file__).is_relative_to(Path.cwd()), name
"""], cwd=tmp_path, check=True)


def test_refuses_changed_source_links_or_secrets(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage, "MODULES", {})
    for path in (Path("docs/overnight-search.md"), Path("catalog/sources.json"), stage.MODEL):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"{}")
    monkeypatch.setattr(books, "CATALOG", Path.cwd()/"catalog/sources.json")
    monkeypatch.setattr(books, "CATALOG_SHA256", stage.digest(b"{}"))
    monkeypatch.setattr(stage, "MODEL_SHA", stage.digest(b"{}"))
    monkeypatch.setattr(books, "SOURCES", {"example": {"sha256": stage.digest(b"expected")}})
    p = books.DEFAULT_ROOT/"example/source.txt"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        list(stage.inputs())
    p.write_bytes(b"expected")
    Path(".env").write_text("password=example")
    assert {path for path, _ in stage.inputs()} == {
        Path("docs/overnight-search.md"), Path("catalog/sources.json"), stage.MODEL, p}
    p.rename(p.with_suffix(".bak"))
    p.symlink_to(p.with_suffix(".bak").name)
    with pytest.raises(ValueError, match="linked"):
        list(stage.inputs())
    Path("docs/overnight-search.md").write_text("password=example")
    with pytest.raises(ValueError, match="Possible secret"):
        list(stage.inputs())
