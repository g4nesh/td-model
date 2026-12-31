"""Build the first-job offline ZIP with the frozen source and original texts."""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import matched_stage as base
from scripts.firstjob_transport import DATA, RUN
from tdmodel.horizon_metrics import check, loads

CATALOG = Path("catalog/firstjob-text-20261231/sources.json")
PLAN = Path("docs/firstjob.md")
FROZEN = RUN/"freeze.json"


def inputs(study):
    books = study.books
    check(study.ROOT == RUN and books.DEFAULT_ROOT == DATA and books.CATALOG == CATALOG.resolve(),
          "Wrong study inputs")
    frozen = base.checked(FROZEN)
    study.settings()
    files = loads(frozen)["files"]
    # The matched queue and its tests use the old catalog and plan. Include
    # both sets of source code and metadata, but only the new raw texts.
    paths = {Path(pkg)/(mod+".py") for pkg, mods in base.MODULES.items() for mod in mods.split()}
    paths.update((base.CATALOG, base.PLAN, CATALOG, PLAN, Path("pyproject.toml"),
                  Path("scripts/firstjob_text.py"), Path("scripts/firstjob_queue.py"),
                  Path("scripts/firstjob_transport.py"), Path("tests/test_firstjob_queue.py")))
    check(set(study.SOURCES) == set(files) and set(files) <= set(map(str, paths)),
          "Missing frozen source in stage allowlist")
    for path in sorted(paths):
        raw = base.checked(path, files.get(str(path)))
        if path == CATALOG:
            check(base.sha256(raw) == books.CATALOG_SHA256, "Unpinned corpus")
        yield path, raw
    check(len(books.SOURCES) == len(books.CORPORA) == 24
          and set(books.SOURCES) == set(books.CORPORA), "Expected 24 text sources")
    for name in sorted(books.SOURCES):
        check(name == Path(name).name and name not in ("", ".", ".."), "Invalid dataset name")
        path = DATA/name/"source.txt"
        yield path, base.checked(path, books.SOURCES[name]["sha256"])
    yield FROZEN, frozen


def stage(path, study):
    with patch.multiple(base, RUN=RUN, DATA=DATA, inputs=inputs):
        base.stage(path, study)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    from scripts import firstjob_queue
    stage(args.path, firstjob_queue)
