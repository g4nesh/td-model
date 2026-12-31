"""Stage only the frozen averaging experiment and its offline text sources.

After freezing, run python -B -m scripts.matched_stage runs/matched-locked.zip.
Check the printed SHA256 before extracting on the GPU. In a fresh directory
run python -B -m scripts.matched_text to reconstruct the pinned splits.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts import agent_snapshot as scan
from scripts.matched_transport import DATA, RUN
from scripts.transfer_data import sha256
from tdmodel.horizon_metrics import check, loads


# Explicit allowlist. Historical modules provide the byte loader and engine.
# No earlier corpus, run, model, or credentials are needed on the pod.
MODULES = {
    "scripts": """agent_snapshot agent_text agent_train average_replay average_report check_direct_costs
        experiment_archive long_text matched_queue matched_report matched_text matched_transport
        overnight_fit portfolio_text retrieval_fast scale_kernel scale_text transfer_data""",
    "tdmodel": """__init__ architecture_collect branching horizon_collect horizon_metrics
        trajectory_collect transfer_engine""",
    "tests": "test_overnight_fit test_matched_queue",
}
CATALOG = Path("catalog/matched-text-20261230/sources.json")
PLAN = Path("docs/matched-search.md")
FROZEN = RUN/"freeze.json"
# The scanner's own patterns and the model's embedding assignment match its
# broad credential filter. Only previously reviewed exact source bytes pass.
REVIEWED = {
    Path("scripts/agent_snapshot.py"): "a06116caedcad2987f815487d0b3d3d5402b59e4b76570429cb3861c28577f00",
    Path("scripts/overnight_fit.py"): "c27ce025cd57e456a5f969a3e88e46921d194957c0f18ba7b31b19318302302e",
}


def checked(path, expected=None):
    check(not path.is_absolute() and ".." not in path.parts and path.is_file()
          and path.resolve() == Path.cwd()/path, f"Missing or linked input {path}")
    raw = path.read_bytes()
    if expected is not None:
        check(sha256(raw) == expected, f"Digest mismatch {path}")
    if path in REVIEWED:
        check(sha256(raw) == REVIEWED[path], f"Recheck source before staging {path}")
    else:
        scan._scan_bytes(io.BytesIO(raw), path)
    return raw


def inputs(study):
    books = study.books
    check(study.ROOT == RUN and books.DEFAULT_ROOT == DATA and books.CATALOG == CATALOG.resolve(),
          "Wrong study inputs")
    frozen = checked(FROZEN)
    contract = loads(frozen.decode())
    check(study.contract(contract["source"]) == contract, "Plan changed since freeze")
    files = contract["files"]
    paths = {Path(package)/(name+".py") for package, names in MODULES.items() for name in names.split()}
    paths.update((PLAN, CATALOG, Path("pyproject.toml")))
    check(set(study.SOURCES) == set(files) and set(files) <= set(map(str, paths)),
          "Missing frozen source in stage allowlist")
    for path in sorted(paths):
        raw = checked(path, files.get(str(path)))
        if path == CATALOG:
            check(sha256(raw) == books.CATALOG_SHA256, "Unpinned corpus")
        yield path, raw
    check(set(books.SOURCES) == set(books.CORPORA) and len(books.CORPORA) == 26,
          "Expected 26 text sources")
    for name in sorted(books.SOURCES):
        check(name == Path(name).name and name not in ("", ".", ".."), "Invalid dataset name")
        path = DATA/name/"source.txt"
        yield path, checked(path, books.SOURCES[name]["sha256"])
    yield FROZEN, frozen


def stage(path, study):
    check(path.suffix == ".zip" and all(not path.resolve().is_relative_to(root.resolve())
                                        for root in (RUN, DATA)), "Use a new .zip outside both trees")
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, data in inputs(study):
            z.writestr(ZipInfo(name.as_posix()), data, compress_type=ZIP_DEFLATED)
    payload = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
    print(path, len(z.filelist), len(payload), sha256(payload))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    from scripts import matched_queue
    stage(args.path, matched_queue)
