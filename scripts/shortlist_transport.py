"""Preserve the sealed shortlist study and verify the private release locally.

On the pod, export FILE after all writers have exited. On the Mac, receive
FILE --sha DIGEST, then pack and verify. Never deserialize checkpoint data.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts import agent_snapshot as scan, experiment_archive as archive, scale_transport as transport
from tdmodel.horizon_metrics import check, read

TAG = "shortlist-search-2026-12-30"
LOGS = ("corpus.log", "queue.log", "model.log")


@contextmanager
def collection(study):
    """Scope the existing study transport to the new run and its text."""
    with patch.multiple(transport, TAG=TAG, STUDIES=(study,),
                        ROOTS=(study.ROOT, study.books.DEFAULT_ROOT), EXTRAS=LOGS):
        yield


def complete(study):
    root = study.ROOT
    check(read(root/"verified.json")["sealed"] == archive.sha(root/"sealed.json"),
          "Unverified search")
    check(read(root/"sealed.json")["binding"] == study.verify(), "Freeze mismatch")
    for book in study.books.CORPORA:
        study.books.audit_dataset(book)


def inspect(study, *, exporting=False):
    """Only copy the three named logs. Screen their contents before transfer."""
    complete(study)
    for folder in (study.ROOT, study.books.DEFAULT_ROOT):
        check(archive.destination(Path("."), str(folder)).is_dir(), "Study folder missing")
    check(not (study.ROOT/"session").is_symlink(), "Linked session folder")
    if exporting:
        for name in LOGS:
            path = Path(name)
            check(path.is_file() and not path.is_symlink(), "Missing or linked session log")
            scan._scan(path)
    else:
        for name in LOGS:
            check((study.ROOT/"session"/name).is_file(), "Missing session log")
    inventory = transport.inventory()
    check(sum(name.endswith(".pt") for name in inventory) == 1, "Expected one checkpoint")
    for name in inventory:
        scan._scan(Path(name))
    return inventory


def verify_archive(study, inventory):
    cache = Path(".artifacts")/TAG
    catalog = Path("catalog/artifact_snapshots")
    snap = read(catalog/(TAG+".json"))
    files = TAG+".files.json"
    check(snap["tag"] == TAG and snap["repository"] == archive.REPO and
          snap["files_manifest"] == files and
          archive.sha(catalog/files) == snap["files_manifest_sha256"], "Wrong snapshot")
    for name in (TAG+".json", files):
        check(archive.sha(cache/name) == archive.sha(catalog/name), "Catalog mismatch")
    manifest = read(catalog/files)
    paths = set(inventory) | {study.q.plan.HISTORY, study.q.plan.WEIGHTS}
    check(paths == {row["path"] for row in manifest["files"]}, "Unexpected archive contents")
    check(all(Path(p).is_file() for p in paths), "Missing local inputs")
    receipt = archive.restore(Path("."), cache, snap, manifest)
    check(receipt["files_created"] == 0 and receipt["files_verified"] == len(paths),
          "Could not verify complete local copy")
    print(receipt)


def main(argv=None, *, study=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("export", "receive", "pack", "verify"))
    ap.add_argument("path", type=Path, nargs="?")
    ap.add_argument("--sha")
    a = ap.parse_args(argv)
    if (a.command in ("export", "receive")) != (a.path is not None):
        ap.error("Supply a path only for export or receive")
    if (a.command == "receive") != (a.sha is not None):
        ap.error("Supply the pod's --sha digest only for receive")
    if study is None:
        from scripts import shortlist_queue as study
    with collection(study):
        if a.command == "export":
            check(all(not a.path.resolve().is_relative_to(p.resolve()) for p in transport.ROOTS),
                  "Export outside the study folders")
            inspect(study, exporting=True)
            # The shared exporter uses this directory for session log copies.
            with patch.object(transport.scale, "ROOT", study.ROOT):
                transport.export(a.path)
        elif a.command == "receive":
            transport.receive(a.path, a.sha)
            inspect(study)
        else:
            inventory = inspect(study)
            if a.command == "pack":
                Path(".artifacts").mkdir(exist_ok=True)
                transport.pack()
            verify_archive(study, inventory)


if __name__ == "__main__":
    main()
