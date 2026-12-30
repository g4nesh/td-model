"""Transfer the completed Transformer pilot and preserve only its data and runs.

Pod export FILE prints a SHA256. On the Mac, receive FILE --sha DIGEST, then
pack and verify. Checkpoints are inspected as opaque bytes, never deserialized.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import tempfile
from unittest.mock import patch

from scripts import agent_snapshot as scan, experiment_archive as archive, scale_transport as transport
from tdmodel.horizon_metrics import check, read

TAG = "overnight-search-2026-12-30"
LOGS = ("corpus.log", "queue.log")


@contextmanager
def collection(study):
    """Scope the shared browser transfer format to the current pilot."""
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
    for folder in (study.ROOT, study.books.DEFAULT_ROOT):
        check(archive.destination(Path("."), str(folder)).is_dir(), "Study folder missing")
    complete(study)
    check(not (study.ROOT/"session").is_symlink(), "Linked session folder")
    for name in LOGS:
        p = Path(name) if exporting else study.ROOT/"session"/name
        check(p.is_file() and not p.is_symlink(), "Missing or linked session log")
        if exporting:
            scan._scan(p)
    inventory = transport.inventory()
    check(sum(name.endswith(".pt") for name in inventory) == 1, "Expected one checkpoint")
    for name in inventory:
        scan._scan(Path(name))
    return inventory


def _rows(inventory):
    return [dict(path=name, bytes=row["size"], sha256=row["sha"])
            for name, row in sorted(inventory.items(), key=lambda r: Path(r[0]))]


def pack(study, inventory):
    # Only the new data and run belong in this snapshot. Frozen models in
    # the tracked source tree need no new copies of prior run histories.
    study.audit()
    cache = Path(".artifacts")
    catalog = Path("catalog/artifact_snapshots")
    check(not cache.is_symlink() and not catalog.is_symlink(), "Unexpected symlink")
    cache.mkdir(exist_ok=True)
    catalog.mkdir(parents=True, exist_ok=True)
    files = (TAG+".json", TAG+".files.json")
    check(not any((catalog/f).exists() for f in files), "Snapshot tag already used")
    rows = _rows(inventory)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp)
        scan._stage(Path("."), stage, rows)
        with patch.object(archive, "CHUNK", 512*1024**2):
            snap = archive.pack(stage, cache/TAG, TAG)
        check(read(cache/TAG/files[1])["files"] == rows and inventory == transport.inventory(),
              "Source changed during packing")
        for name in files:
            with (catalog/name).open("xb") as out:
                out.write((cache/TAG/name).read_bytes())
    print(TAG, snap["file_count"], snap["archive_bytes"], len(snap["parts"]))


def verify_archive(inventory):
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
    check(manifest["files"] == _rows(inventory), "Local files differ from archive")
    receipt = archive.restore(Path("."), cache, snap, manifest)
    check(receipt["files_created"] == 0 and receipt["files_verified"] == len(inventory),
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
        from scripts import overnight_queue as study
    with collection(study):
        if a.command == "export":
            check(all(not a.path.resolve().is_relative_to(p.resolve()) for p in transport.ROOTS),
                  "Export outside the study folders")
            inspect(study, exporting=True)
            with patch.object(transport.scale, "ROOT", study.ROOT):
                transport.export(a.path)
        elif a.command == "receive":
            transport.receive(a.path, a.sha)
            inspect(study)
        else:
            inventory = inspect(study)
            if a.command == "pack":
                pack(study, inventory)
            verify_archive(inventory)


if __name__ == "__main__":
    main()
