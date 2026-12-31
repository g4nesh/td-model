"""Private transfer for the completed matched averaging experiment.

After all writers exit, export FILE on the pod. Receive FILE --sha DIGEST on
the Mac with the separately recorded digest, then pack and verify locally.
The ZIP is unencrypted. Keep it private. No command publishes anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from scripts import agent_snapshot as scan, experiment_archive as archive
from tdmodel.horizon_metrics import check, loads, read

TAG = "matched-search-2026-12-30"
RUN = Path("runs/matched-2026-12-30")
DATA = Path("data/matched-text-20261230")
ROOTS = RUN, DATA


def member(name, size):
    scan._safe(name, size)
    path = Path(name)
    allowed = {".json", ".log", ".csv", ".lock"} if RUN in path.parents else {".json", ".txt"}
    check(path.suffix in allowed, f"Unexpected artifact {name}")


def inventory(*, scan_contents=True):
    files = {}
    for row in scan.inventory(Path("."), scan=scan_contents):
        member(row["path"], row["bytes"])
        files[row["path"]] = dict(size=row["bytes"], sha=row["sha256"])
    return files


def inspect(study):
    files = inventory()
    check(read(RUN/"verified.json")["sealed"] == archive.sha(RUN/"sealed.json"),
          "Unverified search")
    study.audit()
    check(files == inventory(scan_contents=False), "Files changed during audit")
    return files


def export(path, study):
    check(all(not path.resolve().is_relative_to(p.resolve()) for p in ROOTS),
          "Export outside both study folders")
    files = inspect(study)
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        for name in files:
            z.write(name, name)
        z.writestr("transfer.json", json.dumps(files, sort_keys=True))
    check(files == inventory(scan_contents=False), "Files changed during export")
    with ZipFile(path) as z:
        check(loads(z.read("transfer.json")) == files, "Corrupt transfer manifest")
        for name, row in files.items():
            with z.open(name) as src:
                check(hashlib.file_digest(src, "sha256").hexdigest() == row["sha"],
                      "Corrupt transfer member")
    print(path, archive.sha(path), path.stat().st_size, len(files), flush=True)


def receive(path, digest, study, transport):
    check(archive.sha(path) == digest, "Transfer digest mismatch")
    with ZipFile(path) as z:
        check(all(not stat.S_ISLNK(info.external_attr >> 16) for info in z.infolist()),
              "Linked member in transfer")
        files = loads(z.read("transfer.json"))
        check(len(z.namelist()) == len(files)+1 and set(z.namelist()) == set(files)|{"transfer.json"},
              "Member set mismatch")
        for name, row in files.items():
            member(name, row["size"])
            check(z.getinfo(name).file_size == row["size"], "Size mismatch")
            dest = archive.destination(Path("."), name)
            if dest.exists():
                check(dest.is_file() and archive.sha(dest) == row["sha"], "Existing file differs")
            with z.open(name) as stream:
                scan._scan_bytes(stream, Path(name))
    transport.receive(path, digest)
    check(inspect(study) == files, "Received inventory mismatch")


def main(argv=None, *, study=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "receive", "pack", "verify"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--sha")
    a = parser.parse_args(argv)
    if (a.command in ("export", "receive")) != (a.path is not None):
        parser.error("Supply a path only for export or receive")
    if (a.command == "receive") != (a.sha is not None):
        parser.error("Supply the pod's --sha digest only for receive")
    if study is None:
        from scripts import matched_queue as study
    check((study.ROOT, study.books.DEFAULT_ROOT) == ROOTS, "Wrong study")
    with patch.multiple(scan, ROOTS=ROOTS, agent_text=study.books, TEXT=scan.TEXT|{".csv"}):
        if a.command == "export":
            return export(a.path, study)
        # The historical studies imported by the Mac's archive helpers do
        # not need to travel to the GPU for a fresh study.
        from scripts import overnight_transport as local
        with patch.object(local, "TAG", TAG), patch.multiple(
                local.transport, TAG=TAG, ROOTS=ROOTS, STUDIES=(), EXTRAS=()):
            if a.command == "receive":
                return receive(a.path, a.sha, study, local.transport)
            files = inspect(study)
            if a.command == "pack":
                local.pack(study, files)
            local.verify_archive(files)


if __name__ == "__main__":
    main()
