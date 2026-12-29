"""Transfer only the sealed elimination study, then verify its private archive.

On the pod, run export after the workers finish. On the Mac, receive the file
with --sha from the pod, then pack and verify. No weight downloads or power
actions. Do not load a checkpoint to verify it.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts import regret_queue as study, scale_transport as transport
from scripts.experiment_archive import restore, sha
from tdmodel.horizon_metrics import check, read

TAG = "regret-search-2026-12-29"
ROOTS = (study.ROOT, study.books.DEFAULT_ROOT)


@contextmanager
def collection():
    """Keep the existing transfer format and restrict it to this batch."""
    with patch.multiple(transport, TAG=TAG, STUDIES=(study,), ROOTS=ROOTS,
                        EXTRAS=("corpus.log", "queue.log")):
        yield


def complete():
    root = study.ROOT
    check(read(root/"verified.json")["sealed"] == sha(root/"sealed.json"), "Unverified search")
    check(read(root/"sealed.json")["binding"] == study.verify(), "Freeze mismatch")
    for phase in ("profile", "search", "select", "deploy"):
        check(read(root/f"{phase}.done.json")["codes"] == [0, 0], "Incomplete workers")
    for book in study.books.CORPORA:
        study.books.audit_dataset(book)


def verify_archive():
    # Verify the compressed stream against both the catalog and the actual Mac
    # files. A missing local member is grounds to stop before attempting restore.
    cache = Path(".artifacts")/TAG
    catalog = Path("catalog/artifact_snapshots")
    snap = read(catalog/(TAG+".json"))
    manifest = read(catalog/snap["files_manifest"])
    for name in (TAG+".json", snap["files_manifest"]):
        check(sha(cache/name) == sha(catalog/name), "Catalog mismatch")
    with collection():
        paths = set(transport.inventory()) | {study.q.plan.HISTORY, study.q.plan.WEIGHTS}
    check(paths == {row["path"] for row in manifest["files"]}, "Unexpected archive contents")
    check(all(Path(p).is_file() for p in paths), "Missing local inputs")
    receipt = restore(Path("."), cache, snap, manifest)
    check(receipt["files_created"] == 0 and receipt["files_verified"] == len(paths),
          "Could not verify complete local copy")
    print(receipt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("export", "receive", "pack", "verify"))
    ap.add_argument("path", type=Path, nargs="?")
    ap.add_argument("--sha")
    a = ap.parse_args()
    if a.command in ("export", "receive") and a.path is None:
        ap.error("Transfer requires a path")
    with collection():
        if a.command == "export":
            complete()
            # scale_transport uses this location for its session log copies.
            with patch.object(transport.scale, "ROOT", study.ROOT):
                transport.export(a.path)
        elif a.command == "receive":
            if not a.sha:
                ap.error("Receive requires the digest from the pod")
            transport.receive(a.path, a.sha)
            complete()
        else:
            complete()
            if a.command == "pack":
                Path(".artifacts").mkdir(exist_ok=True)
                transport.pack()
            verify_archive()


if __name__ == "__main__":
    main()
