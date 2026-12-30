"""Transfer the final phase and pack one verified private four-study snapshot.

On the pod run export FILE. After receiving overnight, retained and cold on
the Mac, run receive FILE --sha DIGEST, then pack once or verify again.
The cold corpus is shared. Only the new run directory crosses the browser.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import overnight_transport as first
from scripts.overnight_transport import scan, transport
from tdmodel.horizon_metrics import check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "receive", "pack", "verify"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--sha")
    args = parser.parse_args(argv)
    if ((args.mode in ("export", "receive")) != (args.path is not None)
            or (args.mode == "receive") != (args.sha is not None)):
        parser.error("Expected export FILE, receive FILE --sha DIGEST, pack or verify")

    from scripts import average_queue as study, cold_queue as cold

    root = study.ROOT
    check(root == Path("runs/average-2026-12-30"), "Unexpected study folder")
    first.archive.destination(Path("."), str(root))
    if args.mode in ("export", "receive"):
        check(not args.path.resolve().is_relative_to(root.resolve()), "Transfer outside the study")
        with patch.multiple(transport, STUDIES=(), ROOTS=(root,), EXTRAS=()), \
                patch.object(transport.scale, "ROOT", root):
            if args.mode == "receive":
                transport.receive(args.path, args.sha)
            study.audit()
            for name in transport.inventory():
                scan._scan(Path(name))
            if args.mode == "export":
                transport.export(args.path)
        return

    base = cold.retained.q
    extra = (cold.retained.ROOT, cold.ROOT, cold.books.DEFAULT_ROOT, root)
    for folder in extra:
        check(first.archive.destination(Path("."), str(folder)).is_dir(), "Missing study input")
    for book in cold.books.CORPORA:
        cold.books.audit_dataset(book)
    cold.retained.audit()
    cold.audit()
    study.audit()
    with first.collection(base), patch.object(transport, "ROOTS", (*transport.ROOTS, *extra)):
        inventory = first.inspect(base)
        if args.mode == "pack":
            first.pack(base, inventory)
        first.verify_archive(inventory)


if __name__ == "__main__":
    main()
