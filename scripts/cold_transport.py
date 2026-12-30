"""Receive after the primary and retained studies. Pack one combined private archive."""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import cold_queue as study, overnight_transport as first
from scripts.overnight_transport import transport,scan
from tdmodel.horizon_metrics import check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("export","receive","pack","verify"))
    p.add_argument("path",type=Path,nargs="?")
    p.add_argument("--sha")
    args=p.parse_args()
    check((args.mode in ("export","receive"))==(args.path is not None)
          and (args.mode=="receive")== (args.sha is not None),"Check arguments")
    roots=(study.ROOT,study.books.DEFAULT_ROOT)
    if args.mode in ("export","receive"):
        with patch.multiple(transport,STUDIES=(),ROOTS=roots,EXTRAS=()), \
                patch.object(transport.scale,"ROOT",study.ROOT):
            if args.mode=="receive":
                transport.receive(args.path,args.sha)
            study.audit()
            for book in study.books.CORPORA:
                study.books.audit_dataset(book)
            for name in transport.inventory():
                scan._scan(Path(name))
            if args.mode=="export":
                check(all(not args.path.resolve().is_relative_to(r.resolve()) for r in roots),
                      "Export outside the study")
                transport.export(args.path)
        return
    study.audit()
    study.retained.audit()
    for book in study.books.CORPORA:
        study.books.audit_dataset(book)
    q=study.retained.q
    with first.collection(q), patch.object(transport,"ROOTS",(*transport.ROOTS,study.retained.ROOT,*roots)):
        inventory=first.inspect(q)
        if args.mode=="pack":
            first.pack(q,inventory)
        first.verify_archive(inventory)


if __name__=="__main__":
    main()
