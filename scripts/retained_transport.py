"""Export and receive only the extra study, then pack both in one release.

Receive the main study first, then this supplement. Use this module's pack
command once for the combined archive instead of overnight_transport pack.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import overnight_transport as first, retained_queue as study
from scripts.overnight_transport import transport, scan
from tdmodel.horizon_metrics import check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("export","receive","pack","verify"))
    p.add_argument("path", type=Path, nargs="?")
    p.add_argument("--sha")
    args = p.parse_args()
    check((args.mode in ("export","receive")) == (args.path is not None)
          and (args.mode == "receive") == (args.sha is not None), "Check arguments")
    if args.mode in ("export","receive"):
        with patch.multiple(transport, STUDIES=(), ROOTS=(study.ROOT,), EXTRAS=()), \
                patch.object(transport.scale, "ROOT", study.ROOT):
            if args.mode == "export":
                study.audit()
                check(not args.path.resolve().is_relative_to(study.ROOT.resolve()), "Export outside the study")
                for name in transport.inventory():
                    scan._scan(Path(name))
                transport.export(args.path)
            else:
                transport.receive(args.path, args.sha)
                for name in transport.inventory():
                    scan._scan(Path(name))
                study.audit()
        return
    study.audit()
    with first.collection(study.q), patch.object(transport, "ROOTS", (*transport.ROOTS, study.ROOT)):
        inventory = first.inspect(study.q)
        if args.mode == "pack":
            first.pack(study.q, inventory)
        first.verify_archive(inventory)


if __name__ == "__main__":
    main()
