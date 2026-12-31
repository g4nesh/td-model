"""Transfer a sealed first-job search using the matched-study archive format.

On the pod, export FILE outside both study folders after the writers exit.
On the Mac, receive FILE --sha DIGEST, then pack and verify. Keep the ZIP private.
"""
from pathlib import Path
from unittest.mock import patch

from scripts import matched_transport as transfer

TAG = "firstjob-search-2026-12-31"
RUN = Path("runs/firstjob-2026-12-31")
DATA = Path("data/firstjob-text-20261231")


def main(argv=None, *, study=None):
    if study is None:
        from scripts import firstjob_queue as study
    with patch.multiple(transfer, TAG=TAG, RUN=RUN, DATA=DATA, ROOTS=(RUN, DATA)):
        return transfer.main(argv, study=study)


if __name__ == "__main__":
    main()
