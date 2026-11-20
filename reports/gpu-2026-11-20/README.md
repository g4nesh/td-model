# RTX 4090 setup and bounded experiment

Setup began on 2026-11-20. The source archive is commit `7309f3b` of the private
`g4nesh/td-model` repository. The isolated pod directory is
`/workspace/td-model-20261120`; the fresh run is `runs/gpu-poc-20261120`.

The existing provider container supplies Python 3.12.3 and PyTorch 2.8.0 with
CUDA 12.9. One RTX 4090 was idle before setup. The project environment reuses
those packages without replacing the container's system runtime. The Mac uses
a separate project virtual environment; no system packages were installed.
`environment.json` records the tested package versions.

Validation before profiling:

- Full pytest suite: 132 passed, including CUDA restoration; 4 subtests passed.
- Unittest suite: 35 passed.
- Protocol structural validation: passed; confirmatory bindings remain draft.
- Python wheel build: passed.
- Pinned WikiText-2 preparation and fresh plan: passed.
- New standalone Dockerfile: build attempted on the Mac, but Docker is not
  installed. This optional image workflow has not been validated; the provider
  container and wheel build were used successfully.

Profiling started at 2026-11-20T18:06:34Z. The existing POC protocol allows
14,400 seconds of cumulative orchestrator work, including profiles and signal
checks. Collection must wait for development-signal inspection and its runtime
fit decision. At this checkpoint no scientific result is claimed.

The pod's direct SSH endpoint rejected the supplied Mac key. The user's
authenticated web terminal and Jupyter service provided access instead. No
credentials or browser session URLs are stored here, and no access settings
were changed.

Logs in this directory are the setup receipts. Full artifacts belong in
`data/` and `runs/` and will be preserved with checksummed snapshots after the
batch. Provider allocation and billing continue independently of the runner's
four-hour cap; no provider stop/deallocation is authorized by this record.
