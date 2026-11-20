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

## Local restoration

All 825 historical data/run files (8,252,093,868 bytes) were restored and
SHA256-verified in the Mac project. `local-restore-receipt.json` is the actual
local receipt. The redundant assembled download archive was removed after
verification to recover disk space; all restored files and download parts
remain. The project-local analysis environment and CLI are installed.

The Mac test run passed 122 tests and 4 subtests, with 10 skips because local
PyTorch is not installed. The complete suite passed on the CUDA pod. One local
warning reports sandbox-limited physical-core detection and fallback to logical
cores; it did not fail a test. See `local-pytest.log`.

## Profiling gate and collection launch

The small and large profiles completed in 93.97 and 90.15 seconds. The
development signal check completed in 249.11 seconds. Exact unchanged resume
and sibling isolation passed. At the development checkpoint, 0.5x LR had mean
paired benefit -0.006661 (SD 0.000205), and 2x LR +0.009627 (SD 0.001348), over
three paired continuation seeds. Each effect retained its sign across seeds.
These descriptive values justify collection; they do not establish broad
predictability or context-dependent value. See `signal-review.json` and
`profiling/` for receipts recorded before held-out results.

The full 48-parent, 288-branch design at 30% and 60% fits the original budget:
7,600 seconds estimated, 9,560 seconds with the protocol's margin, and 13,965
seconds remaining after profiling. Collection started at 2026-11-20T18:15:01Z.
`collection-worker.sh` runs the fixed split and evaluation only after verified
complete collection. It preserves logs and a final exit-status receipt.

Collection is in progress at this checkpoint. No held-out result or compute
saving is claimed. The dataset/model configuration and implementation were not
changed after profiling.
