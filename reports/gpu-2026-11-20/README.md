# RTX 4090 experiment: complete collection, no gain over a constant action

All 48 parent trajectories and 288 branch outcomes completed successfully on
2026-11-20. The fixed evaluation selected `combined_tree` using only small-model
validation recipes. It matched the training-selected constant **2x learning
rate, unchanged weight decay** in all held-out cohorts. Both achieved zero
empirical action regret. This workload therefore provides **no evidence that
the contextual predictor improves decisions over the constant baseline**.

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

Profiling started at 2026-11-20T18:06:34Z. The existing POC protocol allowed
14,400 seconds of cumulative orchestrator work, including profiles and signal
checks. Collection started only after development-signal inspection and its
runtime fit decision; the recorded gate below preceded held-out outcomes.

The pod's direct SSH endpoint rejected the supplied Mac key. The user's
authenticated web terminal and Jupyter service provided access instead. No
credentials or browser session URLs are stored here, and no access settings
were changed.

Logs in this directory are execution receipts. Full artifacts belong in
`data/` and `runs/`; the preservation section below records transfer/publication
status. Provider allocation and billing continue independently of the runner's
four-hour cap; no provider stop/deallocation is authorized by this record.

## Local restoration

All 825 historical data/run files (8,252,093,868 bytes) were restored and
SHA256-verified in the Mac project. `local-restore-receipt.json` is the actual
local receipt. Redundant transport archives/parts and the generated historical
LFS download cache were removed after verified restoration to make room for
the full new snapshot. All restored experiment files and receipts remain;
`cache-cleanup.json` records this cache-only cleanup. The project-local analysis
environment and CLI are installed.

The initial Mac test run passed 122 tests and 4 subtests, with 10 skips because
local PyTorch is not installed. After the archive streaming improvement, 125
tests and 4 subtests passed, with the same 10 skips. The complete training suite
passed on the CUDA pod. `LOKY_MAX_CPU_COUNT=2` avoids the sandbox core-detection
warning observed in the first local run. See `local-pytest-streaming.log`.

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

Collection closed at 2026-11-20T20:17:35.785821Z. Profiling and collection charged
7,788.657218 seconds (2.164 hours), leaving 6,611.342782 seconds of the original
cap. Collection itself charged 7,353.921442 seconds. These are orchestrator wall
times, not measured device-active time or a provider billing receipt. Setup,
the CPU evaluation, transfers, packaging, and allocated idle time are outside
that ledger. The worker exited zero after the fixed split and evaluation;
`progress.json` preserves its final status. No scientific configuration or
training implementation was changed after profiling.

## Fixed evaluation results

The split contains 96 training, 24 validation, and 168 test branch records.
All are successful and the matrix is complete. All larger models were held out
from predictor fitting and selection. There are 56 held-out decision points;
seeds, checkpoints, and actions are correlated within recipe groups.

| Held-out cohort | Recipe groups | Decisions | Benefit vs unchanged, nats/byte | Tree regret | Constant 2x LR regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small, unseen recipes | 2 | 8 | 0.03517673 | 0 | 0 |
| Large, source-training recipes | 8 | 32 | 0.06154417 | 0 | 0 |
| Large, source-validation recipes | 2 | 8 | 0.09825379 | 0 | 0 |
| Large, recipes unseen at both scales | 2 | 8 | 0.02760109 | 0 | 0 |

The benefit column applies equally to the selected tree and constant action.
Both had zero observed harmful selections and zero selected failures in each
cohort. Unchanged training has zero benefit by definition; its regret equals
the corresponding benefit above. Regret is relative to the best of the three
actually executed actions at the same checkpoint and terminal horizon.

All three learned candidates chose 2x LR at all 56 test decision points. On
validation, all tied at zero regret and harm; the prespecified MAE tie-break
selected `combined_tree` (0.00535714, versus 0.00619310 for nearest retrieval
and 0.00692205 for the configuration-only tree). Its better validation benefit
prediction error did not translate into different or better test decisions.

`evaluation-report.json` retains all candidate metrics, including nearest-case
retrieval and configuration-only trees; it does not replace the validation
selection with whichever candidate looks best on test. Frozen predictions have
SHA256 `62a2b1f4f8eaaa2ce838ae72f6b6eff4193804a20df1e8f462d30e611f1dbb2b`.
The evaluator writes those predictions and selection before test target/scoring
functions run. This is local data-flow separation, not external preregistration.

The two fully held-out recipe groups at each scale are too few for a strong
generalization or calibrated-uncertainty claim. The larger models use the same
architecture family and text domain. The final audit-test text was not used.
This bounded study uses the publisher's train/validation/test partitioning;
it does not implement the broader proposal's four distinct text partitions.
No online controller, probe-cost comparison, agent experiment, or training-cost
saving was measured. The positive benefit over unchanged is equally available
from a fixed action, so it does not establish the value of live training state.
A future study needs fresh, separately frozen evaluation; these exposed test
outcomes must not be reused as untouched confirmation.

## Preservation

The guarded post-evaluation exporter sealed 466 GPU files totaling
2,543,644,335 bytes, including all checkpoints, predictors, predictions, inputs,
profiles, manifests, and execution logs. Its compressed transfer is
2,313,068,492 bytes with SHA256
`315b134d55816645e66840d5fa1676a6072ae922013a03de6621dca004b4ca78`.
All 466 files were restored and SHA256-verified on the Mac; see
`gpu-restore-receipt.json`. The input alias `data/gpu-poc-text-20261120` preserves
the older input manifest, while `runs/gpu-poc-20261120/transfer.json` records
the path mapping. Original absolute paths and hashes remain unchanged.

`verify-local-results.py` verified corpus/split/model hashes and matching local
training implementation, then replayed all 168 test predictions from each of
the three downloaded predictors. Both trees matched exactly; nearest-neighbor
maximum absolute difference was 2.78e-17, within the fixed 1e-12 tolerance.
See `local-inference-verification.json`.

The complete historical-plus-GPU snapshot `gpu-poc-2026-11-20` is prepared and
locally verified: 1,291 files, 10,795,738,203 raw bytes, and 234 compressed parts
totaling 3,912,980,136 bytes. Its stream SHA256 is
`c48d4fdacfde409cd41f447791af52d16991adea46ca0850f669b66eaa3af9c0`.
The [private GitHub release](https://github.com/g4nesh/td-model/releases/tag/gpu-poc-2026-11-20)
is published. All 236 assets (234 parts and two metadata files) matched GitHub
server SHA256 values and byte counts; see the [publication receipt](../../catalog/artifact_snapshots/gpu-poc-2026-11-20.published.json)
and `publication.log`. The default restore pointer now selects this snapshot.
The full compressed snapshot also passed an end-to-end local restore check:
all 1,291 files matched and no existing file needed replacement. See
`full-snapshot-restore-verification.json`.
Both published manifests and the first archive part were independently
downloaded and SHA256-checked through the private release route; see
`published-download-verification.json`. The remaining parts have the complete
server-side hash verification recorded above.

GPU training and local preservation are finished; the pod is no longer needed
for this study and has not been stopped by the assistant.

The first full pack ran out of local disk while duplicating its compressed
archive into upload parts. No raw experiment files were lost or changed.
`initial-pack-failure.json` and its log retain that failure. The packer now
streams directly into bounded upload parts. Its 19 archive tests pass,
including multipart round trips, hashes, empty/exact-boundary writes, legacy
archive compatibility, and a simulated disk failure that leaves sources intact
and no publishable snapshot. The full Mac suite also passed; see
`local-pytest-streaming-pack.log`.
