# Continue locally and keep GitHub synchronized

The destination already exists in Codex Desktop:
`/Users/ganeshtalluri/Documents/ChatGPT/td-model` (local project `td-model`).
The shared private repository is `g4nesh/td-model`.

The November 19 cloud handoff was restored into this Mac checkout on November
20: all 825 historical files passed SHA256 verification. The subsequent GPU
study has also completed. Consult the [execution report](../reports/gpu-2026-11-20/README.md)
for its local preservation and GitHub publication receipts. A published archive
alone does not establish that another machine has restored it.

## Restore all existing experiments

Open a **local** Codex task in the existing `td-model` project. Ask it to read
AGENTS.md, preserve any local edits, fast-forward from `origin/main`, and run the
handoff script. For an already clean checkout, the equivalent local commands are:

```sh
cd /Users/ganeshtalluri/Documents/ChatGPT/td-model
git pull --ff-only origin main
python3 scripts/local_handoff.py
```

Use Python 3.11 or newer; `python3.12` can replace `python3` if needed. The current
snapshot uses an authenticated GitHub CLI (`gh`) with access to the private
repository. The script checks access first, creates a local `.venv`, installs
project dependencies, and restores the base tag followed by the supplements
in `catalog/artifact_snapshots/latest.json`. An explicit `--tag` restores only
the named snapshot. The [December 26 supplement](https://github.com/g4nesh/td-model/releases/tag/forecasting-pilot-2026-12-26)
adds 123 files (121,577,609 raw bytes) for the paired and Marin replays.
The [prospective horizon supplement](https://github.com/g4nesh/td-model/releases/tag/horizon-pilot-2026-12-26)
adds 850 files (485,139,037 raw bytes), including the two prospective panels,
portable model, all 268 checkpoints, and retrospective scale-transfer work.
See the [replay and audit commands](../reports/horizon-pilot-2026-12-26/README.md)
after restoring the entire chain.
The [architecture and size supplement](https://github.com/g4nesh/td-model/releases/tag/architecture-study-2026-12-26)
adds 530 files (2,251,120,724 raw bytes), including all 184 checkpoints and
the preliminary and corrected plans. Keep the preceding supplements for the
frozen predictor, training histories and text. Use the [offline replay and
verification commands](architecture-study.md) after restoration. The original
two-A100 trajectory pod was stopped after the data were verified locally.

The [GRU timing supplement](https://github.com/g4nesh/td-model/releases/tag/transition-gru-2026-12-26)
adds 577 files (5,330,743,272 raw bytes) and includes all 234 GPU checkpoints,
the fitted predictor and 144 sealed prefixes. The subsequent
[exploratory supplement](https://github.com/g4nesh/td-model/releases/tag/transition-centered-2026-12-26)
adds five files (545,327 raw bytes) for the separate analysis of within-recipe
seed differences. See the [full findings](../reports/transition-gru-2026-12-26/README.md)
and [reproduction commands](transition-gru.md). The migrated pod was also stopped
after all results were verified on this Mac.

The [frozen 20% GRU supplement](https://github.com/g4nesh/td-model/releases/tag/meta-gru-2026-12-27)
adds 502 files (4,422,227,481 raw bytes), including the frozen bundle, 194
checkpoints, 96 fresh targets, 2,304 sealed forecasts and a separate state-swap
diagnostic. Keep the earlier snapshots to verify the development records,
published coefficients, previous rate and seed lists, and text corpus. See the
[results](../reports/meta-gru-2026-12-27/README.md) and [replay commands](meta-gru.md).
All 500 original pod files matched this Mac before the one-A100 instance stopped.

The [hybrid transfer supplement](https://github.com/g4nesh/td-model/releases/tag/hybrid-transfer-2026-12-27)
has 603 files (5,179,401,532 raw bytes) with 227 complete checkpoints, 16
development and 96 target runs, sealed predictions, telemetry and offline
analyses. All 591 files from the two GPU stages matched locally before the
migrated A100 stopped. All 48 release parts were downloaded again and all 603
members matched the Mac. See the [verification receipt](../catalog/artifact_snapshots/hybrid-transfer-2026-12-27.verified.json)
and [transfer report](../reports/hybrid-transfer-2026-12-27/README.md).
The [inference examples](hybrid-transfer.md#run-the-saved-predictor-on-one-prefix)
use the small JSON fits on main. For the full audit restore the prior snapshots
and hybrid transfer supplement. The subsequent time-shift and adaptive
diagnostics, including all of their predictions, are in the report folder.

The [long-horizon supplement](https://github.com/g4nesh/td-model/releases/tag/sim-transfer-2026-12-27)
contains 220 files and 2,949,194,618 raw bytes. All 28 parts were downloaded
again and every member matched the Mac. See the [verification receipt](../catalog/artifact_snapshots/sim-transfer-2026-12-27.verified.json)
and [results and replay instructions](../reports/sim-transfer-2026-12-27/README.md).
The simulator example uses committed reports only. To replay the complete
historical fitting audit, also restore the hybrid transfer supplement. Public
Qwen3-14B weights are pinned in the report by revision and file hashes.

The [six-series supplement](https://github.com/g4nesh/td-model/releases/tag/portfolio-2026-12-27)
adds 3,524 files (8,404,392,133 raw bytes) including 1,292 checkpoints, six source corpora,
predictions, timing logs and raw outcomes. Keep the earlier supplements for historical
fits and preflight dependencies. The [verification receipt](../catalog/artifact_snapshots/portfolio-2026-12-27.verified.json)
covers remote byte comparison and the Mac restore. See the [replay guide](portfolio-replay.md)
and [results](../reports/portfolio-2026-12-27/README.md). A new machine needs room for both
the 7,306,314,423 compressed bytes and the extracted files as well as the older studies.

The [reversal supplement](https://github.com/g4nesh/td-model/releases/tag/reversal-2026-12-27)
preserves 742 files (1,311,650,942 raw bytes), including 264 checkpoints for
128 runs and eight preflight checks. All 12 parts and all local files passed
[verification](../catalog/artifact_snapshots/reversal-2026-12-27.verified.json).
See the [report and restore steps](../reports/reversal-2026-12-27/README.md)
and [editable proposal](early-leaders.docx). The historical fits use prior
reports already tracked in the repository.

The [matched-budget gap supplement](https://github.com/g4nesh/td-model/releases/tag/gap-match-2026-12-27)
covers both the [main experiment](../reports/gap-match-2026-12-27/README.md)
and the [high-reuse challenge](../reports/gap-reuse-2026-12-27/README.md).
Restore both with `python3 scripts/local_handoff.py --tag gap-match-2026-12-27`.
It adds 1,132 files (2,593,405,159 raw bytes), including both corpus manifests,
392 full-state checkpoints for 192 training runs and eight preflight profiles,
672 local Qwen receipts plus warmups, fixed forecasts, logs and dense replays.
Qwen itself is referenced by immutable weight hashes. The 23 downloaded parts
matched the Mac archive byte for byte, and every restored member matched its
original file. See the [verification receipt](../catalog/artifact_snapshots/gap-match-2026-12-27.verified.json).
The two-A100 experiment pod was stopped after both GPU audits and transfer verification.

The [frozen hybrid and search cost supplement](https://github.com/g4nesh/td-model/releases/tag/transfer-cost-2026-12-27)
contains 311 files (4,047,663,223 raw bytes) including 66 complete checkpoints,
24 primary runs, seven additional proposals and two pinned corpus splits.
All 37 archive parts were downloaded again and all 311 files matched the Mac.
See the [verification receipt](../catalog/artifact_snapshots/transfer-cost-2026-12-27.verified.json)
and [results and replay instructions](../reports/transfer-cost-2026-12-27/README.md).
For a single supplement, use `python3 scripts/local_handoff.py --tag transfer-cost-2026-12-27`
on a clean checkout. The earlier fits used by the numerical predictor remain
in the committed reports. The offline explorer runs without restoring model weights.

Use `--skip-install` when the existing environment is already configured. No
tokens are embedded in code or archive URLs.

The default [forecasting-baselines-2026-11-22 release](https://github.com/g4nesh/td-model/releases/tag/forecasting-baselines-2026-11-22)
contains **2,138 files and 11,635,963,804 raw bytes**, including all 1,291 prior
files unchanged and 847 new forecasting, diagnostic and GPU-readiness files.
Its 260 compressed parts total 4,352,805,529 bytes. GitHub server SHA256 and
byte counts matched all 262 assets. The complete cached archive restored and
verified against all local files without changing any; cold-download spot
checks and publication receipts are recorded in `catalog/artifact_snapshots/`.
This is a full snapshot, so restoring the previous snapshot separately is not
required. It preserves failed diagnostic and packaging attempts as well as
successful outputs. Original fitting manifests retain the exact tested code
and environment hashes; current checkout versions may be newer.

The historical [gpu-poc-2026-11-20 release](https://github.com/g4nesh/td-model/releases/tag/gpu-poc-2026-11-20)
contains **1,291 files and 10,795,738,203 raw bytes**: all 825 historical files
plus 466 files from the completed GPU study. Its 234 compressed parts total
3,912,980,136 bytes. All 236 release assets, including both metadata files,
passed GitHub server SHA256 and byte-count verification. Main tracks the
immutable manifests, publication receipt, and readable results; large parts
are release assets.

The snapshot includes raw public downloads, old/current corpus builds, fitted
predictors, frozen predictions, every checkpoint, profiles, smoke runs, GPU
outputs, and manifests. The active public corpus remains `data/consortium-v2`;
older outputs are historical, not extra independent examples. Allow roughly
18 GB free for a fresh restore, download parts, extraction staging, and the
environment. Packing and restoration avoid duplicate assembled archives.

The historical tag `cloud-handoff-2026-11-19` remains available through Git LFS
on `artifacts/cloud-handoff-2026-11-19`, pinned by its publication receipt. Git
LFS is required only when explicitly restoring that older transport.

Every archive part, the combined compressed stream, and every restored file is
SHA256 checked. All parts and the combined hash are verified before extraction;
restoration then streams the parts without creating a second full compressed
archive on disk. Matching existing files are retained; conflicting files stop restoration
without overwriting them. A completed run writes
`.artifacts/<tag>/restore-receipt.json`, listing the actual destination and verified
file count. A partial download can be resumed with the same command. If files
conflict, preserve them and use a separate clean checkout rather than deleting
local work.

The Linux `.venv` and credentials are intentionally not portable artifacts. The
environment is recreated for the Mac. The Git-tracked `reports/` directory makes
the compact historical results readable on GitHub without downloading models.

## Current forecasting environment — November 22

The new user-supplied pod is `n29676z7e4eijh`, named `ganesh_geonexus_exp`:

```sh
ssh root@103.196.86.118 -p 44104 -i ~/.ssh/id_ed25519
```

The Mac key was initially absent. After explicit user approval, its existing
public key was added through the authenticated Jupyter terminal, preserving all
previous keys and a backup on the pod. A fresh SSH connection succeeded. No
private key or Jupyter credential was copied into the project or snapshot.

The isolated checkout is `/workspace/td-model-forecasting-20261122`, initialized
from a committed local Git bundle, with `origin` set to `g4nesh/td-model`. Its
project-local `.venv` reuses the provider's CUDA PyTorch. Verified runtime:
Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, driver 595.112.07, RTX 4090 with
24,564 MiB. All 215 tests plus 46 subtests passed on that host, including actual
CUDA restoration. The device was idle afterward. The console displayed
$0.90/hour; this is an observed rate, not a reconciled bill or authorization
for a new rental. The pod remains running.

The 174 scored forecasting fits ran on the Mac CPU before this access repair.
The GPU tests are synthetic engineering checks, not an additional forecasting
experiment. Their logs, runtime inventory and generated test artifacts were
copied back for preservation; consult the [forecasting report](../reports/forecasting-baselines-2026-11-22/README.md)
and its validation receipt. The earlier November 20 pod below is historical.

## Historical GPU proof of concept

The current supplied pod is `134g7erlbb0m8r`, named `ganesh_gscion_exp`, with one
RTX 4090. It supersedes the earlier `0wh5hq5bejq1jj` connection for this task.
The connection command supplied on November 20 is:

```sh
ssh root@47.47.180.21 -p 19528 -i ~/.ssh/id_ed25519
```

That endpoint was reachable but rejected the Mac's existing key. The user then
authorized the open web terminal; its authenticated terminal and Jupyter
service work. Do not assume SSH authorization has been fixed. Credentials and
authenticated browser URLs are deliberately omitted from this repository.

The local checkout, analysis environment, all 825 historical artifact files,
and all 466 new GPU files are restored and verified. The complete 1,291-file
snapshot also passed an end-to-end restore check against the local files.
The GPU checkout was isolated at
`/workspace/td-model-20261120`, with `runs/gpu-poc-20261120` as its active study.
CUDA checks, profiling, all 48 parents/288 branches, and fixed evaluation
completed successfully. The selected predictor did not outperform the constant
2x LR baseline. Follow [the execution report](../reports/gpu-2026-11-20/README.md)
for receipts and preservation status; do not relaunch or overwrite this study.

The user authorized using that existing GPU for the bounded experiment. First
inspect hardware, running jobs, disk space, Python and CUDA. Do not interrupt
other workloads. Do not rent a replacement GPU or stop the provider instance.
Copy the current code and WikiText-2 text splits into an isolated directory on
the pod, then follow `docs/gpu-poc-runbook.md`: CUDA restoration check, runtime
profiles, small-model signal inspection, bounded collection, held-out evaluation.
The initial orchestrator budget is four hours, and provider billing is not
automatically stopped by the experiment's deadline.

Historical run configurations contain the original cloud absolute paths. Keep
those artifacts unchanged for provenance. Generate a fresh plan at the actual
execution location; do not resume a cloud-prepared plan under different data
paths or replace its frozen hashes to make it pass.

## Standing commit-and-push behavior

AGENTS.md contains the user's persistent instruction to commit and push all
meaningful work. At task boundaries, fetch and integrate current GitHub changes
without discarding local work. After checks, commit source, recipes, tests,
research, reports, and manifests; push with ordinary Git operations. New cloud
and local sessions must fetch the resulting commits. GitHub does not update an
already-running checkout automatically.

After a completed artifact-producing batch, create a new immutable snapshot:

```sh
.venv/bin/python scripts/experiment_archive.py pack --tag experiment-YYYYMMDD-NAME
git add catalog/artifact_snapshots reports
git commit -m 'Record experiment snapshot and results'
git push
.venv/bin/python scripts/experiment_archive.py publish-lfs --tag experiment-YYYYMMDD-NAME
git add catalog/artifact_snapshots
git commit -m 'Record verified artifact publication'
git push
```

The pack command preserves all current `data/` and `runs/` files. It streams
compressed bytes directly into 16 MiB upload parts, recording each part's hash
and the combined stream hash without storing a duplicate assembled archive.
Free space is needed for one compressed snapshot plus the existing raw files.
A failed pack leaves source files intact and publishes no snapshot metadata;
retain its failure receipt, then use a fresh empty output directory for retry.
Commit any
code/configuration/report changes before publishing as well. Git LFS publication
uploads the checksummed parts and creates an isolated `artifacts/<tag>` branch.
Its exact commit is recorded in the publication receipt; a different existing
artifact branch is never overwritten. Verify a cold download after publication.
The alternate `publish` command uses GitHub Releases when its separate upload
endpoint accepts the configured credentials. It verifies server SHA256 values
before publishing a draft. The initial cloud upload used Git LFS because release
uploads rejected the cloud credential while normal Git/LFS access worked. Update
`catalog/artifact_snapshots/latest.json` to the newly verified tag and commit/push
that pointer when the snapshot should become the default restore source.

Do not publish a new copy of unchanged data for documentation-only edits. Keep
keys, tokens, cookies, `.env` secrets, virtual environments and caches out of
Git and artifact snapshots. Report a failed check, upload or push explicitly.
Do not claim that experiments ran or that a Mac restore completed until the
corresponding verified output exists.
