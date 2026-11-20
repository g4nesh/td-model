# Continue locally and keep GitHub synchronized

The destination already exists in Codex Desktop:
`/Users/ganstlr/Documents/ChatGPT/td-model` (local project `td-model`).
The shared private repository is `g4nesh/td-model`.

This cloud task can push GitHub changes and publish the complete artifacts. It
cannot write directly into that Mac folder or launch a local task with the
currently available tools. Completion of the Mac transfer is established by
the restore command's receipt, not by publishing the archive.

## Restore all existing experiments

Open a **local** Codex task in the existing `td-model` project. Ask it to read
AGENTS.md, preserve any local edits, fast-forward from `origin/main`, and run the
handoff script. For an already clean checkout, the equivalent local commands are:

```sh
cd /Users/ganstlr/Documents/ChatGPT/td-model
git pull --ff-only origin main
python3 scripts/local_handoff.py
```

Use Python 3.11 or newer; `python3.12` can replace `python3` if needed. Git LFS
must be installed (`brew install git-lfs` on a Mac using Homebrew), and Git must
be able to read the private repository. The script checks that access first,
creates a local `.venv`, installs the project dependencies, and downloads the
snapshot named in `catalog/artifact_snapshots/latest.json`. It uses existing Git
credentials; no tokens are embedded in code or archive URLs. The artifact branch
is `artifacts/cloud-handoff-2026-11-19`, pinned by its exact commit in the
publication receipt. Main contains metadata and reports; archive parts live in
Git LFS on the separate artifact branch.

The snapshot contains **825 files and 8,252,093,868 bytes** from the complete
cloud `data/` and `runs/` directories, including raw public source downloads,
both old and current corpus builds, fitted predictors, predictions, checkpoints,
profiles, smoke runs, and manifests. All are preserved. The active scientific
corpus remains `data/consortium-v2`; older outputs are historical, not extra
independent examples. Approximately 12 GB of free space is useful for restored
files, download parts, and the assembled archive, plus the Python environment.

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

## Continue the GPU proof of concept

The supplied pod is `0wh5hq5bejq1jj`, named `ganesh_gscion_exps`. No GPU training
has run. Cloud SSH connectivity was blocked before authentication; the browser
authentication route was not completed. Use the existing local SSH key:

```sh
ssh root@149.36.1.240 -p 13765 -i ~/.ssh/id_ed25519
```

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

The pack command preserves all current `data/` and `runs/` files. Commit any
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
