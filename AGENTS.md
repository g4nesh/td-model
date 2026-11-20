# Project context

TD Model implements public-log ingestion, corpus audits, numerical predictors,
full-state checkpoint interventions, and protocol validation. Read README.md,
docs/experiment-runbook.md, docs/gpu-poc-runbook.md, docs/experiment-plan.md,
docs/branching-protocol.md, docs/statistical-analysis.md and
docs/baselines-and-ablations.md before changing the experiment pipeline.
Read docs/local-handoff.md when resuming on a different machine.

## Standing user instructions: preserve and synchronize all work

The user explicitly requested that all experiment work be preserved on their
computer and synchronized through `g4nesh/td-model` on GitHub. These instructions
apply to local and cloud tasks, including later sessions.

- At the start, inspect the working tree and fetch `origin`. Incorporate the
  current shared branch with a fast-forward when possible. Preserve dirty work
  and resolve divergence explicitly; never reset, clean, or force-push it away.
- Commit every coherent completed change: source, tests, recipes, research,
  documentation, handoffs, source manifests, and meaningful experiment reports.
  Commit partial work before a long experiment or handoff, identifying unfinished
  work accurately. Do not leave the only copy in a transient cloud workspace.
- Run the relevant checks, inspect the diff for credentials and accidental large
  files, then commit and push before the final response. The user has already
  authorized routine commits and pushes; no repeated confirmation is required.
  Use ordinary pushes. Report a failed or blocked push without claiming sync.
- Keep completed work on `main` available to the local/cloud checkouts. If using
  a task branch, push it and integrate it normally into `main` when checks pass;
  preserve concurrent remote changes. Respect repository branch protections.
- Preserve **all** data, model files, checkpoints, predictions, telemetry and
  failed/censored attempts. Large/binary artifacts go in immutable private GitHub
  snapshots on dedicated Git LFS artifact branches (or releases when upload
  credentials support them) using `scripts/experiment_archive.py`, with SHA256 manifests
  and snapshot pointers committed to `catalog/artifact_snapshots/`. Publish a new
  snapshot after a meaningful artifact-producing batch; do not upload the same
  unchanged corpus again for documentation-only edits.
- Copy inspectable result reports into `reports/`; retain the original complete
  artifacts in the snapshot. Record source versions, hashes, counts, exclusions,
  hardware, elapsed compute, and which checks actually ran.
- Do not put credentials, SSH keys, tokens, cookies, `.env` secrets, virtual
  environments or package caches into Git or artifact snapshots. Recreate the
  environment from project dependencies and recorded tested versions.
- A commit/push does not automatically update an already-running local or cloud
  checkout. Fetch and fast-forward at the next task boundary. Restore the named
  artifact snapshot when needed, and verify hashes before claiming it is local.
- Prefer the user's existing local project and SSH access for GPU work. Never
  claim a cloud tool wrote to the user's Mac without a verified local operation.
  Do not rent replacement GPUs or terminate the existing pod unless authorized.

## Research integrity

- Keep proposals, implementation status, measurements, and external claims distinct.
- Do not claim novelty, transfer, or compute savings without supported comparisons.
- Preserve complete checkpoint state, parent/configuration split boundaries,
  matched controls, seeds, action semantics, failures, and compute accounting.
- Keep engineering-pilot labels separate from confirmatory evaluation. Branches
  and seed repetitions do not inflate independent recipe-family counts.
- Keep templates, protocols and validators consistent. Unresolved scientific or
  resource bindings remain null; never invent measurements or freeze a design
  merely to pass validation.
- The checked-in study template intentionally fails `--require-frozen` until its
  full-study bindings are resolved. Structural validation is not scientific
  validation or evidence of resource authorization. The authorized exploratory
  GPU study is documented separately in docs/gpu-poc-runbook.md.

## Container workflow

Use the existing GPU provider container when available. Create a project-local
virtual environment with `python3 -m venv --system-site-packages .venv` to reuse
its verified CUDA PyTorch installation, and install project extras there. Record
the actual Python/PyTorch/CUDA versions and run CUDA restoration tests before
profiling. Do not install system packages on the Mac or replace the pod runtime.

For a fresh development container, use `docker build -t td-model .` and
`docker run --rm td-model`. The default Python image is for CPU checks.
`BASE_IMAGE` can select an already verified CUDA PyTorch image on a GPU host;
run it with `--gpus device=0`. Mount data and outputs explicitly rather than
embedding them in the image. The November 20 pod setup reuses the provider
container; building this Dockerfile is a separate, currently unverified path.

## Checks

For implementation changes run the meaningful suite, including checkpoint
restoration when the training extra is installed:

```sh
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
python3 -m json.tool exa-results/novelty-assessment-2026-11-09/sources.json > /dev/null
python3 scripts/validate_protocol.py
.venv/bin/python -m pytest
.venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Before a larger GPU collection, verify deterministic unchanged restoration and
sibling isolation on that GPU, then profile and inspect the development signal.
CPU-only tests do not establish CUDA correctness or intervention predictability.
