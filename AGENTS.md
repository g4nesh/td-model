# Project context

TD Model contains research, public-log ingestion, baseline training and a local checkpoint intervention runner. Read README.md, docs/experiment-runbook.md and docs/experiment-plan.md before changing the pipeline. Preserve the distinction between synthetic engineering tests and measured scientific results.

## Research integrity

- Keep proposals, implementation status, measurements, and external paper claims distinct.
- Do not claim novelty or superiority without a specific supported comparison.
- Preserve complete checkpoint state, parent-run split boundaries, no-change controls, and compute accounting in future experiment code.
- Record dataset/model versions, seeds, action semantics, and failures when implementing experiments.
- Keep credentials, raw datasets, checkpoints, and run artifacts out of Git. Track compact manifests and reproducible configurations instead.

## Current checks

Run the meaningful test suite for code changes; install the optional training extra to exercise checkpoint restoration. For documentation/data changes validate manifests and whitespace:

```sh
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
.venv/bin/python -m pytest
git diff --check
```

When implementing code, add a small deterministic smoke run that verifies checkpoint restoration and isolation of sibling branches before launching larger collection jobs.
