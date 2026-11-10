# Project context

TD Model is currently a research and experiment-design repository. Read README.md and docs/experiment-plan.md before implementing the proposed pipeline.

## Research integrity

- Keep proposals, implementation status, measurements, and external paper claims distinct.
- Do not claim novelty or superiority without a specific supported comparison.
- Preserve complete checkpoint state, parent-run split boundaries, no-change controls, and compute accounting in future experiment code.
- Record dataset/model versions, seeds, action semantics, and failures when implementing experiments.
- Keep credentials, raw datasets, checkpoints, and run artifacts out of Git. Track compact manifests and reproducible configurations instead.

## Current checks

There is no model implementation or training test suite yet. For documentation/data changes:

```sh
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
git diff --check
```

When implementing code, add a small deterministic smoke run that verifies checkpoint restoration and isolation of sibling branches before launching larger collection jobs.
