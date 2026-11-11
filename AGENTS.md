# Project context

TD Model is currently a research and experiment-design repository with a standard-library protocol validator. Read README.md, docs/experiment-plan.md, docs/branching-protocol.md, docs/statistical-analysis.md, and docs/baselines-and-ablations.md before implementing the proposed pipeline.

## Research integrity

- Keep proposals, implementation status, measurements, and external paper claims distinct.
- Do not claim novelty or superiority without a specific supported comparison.
- Preserve complete checkpoint state, parent-run split boundaries, no-change controls, and compute accounting in future experiment code.
- Record dataset/model versions, seeds, action semantics, and failures when implementing experiments.
- Keep credentials, raw datasets, checkpoints, and run artifacts out of Git. Track compact manifests and reproducible configurations instead.
- Keep the engineering pilot separate from confirmatory evaluation. Pilot labels cannot later become sealed test labels; branches and seeds cannot silently inflate independent family counts.
- Keep the study template, narrative protocols, and validator consistent. Unresolved scientific/resource bindings stay null; never invent measurements or mark a design as frozen to make a check pass.

## Current checks

There is no model implementation or training test suite yet. The unit tests cover the protocol validator only. For protocol/documentation/data changes:

```sh
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
python3 -m json.tool exa-results/novelty-assessment-2026-11-09/sources.json > /dev/null
python3 scripts/validate_protocol.py
python3 -m unittest discover -s tests -v
git diff --check
```

The checked-in design template intentionally fails `--require-frozen` until full-study registration fields are resolved. Do not treat that expected failure as a broken default check or a request to fabricate bindings. Structural validation does not approve training execution or prove experimental validity.

When implementing code, add a small deterministic smoke run that verifies checkpoint restoration and isolation of sibling branches before launching larger collection jobs.
