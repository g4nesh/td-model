# Recorded experiments

`cloud-2026-11-19/` contains inspectable copies of the original run reports,
manifests, and restoration checks. Its `index.json` records source paths and
SHA256 values. Full source data, saved predictors, predictions, and checkpoints
are preserved in the private GitHub LFS snapshot indexed by
`catalog/artifact_snapshots/latest.json`.

Completed work includes the 96-task public-log configuration comparison, two
NCPL tasks with configuration/history ablations, synthetic branch integration
tests, and a tiny real-text CPU wiring check. These are historical results from
the implementations recorded in their manifests. They do not establish GPU
execution, transferable intervention prediction, or autoresearch compute savings.

Use `catalog/experiment_results.json` for a compact task-specific summary;
incompatible metric scales must not be averaged into one accuracy figure.
