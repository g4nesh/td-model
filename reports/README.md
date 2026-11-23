# Recorded experiments

The [formal forecasting study](../docs/forecasting-experiment-plan.md) defines
three mechanism studies, matched controls and prospective evaluation. Its
[corpus readiness audit](forecasting-design-2026-11-22/corpus-readiness.md)
records newly computed availability and target-consistency checks; this is not
a new predictor-performance experiment.

The [November 22 forecasting research](forecasting-research-2026-11-22/README.md)
records the clarified primary objective: generalized future-curve and endpoint
prediction. It includes prior art and proposed forecasting experiments, not new
measurements. It supersedes action selection as the main research direction.

Start with the [November 22 results review](analysis-2026-11-22/README.md) for
the public-data findings, the GPU study's zero decision headroom over constant
2x LR, and proposed next experiments. Its script audits all saved prediction
files and preserves exact per-task and per-decision summaries.

The [November 20 GPU execution report](gpu-2026-11-20/README.md) records the
completed 48-parent/288-branch study and its limitations.

`cloud-2026-11-19/` contains inspectable copies of the original run reports,
manifests, and restoration checks. Its `index.json` records source paths and
SHA256 values. Full source data, saved predictors, predictions, and checkpoints
are preserved in the private GitHub artifact snapshot indexed by
`catalog/artifact_snapshots/latest.json`.

Completed work includes the 96-task public-log configuration comparison, two
NCPL tasks with configuration/history ablations, synthetic branch integration
tests, and a tiny real-text CPU wiring check. These are historical results from
the implementations recorded in their manifests. They do not establish GPU
execution, transferable intervention prediction, or autoresearch compute savings.

Use `catalog/experiment_results.json` for a compact task-specific summary;
incompatible metric scales must not be averaged into one accuracy figure.
