# Recorded experiments

Start with the [December 26 one-shot forecast pilot](forecasting-pilot-2026-12-26/README.md)
and [interactive replay](forecasting-pilot-2026-12-26/replay.html). The pilot
compares relative and raw query time, holds out the largest Marin size,
and tests a smaller-run reference in the earlier WikiText sweep.

See the [November 22 fixed-prefix forecasting results](forecasting-baselines-2026-11-22/README.md)
and [interpretation](forecasting-baselines-2026-11-22/interpretation.md) for the original comparison.
The original baseline screen and supplementary configuration-only MLP control
contain 174 completed fits on the common 2,235-record logging-dense cohort;
18 profiling fits are separate. This is retrospective observed-endpoint
development evidence. The [forecasting runbook](../docs/forecasting-runbook.md)
documents the implemented runner, explicit future inference and audit commands.

The [formal forecasting study](../docs/forecasting-experiment-plan.md) defines
three proposed mechanism studies, matched controls and prospective evaluation.
The December pilot tests limited components of these ideas. Its results do not
complete the proposed studies. The
[corpus readiness audit](forecasting-design-2026-11-22/corpus-readiness.md)
records newly computed availability and target-consistency checks; this is not
a new predictor-performance experiment.

The [November 22 forecasting research](forecasting-research-2026-11-22/README.md)
records the clarified primary objective: generalized future-curve and endpoint
prediction. It includes prior art and proposed forecasting experiments, not new
measurements. It supersedes action selection as the main research direction.

The earlier [November 22 results review](analysis-2026-11-22/README.md) covers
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
