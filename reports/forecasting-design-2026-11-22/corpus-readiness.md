# Corpus readiness for suffix forecasting

Read-only audit on November 22, 2026. Every row of the active
`data/consortium-v2/records.jsonl` was streamed. Its SHA256 matches the catalog:
`12597445b439c27de1df7e661dbadf0a56e325825b913bee926b2f5e5b4cff4e`.
There are **247,153 metric records and 123,386 existing grouping keys**.
Grouping keys are conservative split units, not verified independent recipe families.
Exact predicates, per-source counts, source revisions and input/code hashes are
recorded in [corpus-readiness.json](corpus-readiness.json).

Reproduce using [the read-only audit script](../../scripts/audit_forecasting_readiness.py):

```sh
python3 scripts/audit_forecasting_readiness.py --audit-date 2026-11-22 --output /tmp/fresh-forecast-audit.json
```

The output path must not already exist. Omitting `--output` prints JSON without
writing a file. The script never changes the corpus or downloads data.

| Source | Records / groups | At least two curve points | Positive planned budget | Completed / failed / unknown |
| --- | ---: | ---: | ---: | ---: |
| NCPL Marin | 2,507 / 1,372 | 2,507 | 0 | 0 / 0 / 2,507 |
| NCPL StepLaw | 2,581 / 1,118 | 2,581 | 0 | 0 / 0 / 2,581 |
| Delphi ladder | 172 / 168 | 0 | 172 | 171 / 1 / 0 |
| Delphi hyperparameters | 3,713 / 3,713 | 0 | 3,713 | 3,713 / 0 / 0 |
| PD1 | 98,180 / 47,015 | 84,203 | 0 | 83,647 / 14,533 / 0 |
| LCBench | 140,000 / 70,000 | 140,000 | 140,000 | 0 / 0 / 140,000 |

**No record meets all four structural conditions:** recorded completion,
positive planned budget, at least two curve points, and the last point at the
planned budget (numeric tolerance `rel_tol=abs_tol=1e-8`). This does not mean the
corpus cannot train a forecaster. It means a retrospective forecast at a supplied
observed endpoint must not be described as verified planned-completion forecasting.

NCPL has unknown completion and null planned horizons. Its reported maximum step
is source metadata, not a certified prospective stop budget. LCBench records a
nominal budget of 50 while retaining original labels that include initial/final
evaluations through 51; its metadata explicitly warns about that convention.
PD1 has completion labels but no normalized planned budget. Delphi supplies only
one endpoint per record. None of these facts should be repaired by silently
relabeling records or inventing missing observations.

## Early-prefix availability changes the experiment population

Counts below require **at least two observed points**, at or before the stated
fraction of the last observed step and strictly before that endpoint. Initialization
at step zero counts as a point; these are not necessarily two post-update evaluations.
Failed/censored records are excluded only from the shown regression cohort; they
remain in the audit. Unknown status retains explicit observed-endpoint semantics.

| Source | 1% | 5% | 10% | 25% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| NCPL Marin | 4 | 1,066 | 1,787 | 2,507 | 2,507 |
| NCPL StepLaw | 299 | 1,169 | 1,622 | 2,088 | 2,379 |
| PD1 | 12,112 | 26,630 | 51,674 | 55,336 | 83,647 |
| LCBench | 0 | 140,000 | 140,000 | 140,000 | 140,000 |

A one-point model can cover more records, but may only see initialization. Report
point count and last observed training progress, not just nominal prefix fraction.
For model comparisons, use a common eligible cohort at each fraction. For claims
that observing more training improves accuracy, also report a common cohort across
fractions, alongside availability on the full population. Otherwise changing the
population can be mistaken for an information benefit. No interpolation may create
an observation using a point after the forecast cutoff.

## Target identity and available information

NCPL Marin records C4 validation loss; StepLaw records smoothed training loss.
These are separate targets. The source `outcome.value` differs from the last
stored curve value in 20 Marin records and all 2,581 StepLaw records at
`rel_tol=abs_tol=1e-10`. This is not by itself a corruption finding. Define the
primary trajectory endpoint as the last stored curve value if it must be coherent
with the full curve; reproducing a source's separately reported final target is
a different panel. The JSON retains discrepancy magnitudes.

All active public records declare checkpoint state `none`; none provides nonempty
`metadata.observed_telemetry`. Numeric recipe and scalar curve features are
available; rich state hypotheses require new data or a separate checkpoint source.
NCPL dataset/tokenizer revisions are unspecified. A method cannot infer missing
identities from a favorable fit. Treat source-level differences explicitly and
do not claim cross-tokenizer normalization or arbitrary new-dataset transfer.

The current baseline implementation supplies a declared query horizon and scalar
prefix summaries, fitting separate compatible tasks. It predicts the last measured
curve value for observed-outcome tasks. Its configuration-only mode is a useful
starting baseline, but the existing experiment is not a shared multi-horizon
forecaster. See [baselines.py](../../tdmodel/baselines.py) and
[schema.py](../../tdmodel/schema.py).

## Recommended allocation

Use **NCPL Marin observed-endpoint validation-loss forecasting** as the first
development panel, with explicit prefix availability and grouping. Use StepLaw as
a separate target replication. Use PD1/LCBench for non-LM robustness diagnostics,
retaining numerical failures and source semantics. Delphi is suitable for
configuration-to-endpoint prediction, not prefix extrapolation in this export.

Reserve prospective planned-terminal claims for a new controlled collection or
a richer verified source manifest. Require a fixed training horizon, schedule,
evaluation definition, exact data/tokenizer revisions, seed lineage and completion
status. Preserve the current corpus unchanged.
