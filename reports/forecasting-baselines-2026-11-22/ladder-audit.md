# Cross-scale candidate ladder audit

Read-only metadata audit of the exact eligible runs and existing partitions in a baseline manifest. No predictor was fitted. These are candidate ladders, not verified cross-scale pairs.

The matching key requires an identical full recipe (including nonmissing training-token budget), dataset, metric, and model family. Parameter count and other architecture dimensions may differ. A ladder contains at least two parameter counts.

| Cohort | Eligible runs | Conservative groups | Candidate ladders | Ladder runs | Ladders crossing partitions |
| --- | ---: | ---: | ---: | ---: | ---: |
| ncpl-marin | 1066 | 598 | 51 | 214 | 33 |
| ncpl-steplaw | 1169 | 753 | 100 | 370 | 84 |

## Existing partition spans

| Cohort | Partitions represented in a ladder | Candidate ladders |
| --- | --- | ---: |
| ncpl-marin | development | 3 |
| ncpl-marin | development+test | 4 |
| ncpl-marin | development+train | 16 |
| ncpl-marin | test | 1 |
| ncpl-marin | test+train | 13 |
| ncpl-marin | train | 14 |
| ncpl-steplaw | development+test | 2 |
| ncpl-steplaw | development+test+train | 24 |
| ncpl-steplaw | development+train | 27 |
| ncpl-steplaw | test | 1 |
| ncpl-steplaw | test+train | 31 |
| ncpl-steplaw | train | 15 |

## Interpretation

- Baseline partitions were designed for the baseline comparison, not to separate complete scale ladders. Crossing these partitions is a warning for a proposed cross-scale experiment, not evidence of a baseline scoring error.
- Before evaluating transfer to unseen recipe families, verify anchor/target provenance, union complete ladders with existing dependence groups, and create new partition bindings. An anchor supplied from the held-out family is inference context; call this anchor-assisted prediction, and keep target outcomes inaccessible to fitting and calibration.
- Compare transport against a direct predictor with identical anchor inputs and account for the cost of obtaining the anchor. These counts establish feasibility candidates, not transport performance or novelty.
- This audit recomputes source groups and checks manifest membership, group assignments, counts, and prefix eligibility. The records and loader/schema source hashes must match the baseline manifest. It does not independently verify source provenance or completion semantics.

Full membership, matched metadata, input hashes, and validation results are in audit.json.
