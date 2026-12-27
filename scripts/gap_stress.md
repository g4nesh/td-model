# Secondary prospective challenge · learning rate and data reuse

This is a separate experiment motivated by the **sealed decisions** of the main study. Qwen and the primary fusion disagreed in only two of 32 groups. The same fusion with its numerical train input masked changed no top choices. At that point no final evaluation labels had been inspected. Keep the main study intact regardless of this result. Score these new groups separately and report an unfavorable or ambiguous result as such.

## Design fixed before the new prefixes

Retain the training engine, two architectures at width 128, two books, fixed validation, and two new paired seeds per cell. Use 3,200 updates at 512 bytes, a fixed cosine schedule and four peak rates of 0.00167, 0.00260, 0.00410 and 0.00640. Use the first 65,536 or 524,288 training bytes per book (25 or 3.125 nominal passes at completion versus 5 or 0.625 at the 20% cutoff). Data are sampled with replacement. Do not change validation. This removes the simple schedule distinction and creates much more reuse. These are new runs on related tasks, with no extra independent texts or architectures.

Use exactly the same 24-run historical fit, 23 numerical estimators, matched masking, 120 ranking policies, 14 Qwen calls per group including four raw calls, and 50/50 standardized fusion as in [the main study](../reports/gap-match-2026-12-27/inference.md). Commit a new plan before the prefixes, then issue forecasts, query Qwen and seal all recommendations before continuing a single new checkpoint. Finish all 64 in a common wave, then reproduce every endpoint and run dense validation. No early stopping, tuning or selecting a new primary based on either audit.

## Interpretation

The main secondary contrast is hybrid minus raw Qwen validation NLL after choosing one finalist per group at identical training and Qwen budgets. A negative value favors the hybrid. Also compare the hybrid with the matched train-input mask, numerical-only and validation-only baselines. The two new seeds are averaged within each of eight architecture × book × data-size cells. Use the same seed 20261227, 10,000 paired cell resamples and linear 95% percentiles as a stability diagnostic only. Show both reuse levels, both books, choice changes, winner retention, excess perplexity and exact shared tokens, plus k = 2 and dense validation using unchanged deployments. Do not promote exploratory winners. The diagnostic "direct_fast_cosine" always takes the largest rate here. The scenario cost formula and the distinction between matched deployment accounting and actual exhaustive pilot expenditure are unchanged.

These experiments test reranking within a supplied menu. They cannot establish that a model can design arbitrary training recipes or reproduce the model that training would have produced.
