# Formal study: generalized forecasts of neural training

Design version 1, November 22, 2026. **Development design, not a frozen registration or a launched experiment.** This is the primary forecasting protocol; the earlier [intervention protocol](experiment-plan.md) remains separate historical work. The [research review](../reports/forecasting-research-2026-11-22/README.md) supplies the broader literature map.

The aim is to discover which representations make training forecasts accurate and transferable, then test one selected method prospectively. The design optimizes information gained per unit of development compute; no claim of a globally optimal design or verified methodological novelty is made.

## 1. Scientific target and information contract

Let C denote the training configuration, S the complete planned exogenous schedule, H the declared training horizon, O[0:c] the observations available by cutoff c, and Y(t) the specified metric. Learn a shared conditional predictor of Y(t) for c < t <= H, with an endpoint forecast and uncertainty. Target initialization, data recipe, precision and evaluation semantics belong in C where available. Future measured LR, norms or losses are not substitutes for a planned schedule.

Two distinct information tracks are mandatory:

| Track | Target-run observations | Main use |
| --- | --- | --- |
| Configuration-only | None; recipe and explicitly permitted historical context only | Forecast before launching a run |
| Fixed-prefix | Measurements through one declared cutoff; primary candidate cutoff 5% | Forecast the entire remainder once |

Secondary prefix fractions are 1%, 10%, 25% and 50%. At each prefix budget, commit a separate forecast. **One visible history must serve every future query in that forecast.** A later query must never unlock additional observations. Forecast refreshes are separate measurements, not replacements for an inaccurate early forecast.

For prospective runs, c = floor(pH) in the declared discrete update/token axis; use only actual observations at or before c. Report the latest observed step and its fraction of H. Never interpolate a prefix using a later measured point. Define eligibility from permitted prefix availability and the predeclared logging contract, not prediction error. Record zero-observation/missing-prefix cases rather than silently moving their cutoffs. Compare models on a common eligible cohort at each cutoff, and use an additional common cohort across cutoffs when attributing changes to additional observation; report full-population availability separately.

The initial scored suffix grid is 10%, 25%, 50%, 75%, 100% of H, retaining only queries strictly after c. For public sparse logs, define query positions from timestamps without reading metric values; record the actual scored positions. Predict those positions exactly instead of interpolating future ground truth opportunistically. The prospective logging grid and evaluation cost must be bound before launch.

**Observed endpoint is a different target from planned completion.** Public development may declare the last measured curve timestamp as its query horizon. Its endpoint is the last measured curve value, not automatically `outcome.value`. This retrospective horizon is an explicit supplied query and may depend on source stopping; it does not establish forecasting an unknown stopping time or completing a planned run. Unfinished records remain labeled accordingly.

The historical `baselines.feature_row` ties its prefix cutoff to each target step. The separate [F1 runner](forecasting-runbook.md) now uses immutable `ForecastCase` contexts and explicit query positions, with tested prefix invariance. It supports retrospective baseline evaluation and prefix-only future inference; it does not implement prospective sealing or the proposed M1–M3 mechanisms.

## 2. Data feasibility and units

The [live corpus audit](../reports/forecasting-design-2026-11-22/corpus-readiness.md) distinguishes development eligibility from prospective evidence. Current NCPL loss curves are useful for retrospective observed-endpoint development, but planned-horizon/completion metadata and detailed provenance are incomplete. Delphi's collected endpoint summaries support configuration prediction, not fabricated prefixes. Existing GPU checkpoints at 30%/60% cannot validate a 5% observation claim. A source's missing fields stay missing.

Start with **one compatible validation-loss cohort**. Marin C4 evaluation loss and StepLaw smoothed training loss are separate experiments. The desired prospective target is validation NLL; tokenizer, evaluation documents, aggregation, unit and horizon remain unbound until selected. Perplexity is a deterministic transform of matching log loss, not an independent outcome. KL requires a new metric contract specifying reference distribution and direction.

Maintain three identifiers with separate purposes:

1. `lineage_cluster_id`: connected aliases, related seeds/configurations, shared initializations, all metrics, siblings, prefixes and augmentations that must not cross partitions.
2. `regime_id`: architecture, dataset, optimizer, schedule family, size and horizon taxonomy used to define transfer panels.
3. `sampling_family_id`: independently sampled recipe family under the prospective population rule; this is the inferential unit.

The current `recipe_family` field often names an optimizer. Neither its 16 labels nor the number of curve points is a count of independent experimental families. Freeze a provenance-grounded construction rule before splitting. Unresolvable public dependence limits the retrospective claim rather than becoming assumed independence.

## 3. Three distinct methodology studies

Each study changes one mechanism, includes a credible matched control, and has a result that would reject its rationale. The ingredients have prior art. A contribution requires a new, supported result against those precedents, followed by a focused novelty review before submission.

### M1 — Transferable progress coordinates

**Hypothesis:** a learned, constrained representation of training progress transfers across horizons or schedules better than raw steps and existing schedule coordinates.

Candidate: a monotone progress coordinate derived from known schedule inputs and configuration, followed by a loss predictor or law-residual head. Prefix state may condition the coordinate, but unknown future norms must be predicted or omitted. Freeze anchors/scale conventions so arbitrary reparameterization cannot be sold as a physical discovery.

Compare identical data, complete schedule information and comparable capacity with (a) raw step/time, (b) cumulative LR and explicit known schedule features, and (c) learned coordinate corrections. Also include a fitted schedule law plus ordinary residual regression. [Functional Scaling Laws](https://arxiv.org/abs/2509.19189v4) and [Multi-Power Law](https://arxiv.org/html/2503.12811v1) are close precedents.

Discriminating tests: hold out absolute horizons and schedule families separately. Evaluate after 5%/10% observed training with endpoint and suffix error. If gains disappear against known-coordinate features or only occur within familiar horizons, do not claim a new transferable representation. If schedule semantics cannot be reconstructed, the corresponding source is ineligible for this mechanism comparison.

### M2 — State information for long-range prediction

**Hypothesis:** inexpensive measurements of internal learning state explain future differences that configuration and scalar curves leave unresolved.

Candidate: a compact encoder of prefix-only per-example/token loss distributions and layer/update/optimizer summaries, trained to predict future residuals conditional on the recipe. Begin with hand-engineered summaries before expensive weight embeddings. [FMS](https://arxiv.org/html/2406.18630v1) and [NeuNeu](https://arxiv.org/html/2601.19831v3) already motivate richer state; adding these inputs alone is not a novelty claim.

Compare (a) configuration/scalar history, (b) loss-distribution summaries, (c) added optimizer/update summaries, and (d) learned versus fixed summaries with matched input/capacity controls. A within-partition shuffle of state among predeclared comparable cells is a sanity check, not a complete causal test.

Cheapest screen: identify near-matched scalar prefixes using development inputs only, then measure their held-out suffix variability. Choose similarity rules and strata without future labels. This diagnoses possible state aliasing; it does not prove it, since noise may explain the differences. Only then collect richer state at the actual early cutoff. Report its logging/evaluation cost. Reject the mechanism if gains disappear under held-out-family tests, matched capacity, or source/scale controls.

### M3 — Cross-scale residual transport

**Hypothesis:** learning how a trajectory changes between related scales transfers better than predicting the absolute target curve directly.

Candidate: forecast a target trajectory as a verified smaller-run anchor plus a learned change conditioned on size, budget and recipe differences. Anchors must have known pairing semantics, compatible metric definitions and availability before the target forecast. Cross-scale correspondence may use relative progress, but must include absolute budgets and both planned schedules.

Compare anchor copying, a law-scaled anchor, direct prediction with the same anchor context, and learned residual transport. Match all historical examples, target-prefix access and tuning budgets. [Meta Models](https://arxiv.org/html/2610.37001v1) and ordinary scaling-law residuals are close comparators. An advantage from supplying only the candidate with extra examples is not a method effect.

Separate zero-target-family-context transfer from **anchor-assisted adaptation**. Same-family completed anchors cannot silently enter a purported zero-shot family holdout. Related anchors and target runs stay in the same held-out partition; only explicitly permitted anchor outcomes become inference context, never fitting, selection or calibration data. Register zero, one or a fixed number of anchors and their cost. A nonzero allowance makes the primary claim anchor-assisted, and applies identically to the baseline. Test a new largest scale and held-out recipe combinations. Reject a transport claim if a matched-context direct predictor explains the gain. Unverified pair identity blocks this study on that source.

## 4. Baseline ladder and efficient search

| Level | Required comparison | Why it matters |
| --- | --- | --- |
| Cheap sanity | Last observation where available, training-only mean, nearest-run retrieval, prefix curve fits | Detects trivial forecast tasks and preprocessing errors |
| Strong numeric | Trees, small MLP ensemble, TabPFN where compatible; law plus residual | Establishes whether a new representation helps beyond ordinary regression |
| Released forecasting | Applicable NCPL, LC-PFN/FT-PFN/ICICLE and schedule-law models | Connects claims to existing forecasting methods |
| Mechanism control | Same features/data/capacity except the single proposed mechanism | Separates new mechanism from information or compute advantages |

Configuration-only and prefix-conditioned models have separate leaderboards. Methods unable to operate at zero prefix are marked unsupported. Track external pretraining data and compute; an exposed public evaluation set is not clean if already included in a released model's training. Report paper-protocol reproductions separately from comparisons under this design.

Use common outer development cases and an inner group split for tuning. With too few groups, use fixed configurations and descriptive scores. Select baselines and candidates by family-balanced terminal MAE at the primary prefix on development data; ties use measured inference cost then lexicographic ID. Register configuration allowlists, fitting attempts and measured resource caps before each screen. Count failures/timeouts as attempts. Parameter count alone is not matched compute.

Screen M1 and M3 on eligible existing logs first. M2 collection depends on the ambiguity screen. Promote a mechanism only if its paired development improvement clears a predeclared practical margin, survives its ablation and stays within the error/cost frontier. The margin is unresolved until baseline/error-noise measurements exist. Do not select architecture width, number of regimes, and features from the same reported outer score without labeling the result selected-development performance.

Combine at most the surviving mechanisms, using a small factorial ablation: two survivors require all four on/off combinations. Three survivors require all eight combinations or an explicitly restricted interaction claim. Do not jump directly to an all-components model whose improvement cannot be attributed. Three fixed predictor-fitting seeds are a useful development stability check, but do not add independent evaluation families.

## 5. Stages and decision gates

| Stage | Work | Exit requirement |
| --- | --- | --- |
| F0 | Audit sources, target semantics, grouping, feature availability and immutable cutoff queries | Eligible manifest and invariance checks; exclude unsupported claims explicitly |
| F1 | Strong baseline frontier using retrospective records | Error by prefix/horizon, compute ledger and failure analysis; no GPU collection required by default |
| F2 | One-mechanism comparisons, then limited combinations; a small targeted pilot if needed | At most one candidate and one strongest baseline selected; estimated residual variance/cost |
| F3 | Fresh prospective confirmation on one declared population and primary cutoff | Frozen artifacts and sampling; predictions committed before each unseen outcome; complete accounting |
| F4 | Separately registered transfer panels or measurement-replacement study | Evidence for that named transfer or actual savings claim |

Public logs and existing GPU outcomes are exposed development evidence. Repartitioning them cannot make them prospectively untouched. The previous illustrative 72-run grid is not a powered sample size and is not automatically adopted here. Choose actual collection counts through pilot-compatible precision/power scenarios, accounting for family variance, missingness, repeat variability and measured costs. Sample size remains null until justified.

Size, absolute horizon, schedule, data, architecture/optimizer and compound shifts are separate panels. Freeze the definitions and admissible source range before fitting. A 5%-to-100% forecast is 20× relative to the last allowed budget, but does not itself test durations beyond the meta-training range. Compound shift comes last because failures there are harder to diagnose.

## 6. Estimands, precision and failures

For successful, fully observed run j in independent family g, define d_gj = |baseline prediction - Y_gj(H)| - |candidate prediction - Y_gj(H)|. Average runs equally within family, then average contributing families equally. Positive Δ favors the candidate. **Primary: Δ for terminal validation NLL at the 5% fixed prefix on new families within the registered regime.** It conditions on successful measured completion; it is not expected loss over divergent runs.

The registry must specify how families with partial or zero successful support enter this conditional target and report all launch families, success counts and the contributing-family count. Success is a property of the one shared underlying training run, never method-specific filtering. If there are no successful outcomes, the numeric estimand is undefined.

Default primary inference is a paired whole-family percentile bootstrap (10,000 draws, seed 20261122), conditional on the fitted predictors. Resample paired predictions and all associated runs together; do not resample checkpoints as independent examples. Require the one-sided 95% lower bound for Δ to exceed the frozen practical improvement margin. This approximate procedure needs sufficient independent families; the minimum is bound by pilot-based coverage/precision checks, not an arbitrary universal threshold. Undefined-support bootstrap draws make the inference unsupported; do not discard them. Predictor refitting variation requires separate outer refits.

Report terminal MAE/RMSE, median and 90th/95th-percentile errors, fixed-grid suffix error with equal within-run query weights, per-family effects, and the fraction within a prespecified absolute tolerance ε. The 0.01-nat example in the research review is illustrative, not the chosen ε. Raw incompatible metric units are never averaged across cohorts. Choose the tolerance from practical use and measurement noise before final evaluation.

Keep all planned cases in status reporting: successful, algorithmic/numerical failure, registered per-run resource failure, infrastructure/budget censoring, integrity invalidity, and invalid predictor output. Numeric error has no defined target when training failed. A status predictor is a separate task with its own labels and proper scores; source-filtered successful logs cannot validate it.

If a predictor omits or returns an invalid primary output, the primary comparison is invalid rather than being scored on the cases it chose to answer. For tolerance-hit diagnostics, invalid outputs are misses on identified numeric targets. Abstention must reduce reported coverage. Infrastructure-censored numeric outcomes cannot be bounded for raw unbounded MAE without additional assumptions: default confirmation is inconclusive if required ground truth remains unresolved. Integrity violations quarantine the affected evaluation and prevent a selective success claim.

One candidate, one matched-information baseline, one cohort and one prefix define the primary comparison. Other methods, shifts and cutoffs are exploratory unless a separate multiplicity plan is frozen. Do not change endpoints or add families after seeing effects. A changed candidate needs a fresh confirmation cohort.

## 7. Uncertainty and evaluation-data boundaries

Fit and select models without calibration labels, then fit the predetermined calibration rule using disjoint source families. Assess native units, proper distributional scores, empirical coverage and interval width together. Freeze a useful-width criterion before claiming replacement-quality predictions; infinitely wide intervals are not success.

For an optional simultaneous curve band, one possible calibration score is the maximum standardized residual over the fixed query grid and declared runs within a calibration family. The same family construction and grid must apply at evaluation. With n independent calibration scores and nominal miscoverage α, use rank ceil((n+1)(1-α)). If it exceeds n, a finite empirical band is unsupported. Marginal intervals do not imply whole-curve coverage. Source exchangeability gives no automatic guarantee under size/data/architecture shifts.

Keep optimizer-training examples, observed-prefix monitoring examples, outcome-evaluation examples and a final audit partition explicitly versioned where feasible. Forecasting a monitoring metric's continuation and forecasting a separate held-out metric are different tasks. For the latter, freeze its definition and keep later values sealed. Feature extraction and evaluation must not alter training RNG/state; verify this before collecting rich measurements on the actual device.

## 8. Forecast receipt and acceptance tests

The full prospective replay/collection service must produce a receipt for every method/run/prefix, with:

```text
protocol/code/model/preprocessor/calibrator hashes
run ID, lineage cluster, sampling family, regime and partition
metric/evaluator/tokenizer/data hashes; target kind and planned/query horizon
cutoff step, last actual observation step, visible-prefix hash
planned schedule hash; anchor IDs/hashes, availability and charged cost
query positions, point forecasts, uncertainty outputs, output status
forecast commit time, outcome available/open time, immutable prediction hash
hardware and feature/inference cost; all attempts and deviations
```

Store future truth separately. Freeze the whole confirmation method before its outcomes, and each run's forecast before its unseen suffix is revealed. Time receipts supplement hashes and access logs; a self-written timestamp alone does not prove sealing. A full replay adapter must pass these behavioral checks before training comparisons:

1. Perturb/remove every future metric and future observed state: visible features and predictions remain unchanged.
2. Change a future query time: history hash and last observed step remain unchanged for that forecast.
3. All aliases, metrics, branches, prefixes and related repetitions remain in one partition.
4. Test rows cannot change fitted transforms, retrieval pools, residual laws or calibration.
5. Missing early samples stay missing; no future-assisted interpolation or normalization.
6. Target horizon, metric and endpoint aggregation agree; discrepancies are rejected or explicitly separate tasks.
7. All methods share the same permissible context and truth support; missing outputs remain visible.

The linter validates the design template's structural safeguards only. It does **not** implement these runtime tests or authenticate external artifacts. The separate F1 runner and diagnostics now test fixed-prefix behavior, train-only fitting, group boundaries, prediction receipts and score reproduction. They forecast multiple horizons within one source cohort; they do not establish prospective access control or generalized transfer. The corpus audit validates recorded counts and availability.

## 9. Resource and registration workflow

Profile CPU/GPU fitting, feature extraction, inference, evaluation and storage before committing to numerical caps. Separate development estimate, contingency reserve and protected confirmation reserve. For each resource, admission requires:

```text
development_estimate + cap * (contingency_fraction + confirmation_fraction) <= cap
```

Both reserves are unspent allocations; their sum must be below one. A CPU-only screen may have zero GPU cap/estimate. Bind a new stage allocation before spending the protected confirmation reserve. Counts of models/curves are not GPU-hour estimates. Record actual allocated/billable time as well as device-active work, failed fits and retries. Never rent or terminate a GPU implicitly.

Use [the machine-readable template](../protocols/forecasting-study-template.json):

```sh
python3 scripts/validate_forecasting_protocol.py
python3 scripts/validate_forecasting_protocol.py --require-frozen
```

The first command checks a valid design with unresolved bindings. The second must fail on the checked-in template. **Frozen validation means F3 confirmation-readiness**, not permission to begin F1/F2 fitting. Development stages need their own scoped immutable run manifests with source/split/query contracts, trial allowlists and profiled caps; they cannot yet bind a selected model artifact. Before F3, create a separate immutable registration copy and bind manifests, concrete metric/population, independent counts, resource estimates/caps, practical thresholds, inference and calibration artifacts, selected model/baseline, and preflight evidence. `forecast_sealing_preflight` records a successful rehearsal of prediction-before-outcome access control, not nonexistent future-run receipts. Actual per-run time/hash/access receipts are required after launch and checked during scoring. Empty anchor context is an explicit zero-allowance manifest. Structural success is not scientific approval, verified power, or authorization to spend.

Preserve all attempted runs and exposed development decisions. Commit compact manifests/reports; archive new large artifacts with the existing snapshot tooling only after a meaningful artifact-producing batch. No duplicate snapshot is needed for this design and availability audit.
