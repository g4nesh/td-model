# Complete-state branching protocol

**Status: proposed full execution contract.** A bounded collector and integrity tests are implemented; actual CPU/GPU execution is recorded in the [runbook](experiment-runbook.md) and [November 20 GPU report](../reports/gpu-2026-11-20/README.md). Those engineering studies do not establish implementation of every requirement below. This document specifies how to obtain training-intervention labels for the staged protocol. The [experiment plan](experiment-plan.md) owns the hypothesis, workload matrix, statistical analysis, and decision gates. The [research assessment](../exa-results/novelty-assessment-2026-11-09/assessment.md) explains why passive training curves, weight-only checkpoints, and short adaptation probes do not establish the intended claim.

The unit is a parent training trajectory and its matched continuations. Nine outcomes from one parent are correlated observations. They are not nine independent experiments, and overlapping telemetry windows do not increase the independent-parent count.

## 1. Stages and execution scope

| Stage | Required work | Permission to draw conclusions |
| --- | --- | --- |
| E0: integrity and profiling | Tiny deterministic CPU run, then representative GPU runs; verify complete restoration, isolation, action semantics, evaluation isolation, and measured resource requirements. | Engineering evidence only. Freeze the execution contract and numerical tolerance before inspecting nontrivial action outcomes. |
| E2: feasibility pilot | Eight preregistered, independently initialized parent trajectories; one checkpoint at exactly 50% of each horizon; the full Cartesian product of LR and weight-decay multipliers `{0.5, 1, 2}`. This plans **72 outcomes**. | Explore feasibility and estimate variance/cost. Eight parents cannot establish broad transfer or train a foundation model. |
| E3: later confirmation | Fresh parent trajectories from independently sampled recipe families in the same declared model/data setting, under a separate frozen manifest. Set sample size, family allocation, analysis, thresholds, and budget using E0/E2 information before opening E3 outcomes. Workload shifts belong to E4. | Only the prespecified comparisons support confirmatory claims. No optional sample-size extension after seeing E3 effects. |

E1 public-data benchmarking, where used, does not manufacture checkpoint-fork labels. Its runs have separate provenance and cannot be counted among the eight E2 parents.

For a few-GPU implementation, use one GPU per training process and schedule siblings serially on a fixed device class. Parallelize independent parents only when memory, GPU allocation, and accounting are isolated. Distributed training is a later protocol revision requiring per-rank state and additional restoration tests. E0 CPU and GPU suites may use different tiny workloads; equivalence is tested within the same environment, never CPU against GPU.

The E2 parent cohort is fixed before running it. Record configuration-family membership, independent initialization and data/dropout seeds, and allocation to workload cells. A parent that fails before its midpoint remains an attempted parent with no eligible fork; do not quietly replace it until eight favorable checkpoints exist. Report planned, attempted, eligible, and completed counts separately. Related configurations or shared starting weights must share a grouping identifier and must not be presented as independent families. E2 is an engineering pilot, not a source of confirmatory significance claims; E3's independent-family sampling and inference rules belong in its frozen statistical plan.

The default execution route is `full_parent_reuse_control`: train the unchanged parent through its original horizon while saving the complete midpoint state, then execute the eight changed continuations from that state. The parent's verified, exactly matched unchanged endpoint supplies the ninth action outcome. Record this route explicitly. The alternative `prefix_then_nine` stops the parent at midpoint and executes all nine continuations separately; it has the same nominal token work but a different physical execution ledger. A control-reuse validation failure disables reuse and stops the affected block until its integrity issue is resolved; it does not justify silently substituting an approximate endpoint.

## 2. Freeze a runnable manifest before collection

No E2 job starts with unspecified values in these fields:

- Protocol version, code commit and clean-tree status, container/environment digest, Python/framework/CUDA/driver versions, GPU type/count, precision, kernel implementations, compiler flags, deterministic flags, and TF32 policy.
- Model/tokenizer revisions, architecture, initialization procedure, optimizer implementation and all parameter-group membership, baseline schedule, nonzero decay for decayed groups, clipping rule, dropout, loss normalization, and evaluation implementation.
- Dataset revisions and hashes, provenance/deduplication reports, immutable split and batch-order manifests, packing/masking policy, sequence length, microbatch size, accumulation count, and seed derivation.
- Even terminal optimizer-update count `T`, midpoint `k = T/2`, exact token accounting, observation cadence, checkpoint cadence, full action menu, action application order, and planned continuation replicates.
- E0 numerical tolerances and comparison rules, algorithm-failure criteria, retry policy, outcome visibility/access rules, feature allowlist, parent grouping, and statistical-plan reference.
- Measured resource profile, maximum simultaneous allocations, GPU-hour and monetary hard caps, per-job wall-time limit, retry reserve, storage quota, and who/what records actual allocation intervals.

Use a canonical serialized manifest and SHA-256 content digest. Changing a scientific field creates a new protocol/experiment ID; it does not edit an active experiment in place. Pin software and data rather than relying on floating `main`, `latest`, or model names alone. Raw data, checkpoints, credentials, and run artifacts stay outside Git; commit compact manifests and schemas only.

## 3. Immutable identity and lineage

Each persisted object has a stable ID, parent references, content hash, and creation event. IDs are identifiers, not model features.

| Object | Identity and required linkage |
| --- | --- |
| Experiment | Protocol/configuration/environment/data manifest hashes; stage; frozen cohort and action-menu hashes. |
| Parent | Experiment ID; workload/configuration-family ID; initialization, data and stochastic seed tuple; split assignment; origin checkpoint hash if any. |
| Fork checkpoint | Parent ID; successful update index; token counters; complete-state content hash and physical-file SHA-256; telemetry-prefix hash. |
| Action | Canonical typed action `{lr_multiplier, wd_multiplier, semantics_version}`; never an unparsed free-text patch. |
| Continuation replicate | Parent/checkpoint and explicit seed policy. The primary pilot has one matched continuation replicate; later replicas apply the same replicate policy across every action in their preregistered complete-menu or diagnostic panel. |
| Branch | Checkpoint hash + action ID + replicate ID + environment/horizon contract. Stable across infrastructure retries. |
| Attempt | Branch ID plus monotonically increasing attempt ID; allocation/device IDs; start/end/heartbeat times; resume checkpoint; exit/failure events and costs. |
| Observation/outcome | Branch ID and attempt lineage, update/token position, split/evaluator hash, metric units/aggregation, status, artifact hash, and visibility state. |

Checkpoint bytes are immutable. Restore into new model/optimizer objects and new storage, never by aliasing mutable tensors from a sibling. Use append-only event records; write artifacts atomically and publish their hashes only after durable completion. Verify bytes before every restore and again after siblings finish. Physical-file hashes need not match two separately serialized copies; use an independently specified canonical digest of named tensor dtype/shape/bytes and scalar state for semantic comparisons.

Cache reuse is exact-match reuse, not nearest-neighbor reuse. A prior successful control can supply the unchanged outcome only when the complete checkpoint, continuation seed policy, environment, data sequence, update horizon, evaluator, and action semantics match, and the applicable no-change equivalence checks have passed. Record the original outcome/artifact IDs and charge its physical execution once. For the default route, verify the midpoint is the ancestor of the uninterrupted endpoint, the baseline continuation used the frozen policy/data sequence, and the current E0 resume-equivalence receipt covers that recipe/environment. The uninterrupted trajectory is the executed unchanged control; E0 establishes the restoration contract used by its siblings. Retain the scope of that receipt rather than asserting an unperformed per-parent replay. Any extra replay required to establish equivalence is real compute. An approximate endpoint, a weight-only match, or a different seed is not an unchanged control.

## 4. What a complete checkpoint contains

Save at a quiescent **completed optimizer-update boundary** after optimizer/scaler and scheduler bookkeeping, with gradients cleared and before loading the next microbatch. Synchronize device work first. Save:

- Every parameter and persistent model buffer, including running statistics; exact parameter names/group membership and tied-weight identities.
- All optimizer tensors, moments, step counters, group hyperparameters, master FP32 weights where used, and implementation-specific state. Preserve momentum history; never reconstruct it from weights.
- Baseline scheduler state, successful update index, next baseline LR/decay values, and the branch action wrapper/state. Restoring an already intervened branch must not apply its multiplier a second time.
- Python, NumPy, framework CPU, all used CUDA-device, and explicit generator states; sampler and augmentation generators; any reproducible library RNG relevant to the workload.
- Exact data manifest/order, next sample/token cursor, epoch/permutation state, packing buffers, and consumed-token counters. Checkpoints capture the next item to consume, not a prefetched loader's advanced cursor.
- Precision/scaler state, gradient-accumulation position, loss-normalization state, train/eval flags for every module, and any stateful training callbacks or moving averages. In this pilot accumulation position must be zero and no gradients may be pending; fail if it is not.
- Configuration/environment hashes, parent/branch/attempt lineage, telemetry position, and integrity-check digest.

The first implementation should use pretokenized fixed-length records and a replayable sampler with `num_workers=0`, no stochastic augmentations, and no asynchronous prefetch across save points. This avoids pretending that a worker seed alone restores worker queues or packing state. Enabling worker/prefetch pipelines later requires a tested exact-resume design. A newly introduced EMA, cache, callback, sharding layer, or fused optimizer is a new state obligation.

Do not serialize in-flight autograd graphs. A request to stop during accumulation waits for the next safe boundary when possible. A hard interruption resumes from the last durable full checkpoint and replays lost work; charge all attempts, including replayed tokens. It must not start a new intervention from the original parent and call that the same continuation.

## 5. Update, action, and horizon semantics

Let `u` count **successful optimizer updates already completed**, starting at zero. Freeze an even `T`; fork after update `k = T/2`. The next update is `u+1`. Every successful branch ends after update `T`, with the same training examples, token order, and number of optimizer updates. There is no early stopping based on apparent improvement.

Use fixed sequence length, microbatch size, accumulation count, and effective batch throughout. Register exactly which next-token positions contribute to the loss, including EOS, padding, packed boundaries, and ignored labels. Construct batches so the number of contributing target tokens per update is fixed. Log both input tokens processed and loss-bearing target tokens; neither is interchangeable with padded token slots or examples. If a future variable-length implementation cannot guarantee this contract, preregister an exact common batch sequence and boundary-aligned horizon as a different protocol instead of rounding token budgets separately for each branch.

The primary pilot favors BF16 without dynamic loss scaling when supported and validated; FP32 is an E0 option. If FP16/scaling is used, its initial and changing scaler state must be preserved. A detected nonfinite gradient or overflow that would skip an optimizer step is a terminal algorithm failure for this pilot: do not silently consume a batch, advance the schedule, or extend the horizon to compensate. Log the attempted microbatches/tokens and successful-update count separately. The action cannot change precision or overflow handling.

For each update: consume the fixed accumulation block; accumulate gradients using the frozen normalization; unscale once if applicable; measure the prespecified pre-clip norms; apply the frozen global-norm clipping rule once; perform the optimizer update (including AdamW's internal decoupled decay); update scaler bookkeeping; increment the successful-update counter and baseline scheduler once; clear gradients. Whether clipping is disabled or enabled, its threshold, epsilon, norm, and nonfinite rule are immutable across actions.

For parameter group `g` and next successful update `j`, define baseline policies `eta_base[g,j]` and `wd_base[g,j]` from the original recipe's absolute progress. The wrapper materializes:

```text
eta_branch[g,j] = lr_multiplier * eta_base[g,j]
wd_branch[g,j]  = wd_multiplier * wd_base[g,j]   if group g is decayed
wd_branch[g,j]  = 0                            otherwise
```

The fork's action takes effect at update `k+1` and remains through `T`. Preserve scheduler progress; do not restart warmup or cosine decay, alter the terminal horizon, multiply the already scaled current LR, or mutate the scheduler's baseline into a scaled baseline. A scheduler that overwrites the group LR must be wrapped so the scaled absolute baseline value is applied at **every** optimizer update. Verify the actual LR and WD used, not just the configured multiplier. Resume preserves the wrapper state and uses the same rule once.

Every decayed group has nonzero baseline decay; explicitly exempt groups such as biases/norm parameters stay at zero. Their membership is hashed and fixed. Momentum/betas, epsilon, clipping, architecture, training data, optimizer resets, accumulation, and arbitrary code patches are outside the action menu. The `{1,1}` action is bit-for-bit the same policy as continuing unchanged, subject only to the registered floating-point tolerance.

For AdamW, the approximate decay factor is `1 - eta_branch * wd_branch`; changing LR also changes effective shrinkage. Record both multipliers and their product. A model discovering this known coupling is not evidence of a new optimizer interaction. Measure joint effects against paired controls rather than assuming they add linearly.

## 6. E0 acceptance tests before nontrivial outcomes

Use tiny, short, fixed workloads first. Save fixtures outside Git and retain compact acceptance receipts. An E0 fixture is engineering data and cannot later become an E3 held-out example.

1. **Uninterrupted versus resumed unchanged.** Run a baseline through `T`, recording midpoint state and prescribed subsequent states. In a new process, resume `{1,1}` from that midpoint through `T`. Compare the full state, consumed sample IDs, token counters, actual LR/WD sequence, telemetry, and final evaluation—not just final loss.
2. **Sibling isolation.** Restore two siblings from the same immutable checkpoint. Update one; assert the other and source artifact are unchanged, including optimizer/scaler tensors, storage, RNG and data cursors. Subsequent siblings start from fresh objects/processes.
3. **Branch-order invariance.** Execute a fixed action order and its reverse in isolated fresh processes, restoring the same checkpoint and stochastic state each time. For each action, compare matching state traces/outcomes under the registered rule. Randomize E2 scheduling with a separate scheduler RNG; order must not leak into training RNG.
4. **Persistent action semantics.** On a short schedule containing warmup and decay transitions, check actual per-update LR and group WD for all nine actions, before and after an interrupted-branch resume. Verify zero-decay groups, no compounding, original horizon, and unchanged optimizer moments at fork.
5. **Evaluation and feature isolation.** Insert an evaluation/feature-extraction call in one continuation and omit it in its twin. The subsequent training states and batches must match. Test multiple nested module modes and separate evaluation RNG.
6. **Interruption and accounting.** Interrupt during accumulation and after a durable checkpoint. Resume from the correct safe state, retain branch identity/action, replay only required work, and reconcile all attempts/costs. Inject a nonfinite gradient, infrastructure interruption, and budget stop to verify distinct statuses and null labels.

CPU acceptance uses deterministic operations and bitwise equality for numeric state within the same environment. GPU acceptance first enables deterministic algorithms and fixes kernel/precision choices. Register hardware/dtype-specific `atol`, `rtol`, maximum loss deviation, compared tensors/positions, and maximum observation horizon from **no-change E0 replays only**, before inspecting E2 intervention outcomes. Integers, data order, RNG state, action values, and protocol hashes always require exact equality. A floating tolerance must apply elementwise to declared state tensors as well as metrics; a matching final loss cannot excuse mismatched moments or data.

Unsupported deterministic kernels, unexplained drift, or failed isolation block E2. If deterministic GPU numerics require a documented tolerance, keep the observed replay-noise scale with the results and flag effects at that scale as unresolved. Do not loosen thresholds after inspecting intervention rankings. A change of device class, driver, precision, kernel, world size, or data loader invalidates the relevant receipt and requires E0 again. Same-env reproducibility does not establish cross-platform reproducibility.

## 7. Non-mutating evaluation and data separation

Create four physically disjoint logical data partitions before any run. They may be stored as separate immutable manifests over deduplicated documents, but no source document/chunk family can cross their membership boundaries.

| Partition | Allowed use |
| --- | --- |
| Training | Gradient updates and parent/branch continuations only. |
| Control validation | Prespecified live telemetry, curve features, and decision/probe signals. Its exposure frequency is identical where comparator information is matched. |
| Terminal outcome validation | One outcome evaluation at the common terminal horizon. Supplies source-predictor labels and the prespecified intervention benchmark endpoint. Target/evaluation-parent results stay sealed until predictions and selections are frozen. |
| Final audit test | Final audit of frozen selected policies and preregistered comparators. Never an input, tuning signal, action-selection criterion, or reason to change a conclusion after the fact. |

Pin corpus/version/license, document IDs, source lineage, normalized-text exact hashes, near-duplicate grouping method and threshold, tokenizer/packing recipe, and deduplication exclusions. Split original documents before chunking, keep near-duplicate/source families together, and audit cross-source overlap where feasible. A named dataset split is not proof that excerpts or repackaged copies are disjoint. Record unresolved contamination; do not claim clean transfer where it remains material.

Separately split **parent/configuration families** for predictor train/development/evaluation. Every branch, checkpoint, window, augmentation, and continuation replica from a parent stays together. Do not use final evaluation-family outcomes for preprocessing, feature selection, calibration, scheduling, or model selection. E2 pilot outcomes may inform E3 design and therefore cannot also be E3 confirmation. Shared text across different parents is allowed within a declared training domain; it does not create independent dataset-level evidence.

Evaluate either a restored read-only copy or a guarded model in place. Save/restore all RNG states and each module's original mode; use inference/no-grad mode, a separate evaluation loader/generator, and the frozen loss aggregation. Hash-check parameters, persistent buffers, optimizer/scaler/scheduler, training data cursor, counters, and flags before/after. Do not call `model.train()` blindly if some submodules were intentionally in eval mode. Evaluation must not advance the training sampler, alter normalization buffers, consume training dropout RNG, update EMA, or leave gradients/caches that affect subsequent work. Synchronize asynchronous GPU operations before declaring the guard passed.

Terminal loss is token-weighted sum of negative log likelihood divided by the recorded number of eligible target tokens under the frozen mask; averaging batch means with different token counts is not equivalent. Record sum and denominator along with the mean. All terminal outcomes use the same evaluator/data manifest for their comparison cell. A final audit must not rerank actions using audit labels; evaluate the choices frozen from the permitted information.

## 8. Features, labels, and visibility

Freeze a feature schema before collection: numerical static configuration, model/domain descriptors, observed control-validation/training telemetry, per-layer or quantile optimizer/gradient summaries, action encoding, and remaining horizon. Record each feature's observation cutoff, derivation version, dtype/unit, and availability mask. Any prefix normalization uses only observed data; cross-run scaling/imputation is fitted only on source-training parents.

At a fork, all nine candidate predictions share the same pre-action prefix. Branch suffix telemetry, terminal outcome-validation loss, future failures, completed-action cost, execution order, cache/retry status, parent ID, and final audit metrics are excluded from base-predictor inputs. In the default full-parent route, the parent may already have completed by the time forks are scheduled: features must nevertheless be reconstructed only from the immutable midpoint prefix, and its final loss and post-midpoint telemetry remain sealed from prediction/selection. An unavailable future baseline outcome may never be replaced by reading the already completed parent's answer. A measured-probe comparator has a separately declared feature set and measured cost. A missing norm is `null` with a reason/mask, not numeric zero. A feature extraction error is not hidden by silently deleting the parent.

Persist prediction/selection artifacts, model/preprocessing hashes, information-access hashes and timestamps **before** opening target-parent outcomes. Offline source labels may be used to fit predictors; evaluation-parent labels may not. An append-only access log records when each sealed label set was opened. E2 analyses are explicitly exploratory unless their choices were frozen beforehand; labeling an opened pilot split “test” does not make subsequent tuning confirmatory.

For successful matched endpoints:

```text
advantage(s,a) = outcome_loss(s,{1,1}) - outcome_loss(s,a)
```

If either endpoint is missing, nonfinite, failed, or at a different horizon, advantage is `null`, with endpoint status references. Failure labels and probabilities are separate targets. A missing unchanged control makes all paired advantages at that checkpoint undefined; it must not remove that parent from cohort/failure accounting. Final-horizon action regret and failure-aware selection follow the frozen statistical plan; never turn divergence into an invented finite loss.

## 9. Failure, interruption, and retry rules

| Status/event | Handling |
| --- | --- |
| `success` | Reached exactly `T`, integrity checks passed, finite terminal outcome and evaluator receipt present. |
| `algorithm_failure` | Nonfinite loss/gradient/state, scaler overflow that would skip an update, or a separately preregistered finite-divergence criterion. Record subtype and first failing position; no terminal-loss imputation or recovery with a milder action. |
| `resource_failure_oom` | The action cannot complete under the frozen isolated allocation/batch/precision contract. Keep separate from numerical divergence; do not shrink batch size or change kernels/precision to rescue it. |
| `interrupted_infrastructure` | Verified external preemption, device loss, storage/network outage, or process interruption unrelated to training numerics. Resume the same branch from its last durable full state. This is an event, not a model-failure label. |
| `infrastructure_exhausted` | The frozen infrastructure retry limit is exhausted. Outcome is censored/missing, with reason and all incurred cost. |
| `budget_censored` | Hard resource/time cap prevents completion. Preserve partial observations and exact progress; do not classify it as a successful low-loss run or algorithm divergence. |
| `integrity_invalid` | Wrong hash, unsupported state restore, data/evaluation leakage, or failed invariance. Quarantine affected artifacts and stop the affected comparison block. Repair under a new protocol/receipt; no favorable subset selection. |

Default pilot allowance: at most **one infrastructure retry per branch**, only with the identical contract; its reserve is budgeted before launch. A scheduler cancellation before work starts is recorded but consumes no scientific replicate. An OOM caused by an independently verified competing process may be infrastructure failure under the registered classification rule; do not reclassify unexplained failures after seeing results. Code bugs and reproducible crashes trigger integrity investigation, not a sweep through seeds until something succeeds.

Use separate branch and attempt IDs. A retry retains all failure/interruption events and charges replayed compute; no best-of-retries outcome selection. Retry from the newest valid **branch** checkpoint, preserving the original action and realized stochastic sequence. If only the parent checkpoint survives, exact replay of that same branch is allowed within the retry budget, with all duplicated work charged. Successful action replicas under deliberately different continuation seeds receive distinct replicate IDs and are analyzed as replicas, not retries.

## 10. Matched randomness and probes

The primary nine siblings restore the same data ordering and RNG state. In this LR/WD-only pilot, architecture/control flow is fixed, so the intended common random numbers include the same microbatches and dropout draws. Audit sample IDs and generator states at scheduled boundaries. Matching initial seeds alone is insufficient if evaluations, workers, retries, or state-dependent code consume different RNG streams. Numerical divergence may end a branch early; do not force it to continue for apparent symmetry.

Common randomness reduces variance of paired comparisons; it does not identify an expectation over every possible continuation. Replicas used to estimate full-menu outcomes must be planned as complete matched action blocks with a frozen continuation-seed transformation and enough budget for every sibling. A cheaper, separately registered repeat panel may include unchanged and a fixed subset of extreme/joint actions to diagnose label noise; match the continuation seed across that panel and do not present it as a replicated full-menu oracle. Register its membership before outcomes. Do not add replicas selectively to actions that appear promising. Parent remains the grouping unit, with replicas nested within it.

The default real-probe comparator is **`successive_halving_promote`**, specified in [the baseline protocol, section 8](baselines-and-ablations.md#8-real-probes-separate-horizon-matching-from-budget-matching). Probes start as isolated forks of the same complete checkpoint and use only permitted control-validation signals for ranking. With remaining baseline token budget `R`, execute three registered stages:

1. Apply each of the nine actions once and run every admissible probe to `R/64` additional tokens.
2. Select the best three using the frozen monitoring-loss/trend rule and tie break; restore each survivor's **own complete probe state** and continue it to `R/16` additional tokens from the original fork.
3. Select one with that same rule and resume its complete probe state to the registered terminal point. Do not reset optimizer/RNG/data state, restart its schedule, or reapply/compound its action when promoting it. The absolute baseline schedule and original action remain in force.

E0's evaluation/feature-purity and restore-equivalence checks must establish that pausing to rank probes does not alter the resumed training trajectory. Probe suffix features are available only to the probe comparator, after their measurement. Neither the parent's already completed endpoint nor an offline terminal-outcome cache may enter its selection. An eliminated probe is partial selection evidence, not a successful terminal label. Failed probes cannot outrank successful admissible probes; insufficient survivors use the preregistered fallback and actual cost ledger. If a known failed unchanged action is selected as fallback, retain the failure rather than granting a fresh retry or different action.

Register stage lengths as positive integer optimizer-update boundaries, along with rounding, tie breaking, monitoring cadence, survivor/fallback rules, and overhead reservation. The following nominal formulas assume integral stage lengths, all probes complete, and a resumable winner; otherwise use actual counts and costs:

| Route | Equal original terminal horizon | Continuation token-work allowance `R` |
| --- | --- | --- |
| `successive_halving_promote` (default) | Probes spend `9R/32`; the winner already completed `R/16`. Continue it for `15R/16`, giving total work **`39R/32`** and selected progress `R`. | After probes, `23R/32` remains. Add that to the winner's existing `R/16`, giving selected progress **`25R/32`**. |
| `discard_then_select` (separately registered ablation) | Run the same probe schedule, discard all probe state, restore the original fork, and apply the chosen action once for `R`. Total work is **`41R/32`**. | After discarding probes, train from the original fork for the remaining **`23R/32`**. |

These routes cannot be mixed implicitly or relabeled after seeing outcomes. Promotion charges the winner's probe prefix once as part of its continuation and charges the `7R/32` of discarded work separately. Discard/restart charges the selected probe as discarded work too. Charge all evaluation, selection, serialization, restores, failed probes and retries. A different action after promotion would be a sequential-intervention policy, outside this single-action comparator.

Do not let “equal token budget” hide probe cost: equal-horizon comparison preserves the original `T` and pays extra work; equal-cost comparison evaluates the model at its actual earlier progress without silently compressing its baseline schedule. Token-work formulas are planning proxies, not GPU-hour equalities. A measured-cost panel debits all overhead from the common cap and reports actual terminal updates/tokens and schedule phase. The cap may censor a run; it does not authorize a favorable early loss to stand in for its unobserved original-horizon outcome.

## 11. Resource reservations and reconciliation

Profile E0 on the actual intended device/precision/model. Measure train-step latency distributions after warmup, evaluation and checkpoint time, restore time, feature/predictor overhead, peak allocated/reserved memory, process wall time, and number of GPUs occupied. Profile a representative full continuation or justify extrapolation with checkpoints; a toy smoke run alone does not estimate full-run throughput. Store measured values and uncertainty, not assumed GPU hours.

Before an E2 parent starts, reserve its complete unchanged trajectory and eight changed continuations (or its prefix and nine continuations under the explicitly selected alternative route), evaluations, checkpoint/storage work, and the allowed retry allowance using a conservative registered cost bound. Do not begin only cheap/favorable actions and discover that the remaining action cells are unaffordable. Reserve E3 confirmation separately; do not spend its cap on exploratory sweeps. A reservation is an admission-control estimate, not permission to exceed the global hard cap.

Maintain an atomic ledger across concurrent workers: reserved, spent, released, and remaining resources. At each safe boundary, verify remaining budget plus shutdown/checkpoint allowance before admitting another block. Configure an external allocation/job deadline as a backstop if a step hangs or a worker loses contact. On cap exhaustion, checkpoint at a safe boundary where possible, stop new work, release idle allocations, and mark censored outcomes. No silent horizon extension or unrecorded GPU job may complete a missing cell.

For default E2 execution—train each unchanged parent through its full horizon and reuse its verified control, then run eight changed half-length continuations—the nominal training token work is:

```text
per parent = 1 + 8 * 0.5 = 5 full-parent token-work equivalents
eight parents = 40 full-parent token-work equivalents
```

The alternative prefix-then-nine route gives `0.5 + 9 * 0.5 = 5` per parent. These are **not** GPU-hour quotes. They exclude E0 integrity runs, predictors, evaluation, I/O, probes, failed work, retries, and heterogeneous throughput. A verified cached control must not be charged as a new physical execution, nor credited as free if its original collection cost was omitted. E0's uninterrupted/resumed comparison and any extra control replay have their own cost entries.

Report at least: allocated GPU-seconds (allocation duration × GPU count), device-active GPU time where measurable, process wall time, billable GPU time/cost including allocated idle time, CPU/storage/network charges when material, input/target tokens attempted and successfully updated, and all probe/retry/failure costs. These are separate fields: device-active time is not the bill and utilization percentages are not elapsed GPU hours. Tag intervals by parent prefix, branch training, evaluation, checkpoint/I/O, probe, predictor fitting/inference, and idle. Do not count shared physical intervals twice; retain attribution rules and raw allocation IDs. For each report reconcile the event ledger with allocation/provider records, explain missing telemetry, and include terminated jobs.

Publish both deployment cost and total cost including offline corpus generation, predictor fitting/tuning, and engineering profiles. Amortization is conditional on a positive measured per-deployment saving and a stated deployment count. Label-count savings, parameter-count reductions, or faster prediction calls alone do not establish cheaper training.

## 12. Minimum record contract and release gate

The full contract below extends the implemented bounded collector/schema. Every planned branch record under this protocol must carry the following fields even when no successful outcome exists:

| Field group | Required contents |
| --- | --- |
| Identity | All experiment/parent/family/checkpoint/action/replicate/attempt IDs and content hashes above. |
| State and progress | Checkpoint update/token counters, exact horizon, actual per-update action-policy trace/hash, data-order digest, effective batch, accumulation/precision/scaler contract, restore receipt. |
| Evidence | Prefix-feature URI/hash/schema/cutoff/missingness; prediction/selection artifact and freeze time where applicable; evaluator/split hash; terminal NLL sum/token denominator/mean or `null`. |
| Status | Planned/started/completed times, terminal status/subtype, first failing position, censor reason, all attempt events, integrity/evaluation receipts, outcome visibility/open time. |
| Cost | Reserved budget, allocation IDs, measured intervals and unit labels, active/allocated/billable GPU time, probes/retries/replayed work, token counts, reconciliation status. |
| Analysis lineage | Parent-group split, related-source grouping, unchanged-control reference, label-derivation version, exclusions/quarantine reason, protocol deviations. |

Before fitting a predictor, validate referential integrity, unique branch keys, all nine planned action cells per eligible parent, identical sibling checkpoint/horizon/evaluator contracts, control availability, null/status consistency, no duplicate physical-cost attribution, and separation of predictor groups and text partitions. A successful status with a null/nonfinite endpoint is invalid; a failure with a fabricated finite endpoint is also invalid. Preserve incomplete blocks and report their implications rather than silently selecting a complete-case success subset.

E0 receipts, E2 pilot analysis, and an E3 preregistration are distinct deliverables. The collection release includes a compact provenance/availability manifest and all status counts; release of checkpoints or underlying text is conditional on their licenses and storage policy. Nothing in this proposal constitutes a trained model, a measured compute saving, a reproduced baseline, or demonstrated novelty.
