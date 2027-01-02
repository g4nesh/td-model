# TD Model

**Two-page research preprint** — [Can past experiments help an AI agent design a better training recipe?](paper/trace-forecast.pdf) [Suggest edits in Word](paper/trace-forecast.docx), [read on GitHub](paper/trace-forecast.md) or [edit in Overleaf](paper/trace-forecast.zip) using the included LaTeX and figures.

We train a predictor on past runs and use the first 20% of a new run to forecast its final validation loss. Our goal is to find out whether an LLM with those forecasts can design better training recipes than the same LLM working alone on the same budget.

In the [12-book recipe study](reports/recipe-2027-01-01/README.md), Qwen3-32B wrote stronger first drafts on average without forecasts. When asked to change the learning rate, Qwen did better with advice on every short extract and worse on every longer one. Advice based on the training settings alone produced the same recipe in 23 of 24 cases. [See the decisions and both fresh starts](reports/recipe-2027-01-01/stability.csv).

Earlier work tested [giving predictions to Qwen](reports/gap-match-2026-12-27/README.md), [forecasting on new books](reports/reversal-2026-12-27/README.md) and [ranking Qwen’s proposals](reports/retrieval-2026-12-29/README.md). Helping Qwen narrow its list improved on Qwen alone, though a cheaper grid came close.

**Earlier paper on experiment budgets** — [Compute-Efficient Experimental Search for AI Research Agents](paper/agent-search.pdf) covers optimizer search and the separate tests of reusing a recipe across jobs. [Word](paper/agent-search.docx) · [Overleaf](paper/agent-search.zip)

**Detailed Qwen study** · [Compute-Efficient Experimental Search for AI Research Agents](paper/search-elimination-2026-12-29.pdf) reports what happened when Qwen3-32B had to decide which experiments to finish under a fixed training budget. [Editable LaTeX](paper/main.tex) · [Overleaf ZIP](paper/search-elimination-2026-12-29.zip) · [Original proposal](paper/proposal.pdf)

**Previous optimizer study** · [When should a research agent reuse an optimizer recipe?](reports/firstjob-2026-12-31/README.md) One paid search followed by 23 single fits saved 54.14% of active GPU time against the fixed pair and 83.50% against six. The known default matched all 24 winners more cheaply. Under heavier reuse the pilot lost to that default on 11 of 12 books. [Two-page note](paper/firstjob.pdf) · [Explore the break-even point](reports/firstjob-2026-12-31/explorer.html) · [Private archive](https://github.com/g4nesh/td-model/releases/tag/firstjob-search-2026-12-31)

**Previous study** · [When can one optimizer recipe replace six?](reports/matched-2026-12-30/README.md) On 24 fresh authors and two larger Transformers the frozen pair cut active search time by 54.46% and 63.57% versus six with averaging. It selected identical weights in all 96 comparisons. It cost more than the fixed pair, so the joint 50% target failed. The first choice alone retained all 96 winners. [Explore the ten methods](reports/matched-2026-12-30/explorer.html) · [Private snapshot](https://github.com/g4nesh/td-model/releases/tag/matched-search-2026-12-30)

**Earlier optimizer study** · [Can a smaller optimizer search pay for itself?](reports/overnight-2026-12-30/README.md) The frozen adaptive rule expanded too often. On 24 additional books, calibrating a pair of recipes cut device time by 54.03% with no observed test losses under heavy data reuse. A fixed pair matched every selection more cheaply. The learned methods missed the quality target on larger Transformers against stronger controls. [Two-page paper](paper/overnight.pdf) · [Editable LaTeX](paper/overnight.tex) · [Overleaf ZIP](paper/overnight.zip) · [Cost explorer](reports/overnight-2026-12-30/explorer.html) · [Private snapshot](https://github.com/g4nesh/td-model/releases/tag/overnight-search-2026-12-30)

**Previous shortlist study** · [Can a shortlist halve the cost of experimental search?](reports/shortlist-2026-12-30/README.md) Across 12 new works, three fits saved 42.82% including retraining versus six-fit reuse. Two fits saved 57.02%. Both missed the prespecified test-loss criterion. A follow-up replay spent extra fits when validation loss rebounded and saved an estimated 51.07% on the main tasks. Its quality slipped on larger Qwen-proposed searches. [Compare 24 policies](reports/shortlist-2026-12-30/explorer.html) · [Private snapshot](https://github.com/g4nesh/td-model/releases/tag/shortlist-search-2026-12-30)

**Elimination decisions** · [Predicting the cost of dropping a finalist at 60%](reports/regret-2026-12-29/README.md) improved correct rate-search decisions from 59 to 101 of 108 on identical pairs. The gain over the frozen hybrid carried into fresh tests. The simple six-fit rule still cost less and slightly edged out the primary predictor. [Explore 33 strategies](reports/regret-2026-12-29/explorer.html) · [Run the predictor](scripts/regret_predict.py) · [Example](reports/regret-2026-12-29/example.json) · [Private snapshot](https://github.com/g4nesh/td-model/releases/tag/regret-search-2026-12-29)

**Six-fit baselines** · [Six fits per search](reports/scale-2026-12-29/README.md) tested models up to 95.94M parameters on eight new works. A rule based on data reuse beat direct Qwen on all six novels in learning-rate search, yet averaged only 0.00089 nats per byte better than Bayesian optimization. Direct Qwen had the lowest test loss on a 32-configuration search over two nonfiction works. [Explore all comparisons](reports/scale-2026-12-29/explorer.html) · [1,208 decisions](reports/scale-2026-12-29/decisions.csv) · [Private snapshot](https://github.com/g4nesh/td-model/releases/tag/scale-search-2026-12-29)

**Previous studies** · [Frozen retrieval and split hybrid](reports/retrieval-2026-12-29/README.md) · [Data reuse](reports/exposure-2026-12-28/README.md)

**First Qwen search** · [Can a training forecast improve Qwen’s experimental search?](reports/agent-2026-12-28/README.md) We ran Qwen3-32B on eight new works and compared 21 strategies at the same training budget. The preselected predictor kept all eight initial winners but failed the final search criterion. Forecasting training loss and the generalization gap separately had the lowest exploratory mean test loss (1.6517 nats/byte). A fixed grid came close (1.6532) at the lowest cost. [Compare policies](reports/agent-2026-12-28/explorer.html) · [Decision ledger](reports/agent-2026-12-28/decisions.csv)

**Earlier portfolio study** · [What is an early learning curve worth?](reports/portfolio-2026-12-27/README.md) Six series, 640 runs and 160 four-rate searches. On the final holdout, the frozen progress forecast kept 13 of 16 winners using 60% of training targets. Directly training the two extreme rates kept 12 at 50% and gave slightly better test loss. The strongest exploratory result was reusing a selected learning rate on another seed. [Detailed report](paper/technical-report.pdf) · [Technical LaTeX source](paper/technical-report.tex) · [Explorer](reports/portfolio-2026-12-27/explorer.html) · [Try the selectors](docs/shortlist.md)

**Earlier reversal pilot** · [Predicting when an early leader falls behind](reports/reversal-2026-12-27/README.md) tested 19 policies on 128 fresh runs. The primary blend raised 21 false overfitting alerts for three true events. Separate training loss and gap forecasts kept 31/32 winners when finishing two rates. A simpler rule devised afterward kept all 32 and needs a fresh test. [Editable project proposal](docs/early-leaders.docx) · [Offline explorer](reports/reversal-2026-12-27/explorer.html)

**Earlier gap benchmark** · [Hybrid versus Qwen at matched budgets](reports/gap-match-2026-12-27/README.md) and a separate [high-reuse challenge](reports/gap-reuse-2026-12-27/README.md) tested 192 fresh training runs. The hybrid lowered average loss in both, with both intervals reaching zero. The strongest lead was a numerical gap-ratio shortlist. Finishing two of four kept 32/32 and 11/16 winners and used 60% of exhaustive training targets in replay. Heavy data reuse reversed which learning rates worked. [Main explorer](reports/gap-match-2026-12-27/explorer.html) · [Reuse explorer](reports/gap-reuse-2026-12-27/explorer.html)

**Long-run search costs** · [Frozen 50/50 forecasts and search costs](reports/transfer-cost-2026-12-27/README.md) tested 24 trajectories and seven extra proposals on two new byte models, Shakespeare and prose, at 16,000–19,200 steps. The live shortlist used 51% less training GPU time but missed every winner. Qwen's suggested recipe won three of four groups. The simplest competitive three-run screen kept every cosine schedule. [Interactive cost and accuracy explorer](reports/transfer-cost-2026-12-27/replay.html) · [Forecast lock](reports/transfer-cost-2026-12-27/freeze.json)

**Earlier 6,400 and 12,800-step study** · [Long-horizon transfer and shortlisting](reports/sim-transfer-2026-12-27/README.md) tested 24 larger byte models for 6,400 and 12,800 steps. The frozen adaptive forecast cut trajectory error by 21.8% against a power law but kept zero of four winners. A local Qwen3-14B comparison and a staged control tested search utility. A 50/50 blend picked after inspecting results was frozen for the subsequent study. [Interactive replay](reports/sim-transfer-2026-12-27/replay.html) · [Run the simulator](reports/sim-transfer-2026-12-27/README.md#reproduce) · [Research review](docs/simulation-research.md)

**Earlier 1,600 and 3,200-step study** · The [hybrid transfer study](reports/hybrid-transfer-2026-12-27/README.md) tested 96 fresh runs at 1,600 and 3,200 updates. A fixed hybrid beat the two older models on pooled unseen trajectory error but lost to the same-data GRU mean. At 3,200 updates, joint alignment of learning rate and time reduced unseen trajectory error by 33% versus a decaying offset, with all 16 future perplexities within 5% on 5 of 16 runs. It needs fresh replication. [Forecast from five loss measurements](docs/hybrid-transfer.md#run-the-saved-predictor-on-one-prefix) · [1,600 replay](reports/hybrid-transfer-2026-12-27/replay.html) · [3,200 replay](reports/hybrid-transfer-2026-12-27/double-replay.html)

**Earlier 800-step study** · We froze the 20% predictor and compared 24 methods on 96 new GRU runs. It reduced average trajectory error 5.6% versus the recipe mean, winning 6 of 12 learning rates. Almost all the improvement came from the next five measurements. It was within 5% of final perplexity on 87 runs and stayed within 5% over the full curve on nine. Compressed internal state had the best pooled error and needs fresh replication. [Results and limitations](reports/meta-gru-2026-12-27/README.md) · [Interactive replay](reports/meta-gru-2026-12-27/replay.html)

**Earlier GRU pilot** · On 48 fresh large-GRU runs, averaging historical curves by recipe beat all six learned variants on trajectory error. At 15% of training, adding gradients and Adam statistics improved seed ordering but made loss predictions worse. A separate exploratory fit learned deviations within each recipe at 20% and reduced trajectory error 14.1% on this panel and 16.8% on an earlier one. [See the results and offline replay](reports/transition-gru-2026-12-26/README.md). The 96-run study above tested that exploratory predictor prospectively.

**Architecture and size transfer** · We tested one forecast per run on an unseen GRU architecture and a 13.8× larger size. The frozen blend missed the 5% final-perplexity goal on all 48 changed-model runs. Interpolating three completed reference curves per new model and schedule hit 44 of 48 endpoints and 13 of 48 whole curves. The [report and interactive replay](reports/architecture-study-2026-12-26/README.md) show where the large GRU diverged across seeds and why the timing of the loss drop matters.

**Longer training horizons** · We froze forecasts after 5% of training and finished 120 new target runs on two A100s. On 40 fresh 1,200-step runs the preselected blend reduced trajectory MAE by 21.4% versus the cumulative learning-rate anchor. It stayed within 5% relative byte perplexity at every measured future point on 29 runs. The [report, offline explorers and standalone predictor](reports/horizon-pilot-2026-12-26/README.md) cover the high-rate failure, matched optimizer-state tests and separate public model-size diagnostics.

**Earlier baseline screen** · Fixed-prefix, multi-horizon forecasting is implemented and has completed a retrospective baseline screen on 2,235 eligible NCPL trajectories. The original screen and a supplementary configuration-only MLP control contain 174 completed fits, excluding 18 profiling fits. Saved predictors can also forecast explicitly supplied future steps from prefix-only records. These results concern observed endpoints on two source-specific targets; they do not establish a universal training simulator, calibrated uncertainty, novel forecasting methods or training-compute savings. See the [results](reports/forecasting-baselines-2026-11-22/README.md) and [interpretation](reports/forecasting-baselines-2026-11-22/interpretation.md).

Earlier public-data regression, deterministic CPU checks, and a 48-parent/288-branch RTX 4090 intervention study are preserved. In that GPU study, the validation-selected predictor matched the training-selected constant 2x learning-rate action across all held-out cohorts; it showed no advantage over that baseline.

## Research question

Can one predictor learn from historical runs to accurately forecast the remaining training curve and terminal metrics on unseen runs, scales and recipe families, with reliable uncertainty and a small or zero observation budget?

The proposed forecasting interface is:

```text
forecast(recipe, planned_schedule, evaluation_definition, optional_prefix,
         future_budgets) -> metric_trajectory, terminal_metric, uncertainty
```

See the [November 22 forecasting research and experiment proposal](reports/forecasting-research-2026-11-22/README.md) for feasibility, primary sources, benchmark design and unresolved resource bindings. This shared forecaster is a research objective, not an already implemented universal model. The earlier intervention-benefit experiments and protocols are preserved as historical work; their action-selection endpoint is not the success criterion for this objective.

## Start here

- [Hybrid forecasts across GRU, LSTM and causal convolution](reports/hybrid-transfer-2026-12-27/README.md) and [commands for inference, audits and replay](docs/hybrid-transfer.md)
- [Prospective test of 24 methods on 96 GRUs](reports/meta-gru-2026-12-27/README.md) and [standalone prediction and replay commands](docs/meta-gru.md)
- [Timing, observation budgets and seed differences on a large GRU](reports/transition-gru-2026-12-26/README.md) and [replay commands and predictor](docs/transition-gru.md)
- [Architecture and size transfer on 64 targets](reports/architecture-study-2026-12-26/README.md) and [reproduction guide](docs/architecture-study.md)
- [Single-cutoff forecasts at 400, 800 and 1,200 steps](reports/horizon-pilot-2026-12-26/README.md) and [Marin model-size transfer](reports/horizon-pilot-2026-12-26/marin.md)
- [Two-A100 trajectory and internal state experiment](reports/trajectory-gpu-2026-12-26/README.md) and [reproduction guide](docs/trajectory-gpu-pilot.md)
- [December 26 forecast pilot, offline replay and unseen-size stress test](reports/forecasting-pilot-2026-12-26/README.md)
- [Implemented forecasting commands and artifact contract](docs/forecasting-runbook.md)
- [November 22 fixed-prefix baseline results](reports/forecasting-baselines-2026-11-22/README.md) and [what they imply for the next experiments](reports/forecasting-baselines-2026-11-22/interpretation.md)
- [Formal forecasting study: hypotheses, controls, stages and registration](docs/forecasting-experiment-plan.md)
- [Forecasting registration template](protocols/forecasting-study-template.json)
- [Forecasting corpus readiness audit](reports/forecasting-design-2026-11-22/corpus-readiness.md)
- [Current objective: generalized training forecasts, prior art and next experiments](reports/forecasting-research-2026-11-22/README.md)
- [November 22 audit of all saved experiment results](reports/analysis-2026-11-22/README.md)
- [Local handoff and GitHub synchronization](docs/local-handoff.md)
- [November 20 GPU execution and local restoration receipts](reports/gpu-2026-11-20/README.md)
- [Complete private artifact snapshot: historical, forecasting and GPU artifacts](https://github.com/g4nesh/td-model/releases/tag/forecasting-baselines-2026-11-22)
- [Experiment runbook and commands](docs/experiment-runbook.md)
- [Checkpoint branching contract](docs/branching-protocol.md)
- [Confirmatory statistical analysis](docs/statistical-analysis.md)
- [Baselines and ablation protocols](docs/baselines-and-ablations.md)
- [Draft study template](protocols/study-template.json)
- [Bounded real-GPU proof-of-concept protocol and launch](docs/gpu-poc-runbook.md)
- [Collected corpus snapshot](catalog/collected_snapshot.json)
- [Executed experiment results](catalog/experiment_results.json)
- [Integrity test record](catalog/validation.json)
- [Public source catalog](catalog/sources.json)
- [November 19 feasibility review and model build plan](docs/research-update-2026-11-19.md)
- [First experiment and evaluation protocol](docs/experiment-plan.md)
- [Annotated research map — 41 works and datasets](docs/literature.md)
- [Original research map as JSON](exa-results/training-dynamics-2026-11-09/source-map.json)
- [Original research map as HTML](exa-results/training-dynamics-2026-11-09/source-map.html)

The original literature map's cutoff is November 9, 2026. The November 19 review adds newer evidence, including ICICLE, Meta Models and the revised Neural Neural Scaling Laws paper. The original source map records 303 search-result slots, including duplicates; this is not a count of unique papers read in full. Reported paper results have not been independently reproduced.

The active local corpus is `data/consortium-v2/records.jsonl`: 247,153 deduplicated metric trajectories and 17,784,969 curve points across 96 prediction tasks and 16 recipe families. The full-corpus configuration experiment evaluated all 96 tasks and saved 288 models. A separate NCPL ablation saved 30 models, including MLP ensembles; a synthetic intervention smoke saved 12. Counts include multiple metrics per source run. See the snapshots for exclusions, source counts and exact splits.

## Implemented experiment paths

`tdmodel forecast` fits the F1 fixed-prefix baselines with grouped splits, a common eligible cohort, development-only model selection, saved models, and separate prediction/truth receipts. Every future query uses the same observation cutoff. The completed v1 screen plus its configuration-only MLP supplement compares ten baselines; `configs/forecasting_baselines_v2.json` includes all ten for a fresh run. `python -m tdmodel.forecasting_predict` supports prefix-only input and caller-declared future query steps. See the [forecasting runbook](docs/forecasting-runbook.md) for commands, target restrictions and audits.

`scripts/validate_forecasting_protocol.py` checks the separate formal forecasting design. Its `--require-frozen` mode checks structural readiness for F3 confirmation and intentionally rejects the unresolved template. `scripts/audit_forecasting_readiness.py` reproduces source-availability checks without changing the corpus. The three proposed mechanism studies remain unimplemented; these F1 baselines are their comparison infrastructure.

`tdmodel ingest`, `assemble`, `audit`, and `split` produce provenance-preserving JSONL and experimental partitions. `train` fits per-task dummy, nearest-neighbor, ridge, boosted-tree and optional MLP ensemble predictors; `predict` loads their saved artifacts. Model selection and interval calibration use disjoint validation groups, with whole parent/configuration groups kept out of the final test partition.

`branch-smoke` and `collect` save complete local float32 training state and fork persistent learning-rate/weight-decay interventions. Exact unchanged-resume checks and sibling-isolation tests precede collection. `target_kind=benefit` trains a numerical critic from pre-action observations and matched control outcomes. Synthetic demonstration data are tagged and excluded by default.

The original 32-parent proposal is retained as a historical design; its 864 branches are not a completed scientific dataset. The staged protocol now proposes a 72-slot engineering pilot and separately gated confirmation. The bounded GPU proof of concept is a separate exploratory study: 48 parents on version-pinned WikiText-2, two model sizes, and 288 completed LR intervention outcomes. On November 20, CUDA integrity checks, runtime profiling, the development signal gate, collection, and fixed evaluation passed on an RTX 4090. Profiling and collection consumed 7,788.66 seconds of the 14,400-second orchestrator budget. Both the selected tree and constant 2x LR achieved zero empirical action regret on the held-out cohorts; this does not demonstrate value from contextual prediction. See the execution report above for metrics and limitations. The implementation executes control continuations. Distributed training, AMP and universal cross-task predictors are outside the implemented scope.

## Prior art and claim boundaries

The broad idea is established. The [2019 training forecaster](https://openreview.net/pdf?id=ByxHJeBYDB) and [LODE](https://arxiv.org/html/2509.23052v1) model training dynamics for control; [MetaPB2](https://openreview.net/forum?id=d9htascfP8) transfers historical experiments into online adaptation; [NCPL](https://arxiv.org/html/2602.10300) predicts loss from training configurations; and [OPAL](https://arxiv.org/abs/2610.33826) modifies optimizer code during training.

A forecasting contribution would require better long-horizon accuracy, reliable uncertainty or demonstrated transfer against relevant reproduced baselines. Lower total measurement cost is a separate evaluation. Combining existing components is not itself evidence of novelty or superiority; the current research review also covers numerical meta-models and pretrained curve predictors.

## Development environment

Use Python 3.11+, the container workflow in AGENTS.md, a project virtual environment, and the declared package extras. The runbook contains source-pinned collection, baseline and branch commands. The verified GPU environment is recorded in the November 20 report; the Mac analysis environment does not include PyTorch. Raw corpora, trained models and checkpoints remain in ignored `data/` and `runs/`; immutable private GitHub snapshots preserve them, while main tracks code, configurations and compact manifests.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[ingest,test]'
.venv/bin/python -m pytest
python3 -m json.tool exa-results/training-dynamics-2026-11-09/source-map.json > /dev/null
git diff --check
```

Install the optional training dependency for branch tests and collection. The November 20 study uses the user's existing GPU pod; no additional instance was rented. Read [IMPLEMENTATION_CONTRACT.md](IMPLEMENTATION_CONTRACT.md) for the normalized record contract.
